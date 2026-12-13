import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ---------- 1. Гибридная маска кожи (Цвет + Otsu + Локальный контраст) ----------

def _skin_mask_color(bgr: np.ndarray) -> np.ndarray:
    """Базовый цветовой фильтр (YCbCr + HSV)."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    
    # YCbCr
    y, cr, cb = cv2.split(ycrcb)
    m1 = ((cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 130) & (y >= 50)).astype(np.uint8) * 255
    
    # HSV (исключаем слишком розовый/красный фон)
    h, s, v = cv2.split(hsv)
    m2 = ((h >= 0) & (h <= 25) & (s >= 40) & (s <= 180) & (v >= 50)).astype(np.uint8) * 255
    
    mask = cv2.bitwise_and(m1, m2)
    return mask

def _skin_mask_adaptive(bgr: np.ndarray) -> np.ndarray:
    """Адаптивный поиск кожи на основе остаточного контраста (спасает тёмную кожу)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Локальная нормализация контраста
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray_eq = clahe.apply(gray)
    
    # Otsu на канале Cr (лучше всего отделяет кожу от неба/стен)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    _, cr, _ = cv2.split(ycrcb)
    cr_blur = cv2.GaussianBlur(cr, (5, 5), 0)
    _, mask_otsu = cv2.threshold(cr_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Комбинируем с цветом, чтобы Otsu не захватил лишнего
    return cv2.bitwise_and(mask_otsu, _skin_mask_color(bgr))

def skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Итоговая маска: цвет + адаптив + морфология."""
    m_color = _skin_mask_color(bgr)
    m_adaptive = _skin_mask_adaptive(bgr)
    
    # Если адаптив нашел много кожи, доверяем ему больше (он точнее в тенях)
    if (m_adaptive > 0).sum() > (m_color > 0).sum() * 0.8:
        mask = m_adaptive
    else:
        mask = m_color
        
    # Морфология для склейки разрывов
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_open = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    
    # Оставляем только крупные компоненты (убираем шум)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < 500:  # меньше 500 пикселей — шум
            mask[labels == i] = 0
            
    return mask

# ---------- 2. Поиск лица и построение ROI ----------

def find_face(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(40, 40))
    if len(faces) > 0:
        return max(faces, key=lambda f: f[2] * f[3])
    return None

def build_person_roi(bgr: np.ndarray) -> np.ndarray:
    """Строит маску ROI: если есть лицо, берем область под ним. Если нет — центральный прямоугольник."""
    h, w = bgr.shape[:2]
    roi = np.zeros((h, w), np.uint8)
    
    face = find_face(bgr)
    if face is not None:
        fx, fy, fw, fh = face
        # Лицо есть: берем область шириной 3 лица, начиная от макушки вниз до конца кадра
        roi_x1 = max(0, fx - int(fw * 1.0))
        roi_x2 = min(w, fx + fw + int(fw * 1.0))
        roi_y1 = max(0, fy - int(fh * 0.5))
        roi_y2 = h
        roi[roi_y1:roi_y2, roi_x1:roi_x2] = 255
    else:
        # Лица нет: берем центральные 70% кадра (где обычно человек)
        roi[int(h*0.15):int(h*0.85), int(w*0.15):int(w*0.85)] = 255
        
    return roi

# ---------- 3. Уточнение силуэта (GrabCut внутри ROI + фильтр "плоскости") ----------

def refine_person_mask(bgr: np.ndarray, skin: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Уточняет силуэт, используя ROI и проверку на "плоские" области (стены/футболки)."""
    h, w = bgr.shape[:2]
    
    # Инициализация GrabCut внутри ROI
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc_mask[roi > 0] = cv2.GC_PR_FGD
    
    # Подсказка кожей (только крупные компоненты)
    skin_hint = cv2.bitwise_and(skin, roi)
    gc_mask[skin_hint > 0] = cv2.GC_PR_FGD
    
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    try:
        cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 7, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((h, w), np.uint8)
    
    person = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    
    # --- ФИЛЬТР "ПЛОСКОСТИ" ---
    # Стена и футболка имеют низкую локальную дисперсию. Кожа человека — высокую (тени, изгибы).
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (15, 15))
    sq_mean = cv2.boxFilter(gray**2, -1, (15, 15))
    std = np.sqrt(np.maximum(sq_mean - mean**2, 0))
    
    # Если средний std в области < 12 — это плоская поверхность (стена/ткань), убираем
    person_area = (person > 0).sum()
    if person_area > 0:
        mean_std = std[person > 0].mean()
        if mean_std < 12.0:
            # Слишком плоская область, скорее всего это не человек
            person[:] = 0
    
    # Оставляем самую большую связную компоненту
    num, labels, stats, _ = cv2.connectedComponentsWithStats(person, connectivity=8)
    if num > 1:
        best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        person = (labels == best).astype(np.uint8) * 255
        
    return person

# ---------- 4. Основной расчет ----------

def analyze(image_bytes: bytes) -> dict:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Не удалось декодировать")
        
    # Ресайз для скорости (но не слишком мелкий)
    h, w = bgr.shape[:2]
    scale = 768 / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w*scale), int(h*scale)))
        
    h, w = bgr.shape[:2]
    frame_area = h * w
    
    skin = skin_mask(bgr)
    roi = build_person_roi(bgr)
    person = refine_person_mask(bgr, skin, roi)
    
    person_area = (person > 0).sum()
    if person_area < 0.05 * frame_area:
        raise ValueError("Не удалось выделить человека (фон слишком сложный или тела нет)")
        
    skin_on_person = cv2.bitwise_and(skin, person)
    skin_ratio = (skin_on_person > 0).sum() / person_area
    
    # Проверка на заливку: если кожа занимает >85% и std низкий — это стена
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (15, 15))
    sq_mean = cv2.boxFilter(gray**2, -1, (15, 15))
    std = np.sqrt(np.maximum(sq_mean - mean**2, 0))
    mean_std = std[skin_on_person > 0].mean() if skin_on_person.sum() > 0 else 0
    
    if skin_ratio > 0.85 and mean_std < 10.0:
        # Это стена, а не человек
        score = 10.0
        skin_ratio = 0.1
    else:
        score = skin_ratio * 100.0
        
    return {
        "score": round(min(100.0, max(0.0, score)), 1),
        "skin_ratio_person": round(skin_ratio, 3),
        "person_area_ratio": round(person_area / frame_area, 3),
    }

# render_debug можно оставить как было, он использует analyze
