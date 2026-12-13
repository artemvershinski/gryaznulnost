import cv2
import numpy as np

# Загружаем каскад Хаара для поиска лиц (встроен в OpenCV, не требует скачивания)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


# ---------- Маска кожи (2 из 3 цветовых методов, без Otsu) ----------

def _skin_mask_ycbcr(bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    mask = (
        (cr >= 133) & (cr <= 173) &
        (cb >= 77) & (cb <= 127) &
        (y >= 60)
    )
    return mask.astype(np.uint8) * 255


def _skin_mask_hsv(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = (h >= 0) & (h <= 25) & (s >= 40) & (s <= 180) & (v >= 60)
    return mask.astype(np.uint8) * 255


def _skin_mask_kovac(bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(bgr.astype(np.int16))
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    mask = (
        (r > 95) & (g > 40) & (b > 20) &
        (mx - mn > 15) &
        (np.abs(r - g) > 15) &
        (r > g) & (r > b)
    )
    return mask.astype(np.uint8) * 255


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Голосование 2 из 3 цветовых методов + морфология."""
    m1 = _skin_mask_ycbcr(bgr)
    m2 = _skin_mask_hsv(bgr)
    m3 = _skin_mask_kovac(bgr)
    votes = (
        (m1 > 0).astype(np.uint8) +
        (m2 > 0).astype(np.uint8) +
        (m3 > 0).astype(np.uint8)
    )
    mask = (votes >= 2).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# ---------- Вспомогательные функции ----------

def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Оставляет только наибольшую по площади связную компоненту бинарной маски."""
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    out = (labels == best).astype(np.uint8) * 255
    return out


def find_face(bgr: np.ndarray):
    """Ищет лицо с помощью каскадов Хаара. Возвращает координаты (x, y, w, h) или None."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) > 0:
        # Возвращаем самое большое лицо (главное на фото)
        return max(faces, key=lambda f: f[2] * f[3])
    return None


# ---------- Силуэт человека (GrabCut) ----------

def person_mask_grabcut(bgr: np.ndarray) -> np.ndarray:
    """GrabCut с мягкими подсказками: PR_BGD по краю, PR_FGD по коже и центру."""
    h, w = bgr.shape[:2]
    skin = skin_mask(bgr)
    skin_main = _largest_component(skin)

    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    x0, y0 = int(w * 0.1), int(h * 0.1)
    x1, y1 = int(w * 0.9), int(h * 0.9)
    mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
    mask[skin_main > 0] = cv2.GC_PR_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(bgr, mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((h, w), np.uint8)

    person = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    person = _largest_component(person)
    
    # Если лицо найдено, но силуэт слишком мал (GrabCut не захватил тело),
    # принудительно расширяем область под лицом
    face = find_face(bgr)
    if face is not None:
        fx, fy, fw, fh = face
        if (person > 0).sum() < 0.20 * (h * w):
            body_w = int(fw * 2.5)
            body_x = max(0, fx - int(fw * 0.75))
            body_y = fy
            body_h = h - fy
            cv2.rectangle(person, (body_x, body_y), (body_x + body_w, h), 255, -1)

    kernel = np.ones((7, 7), np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, kernel)
    person = cv2.morphologyEx(person, cv2.MORPH_OPEN, kernel)
    return person


# ---------- Текстурный штраф ----------

def texture_penalty(bgr: np.ndarray, skin: np.ndarray) -> float:
    """
    Если внутри маски кожи высокая локальная дисперсия — это скорее ткань.
    Возвращает множитель 0.5..1.0.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean = cv2.boxFilter(gray.astype(np.float32), -1, (9, 9))
    sq_mean = cv2.boxFilter((gray.astype(np.float32)) ** 2, -1, (9, 9))
    std = np.sqrt(np.maximum(sq_mean - mean ** 2, 0))

    vals = std[skin > 0]
    if vals.size == 0:
        return 1.0

    mean_std = float(vals.mean())
    if mean_std <= 15.0:
        return 1.0
    if mean_std >= 40.0:
        return 0.5
    return 1.0 - 0.5 * (mean_std - 15.0) / 25.0


# ---------- Детекция «заливки фоном» ----------

def is_fill_background(bgr: np.ndarray, skin: np.ndarray, penalty: float) -> bool:
    """
    Заливка = одна связная компонента кожи >60% кадра И нет лица И идеально гладкая текстура.
    """
    # 1. Если нашли лицо — это точно человек, а не заливка
    if find_face(bgr) is not None:
        return False
        
    # 2. Если есть хоть какая-то текстура (тени/изгибы тела) — это не заливка
    if penalty < 1.0:
        return False
        
    total_skin = float((skin > 0).sum())
    if total_skin == 0:
        return False
        
    h, w = skin.shape
    frame_area = float(h * w)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if num <= 1:
        return False
        
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[best, cv2.CC_STAT_AREA])
    bw = float(stats[best, cv2.CC_STAT_WIDTH])
    bh = float(stats[best, cv2.CC_STAT_HEIGHT])
    
    if area / total_skin > 0.60 and (bw * bh) / frame_area > 0.60:
        return True
        
    return False


# ---------- Подготовка ----------

def _prepare(image_bytes: bytes, max_side: int = 512) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Не удалось декодировать изображение")
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr


# ---------- Общий расчёт ----------

def _compute(bgr: np.ndarray):
    h, w = bgr.shape[:2]
    frame_area = float(h * w)

    skin = skin_mask(bgr)
    person = person_mask_grabcut(bgr)
    person_area = float((person > 0).sum())

    if person_area < 0.10 * frame_area:
        raise ValueError("Не удалось найти человека на фото (силуэт слишком мал)")

    skin_on_person = cv2.bitwise_and(skin, person)

    skin_ratio_person = float((skin_on_person > 0).sum()) / person_area
    global_skin = float((skin > 0).sum()) / frame_area
    person_coverage = person_area / frame_area

    penalty = texture_penalty(bgr, skin)
    fill = is_fill_background(bgr, skin, penalty)

    if fill:
        effective = 0.1
    else:
        effective = skin_ratio_person

    effective = max(0.0, min(1.0, effective))
    score = max(0.0, min(100.0, 100.0 * effective))

    # Сетка 3x3 по силуэту
    grid = []
    for gy in range(3):
        row = []
        for gx in range(3):
            ys, ye = gy * h // 3, (gy + 1) * h // 3
            xs, xe = gx * w // 3, (gx + 1) * w // 3
            p_area = float((person[ys:ye, xs:xe] > 0).sum())
            s_area = float((skin_on_person[ys:ye, xs:xe] > 0).sum())
            row.append(round(s_area / p_area, 4) if p_area > 0 else 0.0)
        grid.append(row)

    result = {
        "skin_ratio_person": round(skin_ratio_person, 4),
        "global_skin": round(global_skin, 4),
        "texture_penalty": round(penalty, 3),
        "effective_skin": round(effective, 4),
        "person_coverage": round(person_coverage, 4),
        "is_fill_background": bool(fill),
        "grid": grid,
        "score": round(score, 1),
    }
    return result, person, skin_on_person


def analyze(image_bytes: bytes, max_side: int = 512) -> dict:
    bgr = _prepare(image_bytes, max_side)
    result, _, _ = _compute(bgr)
    return result


# ---------- Визуализация ----------

def render_debug(image_bytes: bytes, max_side: int = 512) -> bytes:
    """PNG: зелёный контур силуэта, красная кожа на человеке, сетка 3x3, подпись."""
    bgr = _prepare(image_bytes, max_side)
    result, person, skin_on_person = _compute(bgr)

    vis = bgr.copy()
    overlay = vis.copy()
    overlay[skin_on_person > 0] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)

    contours, _ = cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

    h, w = vis.shape[:2]
    for i in range(1, 3):
        cv2.line(vis, (w * i // 3, 0), (w * i // 3, h), (0, 255, 0), 1)
        cv2.line(vis, (0, h * i // 3), (w, h * i // 3), (0, 255, 0), 1)

    label = (
        f"score={result['score']:.1f} "
        f"global={result['global_skin']:.2f} "
        f"person={result['skin_ratio_person']:.2f} "
        f"cov={result['person_coverage']:.2f} "
        f"fill={int(result['is_fill_background'])}"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.5, 1
    (tw, th), base = cv2.getTextSize(label, font, scale, thick)
    cv2.rectangle(vis, (0, 0), (tw + 10, th + base + 10), (0, 0, 0), -1)
    cv2.putText(vis, label, (5, th + 5), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        raise ValueError("Не удалось закодировать PNG")
    return buf.tobytes()
