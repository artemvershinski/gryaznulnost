import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ---------- 1. Гибридная маска кожи ----------

def _skin_mask_color(bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    y, cr, cb = cv2.split(ycrcb)
    m1 = ((cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 130) & (y >= 50)).astype(np.uint8) * 255
    h, s, v = cv2.split(hsv)
    m2 = ((h >= 0) & (h <= 25) & (s >= 40) & (s <= 180) & (v >= 50)).astype(np.uint8) * 255
    return cv2.bitwise_and(m1, m2)

def _skin_mask_adaptive(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    _ = clahe.apply(gray)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    _, cr, _ = cv2.split(ycrcb)
    cr_blur = cv2.GaussianBlur(cr, (5, 5), 0)
    _, mask_otsu = cv2.threshold(cr_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.bitwise_and(mask_otsu, _skin_mask_color(bgr))

def skin_mask(bgr: np.ndarray) -> np.ndarray:
    m_color = _skin_mask_color(bgr)
    m_adaptive = _skin_mask_adaptive(bgr)
    if (m_adaptive > 0).sum() > (m_color > 0).sum() * 0.8:
        mask = m_adaptive
    else:
        mask = m_color
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_open = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < 500:
            mask[labels == i] = 0
    return mask

# ---------- 2. Лицо и ROI ----------

def find_face(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(40, 40))
    if len(faces) > 0:
        return max(faces, key=lambda f: f[2] * f[3])
    return None

def build_person_roi(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    roi = np.zeros((h, w), np.uint8)
    face = find_face(bgr)
    if face is not None:
        fx, fy, fw, fh = face
        roi_x1 = max(0, fx - int(fw * 1.0))
        roi_x2 = min(w, fx + fw + int(fw * 1.0))
        roi_y1 = max(0, fy - int(fh * 0.5))
        roi_y2 = h
        roi[roi_y1:roi_y2, roi_x1:roi_x2] = 255
    else:
        roi[int(h*0.15):int(h*0.85), int(w*0.15):int(w*0.85)] = 255
    return roi

# ---------- 3. Силуэт ----------

def refine_person_mask(bgr: np.ndarray, skin: np.ndarray, roi: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc_mask[roi > 0] = cv2.GC_PR_FGD
    skin_hint = cv2.bitwise_and(skin, roi)
    gc_mask[skin_hint > 0] = cv2.GC_PR_FGD
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 7, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((h, w), np.uint8)
    person = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (15, 15))
    sq_mean = cv2.boxFilter(gray**2, -1, (15, 15))
    std = np.sqrt(np.maximum(sq_mean - mean**2, 0))
    person_area = (person > 0).sum()
    if person_area > 0:
        mean_std = std[person > 0].mean()
        if mean_std < 12.0:
            person[:] = 0
    num, labels, stats, _ = cv2.connectedComponentsWithStats(person, connectivity=8)
    if num > 1:
        best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        person = (labels == best).astype(np.uint8) * 255
    return person

# ---------- 4. Расчет ----------

def _compute(image_bytes: bytes, max_side: int = 768):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Не удалось декодировать")
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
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
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (15, 15))
    sq_mean = cv2.boxFilter(gray**2, -1, (15, 15))
    std = np.sqrt(np.maximum(sq_mean - mean**2, 0))
    mean_std = std[skin_on_person > 0].mean() if skin_on_person.sum() > 0 else 0
    if skin_ratio > 0.85 and mean_std < 10.0:
        score = 10.0
        skin_ratio = 0.1
        fill = True
    else:
        score = skin_ratio * 100.0
        fill = False
    return {
        "score": round(min(100.0, max(0.0, score)), 1),
        "skin_ratio_person": round(skin_ratio, 3),
        "person_area_ratio": round(person_area / frame_area, 3),
        "is_fill_background": fill,
    }, bgr, person, skin_on_person

def analyze(image_bytes: bytes, max_side: int = 768) -> dict:
    result, _, _, _ = _compute(image_bytes, max_side)
    return result

# ---------- 5. Визуализация (то, чего не хватало) ----------

def render_debug(image_bytes: bytes, max_side: int = 768) -> bytes:
    result, bgr, person, skin_on_person = _compute(image_bytes, max_side)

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
        f"person={result['skin_ratio_person']:.2f} "
        f"cov={result['person_area_ratio']:.2f} "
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
