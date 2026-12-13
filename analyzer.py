import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Карта весов 8x8
WEIGHT_MAP_8X8 = np.array([
    [0.1, 0.1, 0.2, 0.3, 0.3, 0.2, 0.1, 0.1],
    [0.2, 0.3, 0.4, 0.5, 0.5, 0.4, 0.3, 0.2],
    [0.3, 0.5, 0.7, 0.8, 0.8, 0.7, 0.5, 0.3],
    [0.4, 0.6, 0.9, 1.0, 1.0, 0.9, 0.6, 0.4],
    [0.4, 0.6, 0.9, 1.0, 1.0, 0.9, 0.6, 0.4],
    [0.3, 0.5, 0.7, 0.8, 0.8, 0.7, 0.5, 0.3],
    [0.2, 0.3, 0.4, 0.5, 0.5, 0.4, 0.3, 0.2],
    [0.1, 0.1, 0.2, 0.3, 0.3, 0.2, 0.1, 0.1],
])

def skin_mask(bgr: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(bgr, (7, 7), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
    h, s, v = cv2.split(hsv)
    y, cr, cb = cv2.split(ycrcb)
    m_hsv = (h >= 0) & (h <= 25) & (s >= 40) & (s <= 180) & (v >= 50)
    m_ycrcb = (cr >= 135) & (cr <= 175) & (cb >= 80) & (cb <= 130) & (y >= 40)
    mask = (m_hsv & m_ycrcb).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def find_face(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(30, 30))
    if len(faces) > 0:
        return max(faces, key=lambda f: f[2] * f[3])
    return None

def compute_skin_score_grid(bgr: np.ndarray, skin: np.ndarray):
    h, w = bgr.shape[:2]
    grid_h, grid_w = h // 8, w // 8
    active_sum = 0.0
    weight_total = 0.0
    ratios = []

    for i in range(8):
        for j in range(8):
            cell_skin = skin[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
            cell_area = float(cell_skin.size)
            if cell_area == 0: continue
            ratio = float((cell_skin > 0).sum()) / cell_area
            ratios.append(ratio)
            if ratio < 0.01: continue
            weight = WEIGHT_MAP_8X8[i, j]
            active_sum += ratio * weight
            weight_total += weight

    final_ratio = active_sum / weight_total if weight_total > 0 else 0.0
    std_ratio = float(np.std(ratios)) if ratios else 0.0
    return final_ratio, std_ratio

def compute_outfit_score(bgr, face):
    h, w = bgr.shape[:2]
    if face is not None:
        fx, fy, fw, fh = face
        x1, x2 = max(0, fx - int(fw * 1.2)), min(w, fx + fw + int(fw * 1.2))
        y1, y2 = min(h - 1, fy + int(fh * 1.2)), h
    else:
        x1, x2 = int(w * 0.2), int(w * 0.8)
        y1, y2 = int(h * 0.5), int(h * 0.95)
    
    if x2 <= x1 or y2 <= y1: return 0.3
    crop = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    bright_ratio = float(((ss >= 100) & (vv >= 80)).sum()) / float(hh.size)
    hue_std = float(hh.std()) if hh.size > 0 else 0.0
    variegated = min(1.0, hue_std / 60.0)
    return float(max(0.0, min(1.0, 0.6 * bright_ratio + 0.4 * variegated)))

def compute_makeup_score(bgr, face):
    if face is None: return 0.0
    fx, fy, fw, fh = face
    h, w = bgr.shape[:2]
    mx, my, mw, mh = fx + int(fw * 0.2), fy + int(fh * 0.6), int(fw * 0.6), int(fh * 0.3)
    mx1, my1 = max(0, mx), max(0, my)
    mx2, my2 = min(w, mx + mw), min(h, my + mh)
    lip_score = 0.0
    if mx2 > mx1 and my2 > my1:
        mouth_crop = bgr[my1:my2, mx1:mx2]
        hsv = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2HSV)
        hh, ss, vv = cv2.split(hsv)
        red1 = (hh <= 10) & (ss >= 120) & (vv >= 40)
        red2 = (hh >= 160) & (ss >= 120) & (vv >= 40)
        lip_score = min(1.0, (float((red1 | red2).sum()) / float(hh.size)) * 3.0)
    return lip_score

def compute_palette_score(bgr):
    small = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    variegated = min(1.0, float(hh.std()) / 50.0)
    colorful = float(((ss >= 80) & (vv >= 60)).sum()) / float(hh.size)
    contrast = min(1.0, float(vv.std()) / 60.0)
    return float(max(0.0, min(1.0, 0.4 * variegated + 0.4 * colorful + 0.2 * contrast)))

def compute_dark_score(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    dark = (v < 50) & (s < 100)
    return float(max(0.0, min(1.0, float(dark.sum()) / float(dark.size))))

def _compute(image_bytes: bytes, max_side: int = 768):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None: raise ValueError("Не удалось декодировать изображение")

    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0: bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))

    face = find_face(bgr)
    skin = skin_mask(bgr)
    
    skin_score, skin_std = compute_skin_score_grid(bgr, skin)
    
    # Защита от заливки: если std < 0.05 и score > 0.8 — это равномерный фон
    if skin_score > 0.8 and skin_std < 0.05:
        skin_score = 0.1
        
    outfit_score = compute_outfit_score(bgr, face)
    makeup_score = compute_makeup_score(bgr, face)
    palette_score = compute_palette_score(bgr)
    dark_score = compute_dark_score(bgr)

    # Нелинейная логика
    if skin_score >= 0.75:
        final = 0.90 * skin_score + 0.10 * max(outfit_score, makeup_score)
    elif skin_score >= 0.40:
        final = 0.60 * skin_score + 0.40 * (outfit_score * 0.6 + makeup_score * 0.4)
    else:
        base = (0.40 * skin_score + 0.25 * outfit_score + 0.15 * makeup_score + 0.10 * palette_score)
        dark_penalty = 1.0 - 0.4 * max(0.0, dark_score - 0.5)
        final = (base * dark_penalty) + (0.05 if face is not None else 0.0)

    final = float(max(0.0, min(1.0, final)))
    return {
        "score": round(final * 100.0, 1),
        "skin_score": round(skin_score, 3),
        "outfit_score": round(outfit_score, 3),
        "makeup_score": round(makeup_score, 3),
        "palette_score": round(palette_score, 3),
        "dark_score": round(dark_score, 3),
        "face_found": face is not None,
    }, bgr, skin, face

def analyze(image_bytes: bytes, max_side: int = 768) -> dict:
    result, _, _, _ = _compute(image_bytes, max_side)
    return result

def render_debug(image_bytes: bytes, max_side: int = 768) -> bytes:
    result, bgr, skin, face = _compute(image_bytes, max_side)
    vis = bgr.copy()
    overlay = vis.copy()
    overlay[skin > 0] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)

    if face is not None:
        fx, fy, fw, fh = face
        cv2.rectangle(vis, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)

    h, w = vis.shape[:2]
    for i in range(1, 8):
        cv2.line(vis, (w * i // 8, 0), (w * i // 8, h), (0, 255, 0), 1)
        cv2.line(vis, (0, h * i // 8), (w, h * i // 8), (0, 255, 0), 1)

    label = f"score={result['score']:.1f} skin={result['skin_score']:.2f} outfit={result['outfit_score']:.2f} face={int(result['face_found'])}"
    cv2.rectangle(vis, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(vis, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", vis)
    if not ok: raise ValueError("Не удалось закодировать PNG")
    return buf.tobytes()
