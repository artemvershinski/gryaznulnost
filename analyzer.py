import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ============================================================
# БЛОК 1. Маска кожи
# ============================================================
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

# ============================================================
# БЛОК 2. Лицо
# ============================================================
def find_face(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(30, 30))
    if len(faces) > 0:
        return max(faces, key=lambda f: f[2] * f[3])
    return None

# ============================================================
# БЛОК 3. Силуэт с проверкой на человекоподобность
# ============================================================
def find_silhouette(bgr: np.ndarray, skin: np.ndarray):
    h, w = bgr.shape[:2]
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[int(h*0.1):int(h*0.9), int(w*0.1):int(w*0.9)] = cv2.GC_PR_FGD
    
    skin_largest = np.zeros_like(skin)
    contours, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) > 1000:
            cv2.drawContours(skin_largest, [c], -1, 255, -1)
    mask[skin_largest > 0] = cv2.GC_PR_FGD
    
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    try:
        cv2.grabCut(bgr, mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
        
    person = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    kernel = np.ones((15, 15), np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
        
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    
    frame_area = h * w
    if area < 0.05 * frame_area or area > 0.95 * frame_area:
        return None
        
    x, y, bw, bh = cv2.boundingRect(c)
    
    aspect = bh / float(bw) if bw > 0 else 0
    if aspect < 1.2 or aspect > 4.0:
        return None
        
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0
    if solidity < 0.55:
        return None
        
    person_clean = np.zeros((h, w), np.uint8)
    cv2.drawContours(person_clean, [c], -1, 255, -1)
    
    top_third_y = y + bh // 3
    bottom_third_y = y + 2 * bh // 3
    
    top_slice = person_clean[top_third_y-5:top_third_y+5, x:x+bw]
    bottom_slice = person_clean[bottom_third_y-5:bottom_third_y+5, x:x+bw]
    
    top_width = (top_slice > 0).sum(axis=1).max() if top_slice.size > 0 else 0
    bottom_width = (bottom_slice > 0).sum(axis=1).max() if bottom_slice.size > 0 else 0
    
    if top_width > 0 and bottom_width > 0:
        if top_width > bottom_width * 1.5:
            return None

    return person_clean

# ============================================================
# БЛОК 4. Кожа на силуэте
# ============================================================
def compute_skin_on_silhouette(bgr: np.ndarray, skin: np.ndarray, person: np.ndarray):
    person_area = float((person > 0).sum())
    if person_area < 100:
        return 0.0
    skin_on_person = cv2.bitwise_and(skin, person)
    skin_area = float((skin_on_person > 0).sum())
    return float(max(0.0, min(1.0, skin_area / person_area)))

# ============================================================
# БЛОК 5. Доп. метрики
# ============================================================
def compute_outfit_score(bgr, face):
    h, w = bgr.shape[:2]
    if face is not None:
        fx, fy, fw, fh = face
        x1, x2 = max(0, fx - int(fw * 1.2)), min(w, fx + fw + int(fw * 1.2))
        y1, y2 = min(h - 1, fy + int(fh * 1.2)), h
    else:
        x1, x2, y1, y2 = int(w * 0.2), int(w * 0.8), int(h * 0.5), int(h * 0.95)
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
    if mx2 <= mx1 or my2 <= my1: return 0.0
    mouth_crop = bgr[my1:my2, mx1:mx2]
    hsv = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    red1 = (hh <= 10) & (ss >= 120) & (vv >= 40)
    red2 = (hh >= 160) & (ss >= 120) & (vv >= 40)
    return min(1.0, (float((red1 | red2).sum()) / float(hh.size)) * 3.0)

def compute_accessories(bgr, face):
    score = 0.0
    h, w = bgr.shape[:2]
    if face is not None:
        fx, fy, fw, fh = face
        eye_roi = bgr[fy:fy+int(fh*0.4), fx:fx+fw]
        if eye_roi.size > 0:
            hsv_eye = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2HSV)
            _, s, v = cv2.split(hsv_eye)
            if ((v < 60) & (s < 80)).sum() / (v.size) > 0.15: score += 0.3
        neck_roi = bgr[fy+int(fh*0.8):min(h, fy+int(fh*1.5)), fx:fx+fw]
        if neck_roi.size > 0:
            hsv_neck = cv2.cvtColor(neck_roi, cv2.COLOR_BGR2HSV)
            _, ss_n, vv_n = cv2.split(hsv_neck)
            if ((ss_n > 150) & (vv_n > 150)).sum() / (ss_n.size) > 0.05: score += 0.2
    return float(min(1.0, score))

# ============================================================
# БЛОК 6. Главный расчёт
# ============================================================
def _compute(image_bytes: bytes, max_side: int = 768):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None: 
        raise ValueError("Не удалось декодировать изображение")

    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0: bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))

    face = find_face(bgr)
    skin = skin_mask(bgr)
    person = find_silhouette(bgr, skin)
    
    if person is None:
        return None, bgr, skin, None, face

    skin_ratio = compute_skin_on_silhouette(bgr, skin, person)
    outfit_score = compute_outfit_score(bgr, face)
    makeup_score = compute_makeup_score(bgr, face)
    accessories_score = compute_accessories(bgr, face)

    if skin_ratio >= 0.75:
        final = 0.95 * skin_ratio + 0.05 * max(outfit_score, makeup_score, accessories_score)
    elif skin_ratio >= 0.40:
        final = 0.60 * skin_ratio + 0.40 * (outfit_score * 0.4 + makeup_score * 0.3 + accessories_score * 0.3)
    else:
        base = (0.40 * skin_ratio + 0.30 * outfit_score + 0.15 * makeup_score + 0.15 * accessories_score)
        final = base + (0.05 if face is not None else 0.0)

    final = float(max(0.0, min(1.0, final)))
    raw_score = round(final * 100.0, 1)

    # --- ПРАВИЛО +15 ---
    if raw_score > 20.0:
        score = min(100.0, raw_score + 15.0)
    else:
        score = raw_score

    return {
        "score": round(score, 1),
        "base_score": round(raw_score, 1),
        "skin_ratio": round(skin_ratio, 3),
        "outfit_score": round(outfit_score, 3),
        "makeup_score": round(makeup_score, 3),
        "accessories_score": round(accessories_score, 3),
        "face_found": face is not None,
    }, bgr, skin, person, face

def analyze(image_bytes: bytes, max_side: int = 768) -> dict:
    result, _, _, _, _ = _compute(image_bytes, max_side)
    return result

# ============================================================
# БЛОК 7. Визуализация (только для админа)
# ============================================================
def render_debug(image_bytes: bytes, max_side: int = 768) -> bytes:
    result, bgr, skin, person, face = _compute(image_bytes, max_side)
    if result is None:
        raise ValueError("Силуэт не найден")
    
    vis = bgr.copy()
    contours, _ = cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    
    skin_on_person = cv2.bitwise_and(skin, person)
    overlay = vis.copy()
    overlay[skin_on_person > 0] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)

    if face is not None:
        fx, fy, fw, fh = face
        cv2.rectangle(vis, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 2)

    label = f"score={result['score']:.0f} (base={result['base_score']:.0f}) skin={result['skin_ratio']:.2f} outfit={result['outfit_score']:.2f}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(vis, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", vis)
    if not ok: raise ValueError("Не удалось закодировать PNG")
    return buf.tobytes()
