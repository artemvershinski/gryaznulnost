import cv2
import numpy as np

# Каскады Хаара (встроены в OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')


# ============================================================
# БЛОК 1. Маска кожи (HSV + YCrCb)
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
# БЛОК 2. Поиск лица и его частей
# ============================================================

def find_face(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(30, 30))
    if len(faces) > 0:
        return max(faces, key=lambda f: f[2] * f[3])
    return None


def face_regions(face):
    """Делит найденное лицо на условные зоны: глаза, рот."""
    if face is None:
        return None
    fx, fy, fw, fh = face
    eyes_roi = (fx, fy, fw, int(fh * 0.5))
    mouth_roi = (fx + int(fw * 0.2), fy + int(fh * 0.6), int(fw * 0.6), int(fh * 0.3))
    return {"eyes": eyes_roi, "mouth": mouth_roi}


# ============================================================
# БЛОК 3. Оценка кожи
# ============================================================

def compute_skin_score(bgr, skin, face):
    h, w = bgr.shape[:2]
    frame_area = float(h * w)
    skin_area = float((skin > 0).sum())

    # Если лица нет и кожи мало — низкий скор
    if face is None and skin_area < 0.005 * frame_area:
        return 0.05, 0.0, "skin: кожа не найдена"

    # Проверка на заливку по текстуре
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (15, 15))
    sq_mean = cv2.boxFilter(gray ** 2, -1, (15, 15))
    std = np.sqrt(np.maximum(sq_mean - mean ** 2, 0))
    mean_std = float(std[skin > 0].mean()) if skin_area > 0 else 0.0

    if skin_area / frame_area > 0.85 and mean_std < 10.0 and face is None:
        return 0.1, 0.1, "skin: похоже на заливку фоном"

    if face is not None:
        fx, fy, fw, fh = face
        body_area = float(min(w, fw * 3.0) * h)
        ratio = skin_area / max(body_area, 1.0)
    else:
        ratio = skin_area / frame_area

    ratio = float(max(0.0, min(1.0, ratio)))
    return ratio, ratio, f"skin: {ratio:.2f}"


# ============================================================
# БЛОК 4. Оценка одежды (насыщенность + яркость в области торса)
# ============================================================

def compute_outfit_score(bgr, face):
    """
    Яркая / неоновая / пёстрая одежда = высокий скор.
    Тёмная / однотонная / нейтральная = низкий.
    """
    h, w = bgr.shape[:2]
    if face is not None:
        fx, fy, fw, fh = face
        x1 = max(0, fx - int(fw * 1.2))
        x2 = min(w, fx + fw + int(fw * 1.2))
        y1 = min(h - 1, fy + int(fh * 1.2))
        y2 = h
    else:
        x1, x2 = int(w * 0.2), int(w * 0.8)
        y1, y2 = int(h * 0.5), int(h * 0.95)

    if x2 <= x1 or y2 <= y1:
        return 0.3, "outfit: нет области"

    crop = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)

    # Пиксели с высокой насыщенностью (яркая одежда)
    bright_mask = (ss >= 100) & (vv >= 80)
    bright_ratio = float(bright_mask.sum()) / float(bright_mask.size)

    # Пёстрость: стандартное отклонение тона
    hue_std = float(hh.std()) if hh.size > 0 else 0.0
    variegated = min(1.0, hue_std / 60.0)

    score = 0.6 * bright_ratio + 0.4 * variegated
    score = float(max(0.0, min(1.0, score)))
    return score, f"outfit: bright={bright_ratio:.2f} hue_std={hue_std:.1f}"


# ============================================================
# БЛОК 5. Оценка макияжа (помада + тени)
# ============================================================

def compute_makeup_score(bgr, face):
    """
    Красная помада + красноватые тени на глазах = высокий скор.
    Только если лицо найдено.
    """
    if face is None:
        return 0.0, "makeup: лицо не найдено"

    regions = face_regions(face)
    if regions is None:
        return 0.0, "makeup: нет зон"

    h, w = bgr.shape[:2]

    # --- Помада ---
    mx, my, mw, mh = regions["mouth"]
    mx1, my1 = max(0, mx), max(0, my)
    mx2, my2 = min(w, mx + mw), min(h, my + mh)
    lip_score = 0.0
    if mx2 > mx1 and my2 > my1:
        mouth_crop = bgr[my1:my2, mx1:mx2]
        hsv = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2HSV)
        hh, ss, vv = cv2.split(hsv)
        # Красная помада: H около 0 или 170-179, высокая S, средняя V
        red1 = (hh <= 10) & (ss >= 120) & (vv >= 40)
        red2 = (hh >= 160) & (ss >= 120) & (vv >= 40)
        lip_ratio = float((red1 | red2).sum()) / float(hh.size)
        lip_score = min(1.0, lip_ratio * 3.0)

    # --- Тени на глазах ---
    ex, ey, ew, eh = regions["eyes"]
    ex1, ey1 = max(0, ex), max(0, ey)
    ex2, ey2 = min(w, ex + ew), min(h, ey + eh)
    eye_score = 0.0
    if ex2 > ex1 and ey2 > ey1:
        eye_crop = bgr[ey1:ey2, ex1:ex2]
        hsv = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2HSV)
        hh, ss, vv = cv2.split(hsv)
        # Тени: тёмные фиолетовые/синие/коричневые пятна с высокой S
        shadow = (ss >= 100) & (vv >= 30) & (vv <= 150)
        shadow_ratio = float(shadow.sum()) / float(hh.size)
        eye_score = min(1.0, shadow_ratio * 2.0)

    score = 0.7 * lip_score + 0.3 * eye_score
    score = float(max(0.0, min(1.0, score)))
    return score, f"makeup: lip={lip_score:.2f} eye={eye_score:.2f}"


# ============================================================
# БЛОК 6. Палитра и тёмные пиксели
# ============================================================

def compute_palette_score(bgr):
    """
    Пёстрость и контраст всей палитры. Штраф за монохром (всё чёрное / всё однотонное).
    """
    small = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)

    # Пёстрость: std тона
    hue_std = float(hh.std())
    variegated = min(1.0, hue_std / 50.0)

    # Яркость: доля цветных пикселей
    colorful = float(((ss >= 80) & (vv >= 60)).sum()) / float(hh.size)

    # Контраст: std яркости
    contrast = min(1.0, float(vv.std()) / 60.0)

    score = 0.4 * variegated + 0.4 * colorful + 0.2 * contrast
    score = float(max(0.0, min(1.0, score)))
    return score, f"palette: var={variegated:.2f} color={colorful:.2f} contrast={contrast:.2f}"


def compute_dark_score(bgr):
    """
    Доля очень тёмных пикселей. Чем больше — тем «темнее» образ.
    Возвращает 1.0 если всё тёмное (это штраф).
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    dark = (v < 50) & (s < 100)
    dark_ratio = float(dark.sum()) / float(dark.size)
    return float(max(0.0, min(1.0, dark_ratio))), f"dark: {dark_ratio:.2f}"


# ============================================================
# БЛОК 7. Главный расчёт
# ============================================================

def _compute(image_bytes: bytes, max_side: int = 768):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Не удалось декодировать изображение")

    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))

    face = find_face(bgr)
    skin = skin_mask(bgr)

    skin_score, skin_ratio, skin_note = compute_skin_score(bgr, skin, face)
    outfit_score, outfit_note = compute_outfit_score(bgr, face)
    makeup_score, makeup_note = compute_makeup_score(bgr, face)
    palette_score, palette_note = compute_palette_score(bgr)
    dark_score, dark_note = compute_dark_score(bgr)

    # Итоговая формула
    base = (
        0.40 * skin_score +
        0.25 * outfit_score +
        0.15 * makeup_score +
        0.10 * palette_score
    )

    # Штраф за «всё чёрное»: если dark_score > 0.7 — снижаем
    dark_penalty = 1.0 - 0.4 * max(0.0, dark_score - 0.5)  # от 1.0 до 0.8

    # Бонус за лицо
    face_bonus = 0.05 if face is not None else 0.0

    final = (base * dark_penalty) + face_bonus
    final = float(max(0.0, min(1.0, final)))
    score = round(final * 100.0, 1)

    result = {
        "score": score,
        "skin_score": round(skin_score, 3),
        "skin_ratio": round(skin_ratio, 3),
        "outfit_score": round(outfit_score, 3),
        "makeup_score": round(makeup_score, 3),
        "palette_score": round(palette_score, 3),
        "dark_score": round(dark_score, 3),
        "face_found": face is not None,
        "notes": [skin_note, outfit_note, makeup_note, palette_note, dark_note],
    }
    return result, bgr, skin, face


def analyze(image_bytes: bytes, max_side: int = 768) -> dict:
    result, _, _, _ = _compute(image_bytes, max_side)
    return result


# ============================================================
# БЛОК 8. Визуализация
# ============================================================

def render_debug(image_bytes: bytes, max_side: int = 768) -> bytes:
    result, bgr, skin, face = _compute(image_bytes, max_side)

    vis = bgr.copy()
    overlay = vis.copy()
    overlay[skin > 0] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)

    if face is not None:
        fx, fy, fw, fh = face
        cv2.rectangle(vis, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
        regions = face_regions(face)
        if regions:
            ex, ey, ew, eh = regions["eyes"]
            cv2.rectangle(vis, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 1)
            mx, my, mw, mh = regions["mouth"]
            cv2.rectangle(vis, (mx, my), (mx + mw, my + mh), (255, 0, 255), 1)

    label = (
        f"score={result['score']:.1f} "
        f"skin={result['skin_score']:.2f} "
        f"outfit={result['outfit_score']:.2f} "
        f"makeup={result['makeup_score']:.2f} "
        f"face={int(result['face_found'])}"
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
