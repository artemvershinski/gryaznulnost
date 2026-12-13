import cv2
import numpy as np


# ---------- Маска кожи (цветовые пороги, без ИИ) ----------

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
    votes = (m1 > 0).astype(np.uint8) + (m2 > 0).astype(np.uint8) + (m3 > 0).astype(np.uint8)
    mask = (votes >= 2).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# ---------- Силуэт человека (GrabCut, без ИИ) ----------

def person_mask_grabcut(bgr: np.ndarray) -> np.ndarray:
    """GrabCut с центральным прямоугольником. Возвращает 0/255 маску человека."""
    h, w = bgr.shape[:2]
    # Центральный прямоугольник: 10% отступ по краям
    rect = (int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.8))

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # Если GrabCut не смог — возвращаем пустую маску
        return np.zeros((h, w), np.uint8)

    # 0 и 2 — фон, 1 и 3 — передний план
    person = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)

    # Морфология: закрыть дыры, убрать шум
    kernel = np.ones((7, 7), np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, kernel)
    person = cv2.morphologyEx(person, cv2.MORPH_OPEN, kernel)
    return person


# ---------- Текстурный штраф: «кожа» ли это или ткань телесного цвета ----------

def texture_penalty(bgr: np.ndarray, skin: np.ndarray) -> float:
    """
    Если внутри маски кожи высокая локальная дисперсия — это скорее ткань
    (кружево, принт, сетка), а не голая кожа. Возвращает множитель 0.5..1.0.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Локальное std через boxFilter
    mean = cv2.boxFilter(gray.astype(np.float32), -1, (9, 9))
    sq_mean = cv2.boxFilter((gray.astype(np.float32)) ** 2, -1, (9, 9))
    std = np.sqrt(np.maximum(sq_mean - mean ** 2, 0))

    vals = std[skin > 0]
    if vals.size == 0:
        return 1.0

    mean_std = float(vals.mean())
    # Эмпирика: гладкая кожа std ~5-15, ткань с принтом ~25-50
    if mean_std <= 15.0:
        return 1.0
    if mean_std >= 40.0:
        return 0.5
    # Линейная интерполяция 15..40 -> 1.0..0.5
    return 1.0 - 0.5 * (mean_std - 15.0) / 25.0


# ---------- Подготовка изображения ----------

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


# ---------- Основной анализ ----------

def analyze(image_bytes: bytes, max_side: int = 512) -> dict:
    bgr = _prepare(image_bytes, max_side)
    h, w = bgr.shape[:2]
    frame_area = float(h * w)

    person = person_mask_grabcut(bgr)
    person_area = float((person > 0).sum())

    if person_area < 0.10 * frame_area:
        raise ValueError("Не удалось найти человека на фото (силуэт слишком мал)")

    skin = skin_mask(bgr)
    skin_on_person = cv2.bitwise_and(skin, person)

    skin_ratio_person = float((skin_on_person > 0).sum()) / person_area

    penalty = texture_penalty(bgr, skin_on_person)
    effective_skin = skin_ratio_person * penalty

    # Нелинейная шкала: 0.5 -> 61, 0.8 -> 85, 0.95 -> 96
    score = 100.0 * (max(0.0, min(1.0, effective_skin)) ** 0.7)
    score = max(0.0, min(100.0, score))

    # Сетка 3x3 по силуэту (для отладки)
    grid = []
    for gy in range(3):
        row = []
        for gx in range(3):
            cell_person = person[gy * h // 3:(gy + 1) * h // 3, gx * w // 3:(gx + 1) * w // 3]
            cell_skin = skin_on_person[gy * h // 3:(gy + 1) * h // 3, gx * w // 3:(gx + 1) * w // 3]
            p_area = float((cell_person > 0).sum())
            s_area = float((cell_skin > 0).sum())
            row.append(round(s_area / p_area, 4) if p_area > 0 else 0.0)
        grid.append(row)

    return {
        "skin_ratio_person": round(skin_ratio_person, 4),
        "texture_penalty": round(penalty, 3),
        "effective_skin": round(effective_skin, 4),
        "person_coverage": round(person_area / frame_area, 4),
        "grid": grid,
        "score": round(score, 1),
    }


# ---------- Визуализация ----------

def render_debug(image_bytes: bytes, max_side: int = 512) -> bytes:
    """PNG: зелёный контур силуэта, красным — кожа на человеке, сетка 3x3."""
    bgr = _prepare(image_bytes, max_side)
    person = person_mask_grabcut(bgr)
    skin = skin_mask(bgr)
    skin_on_person = cv2.bitwise_and(skin, person)

    vis = bgr.copy()
    overlay = vis.copy()
    overlay[skin_on_person > 0] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)

    # Контур силуэта
    contours, _ = cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

    h, w = vis.shape[:2]
    for i in range(1, 3):
        cv2.line(vis, (w * i // 3, 0), (w * i // 3, h), (0, 255, 0), 1)
        cv2.line(vis, (0, h * i // 3), (w, h * i // 3), (0, 255, 0), 1)

    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        raise ValueError("Не удалось закодировать PNG")
    return buf.tobytes()
