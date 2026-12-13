import cv2
import numpy as np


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
    mask1 = (h >= 0) & (h <= 25) & (s >= 40) & (s <= 180) & (v >= 60)
    mask2 = (h >= 335) & (h <= 180) & (s >= 40) & (s <= 180) & (v >= 60)
    # OpenCV hue range is 0..179, so 335..360 wraps to 0..25 already.
    mask = mask1 | mask2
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
    """Комбинированная маска кожи: голосование 2 из 3 методов."""
    m1 = _skin_mask_ycbcr(bgr)
    m2 = _skin_mask_hsv(bgr)
    m3 = _skin_mask_kovac(bgr)
    votes = (m1 > 0).astype(np.uint8) + (m2 > 0).astype(np.uint8) + (m3 > 0).astype(np.uint8)
    mask = (votes >= 2).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def silhouette_fill_ratio(bgr: np.ndarray) -> float:
    """Грубая оценка заполненности силуэта: площадь крупнейшего контура / площадь bbox."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    x, y, w, h = cv2.boundingRect(c)
    bbox = w * h
    if bbox == 0:
        return 0.0
    return float(area) / float(bbox)


def analyze(image_bytes: bytes, max_side: int = 512) -> dict:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Не удалось декодировать изображение")

    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    mask = skin_mask(bgr)
    total = mask.size
    skin_ratio = float((mask > 0).sum()) / float(total)

    # Сетка 3x3
    h, w = mask.shape
    grid = []
    for gy in range(3):
        row = []
        for gx in range(3):
            cell = mask[gy * h // 3:(gy + 1) * h // 3, gx * w // 3:(gx + 1) * w // 3]
            row.append(float((cell > 0).sum()) / float(cell.size))
        grid.append(row)

    center_skin = (grid[0][1] + grid[1][1] + grid[2][1]) / 3.0
    fill = silhouette_fill_ratio(bgr)

    # Эвристический скор 0..100
    score = 100.0 * (
        0.55 * min(skin_ratio * 2.0, 1.0) +
        0.30 * min(center_skin * 1.5, 1.0) +
        0.15 * max(0.0, 1.0 - fill)
    )
    score = max(0.0, min(100.0, score))

    return {
        "skin_ratio": round(skin_ratio, 4),
        "center_skin": round(center_skin, 4),
        "fill_ratio": round(fill, 4),
        "grid": [[round(v, 4) for v in row] for row in grid],
        "score": round(score, 1),
    }


def render_debug(image_bytes: bytes, max_side: int = 512) -> bytes:
    """Возвращает PNG с наложенной маской кожи — для отладки и прозрачности."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    mask = skin_mask(bgr)
    overlay = bgr.copy()
    overlay[mask > 0] = (0, 0, 255)
    vis = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0)

    h, w = vis.shape[:2]
    for i in range(1, 3):
        cv2.line(vis, (w * i // 3, 0), (w * i // 3, h), (0, 255, 0), 1)
        cv2.line(vis, (0, h * i // 3), (w, h * i // 3), (0, 255, 0), 1)

    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        raise ValueError("Не удалось закодировать PNG")
    return buf.tobytes()import cv2
import numpy as np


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
    mask1 = (h >= 0) & (h <= 25) & (s >= 40) & (s <= 180) & (v >= 60)
    mask2 = (h >= 335) & (h <= 180) & (s >= 40) & (s <= 180) & (v >= 60)
    # OpenCV hue range is 0..179, so 335..360 wraps to 0..25 already.
    mask = mask1 | mask2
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
    """Комбинированная маска кожи: голосование 2 из 3 методов."""
    m1 = _skin_mask_ycbcr(bgr)
    m2 = _skin_mask_hsv(bgr)
    m3 = _skin_mask_kovac(bgr)
    votes = (m1 > 0).astype(np.uint8) + (m2 > 0).astype(np.uint8) + (m3 > 0).astype(np.uint8)
    mask = (votes >= 2).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def silhouette_fill_ratio(bgr: np.ndarray) -> float:
    """Грубая оценка заполненности силуэта: площадь крупнейшего контура / площадь bbox."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    x, y, w, h = cv2.boundingRect(c)
    bbox = w * h
    if bbox == 0:
        return 0.0
    return float(area) / float(bbox)


def analyze(image_bytes: bytes, max_side: int = 512) -> dict:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Не удалось декодировать изображение")

    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    mask = skin_mask(bgr)
    total = mask.size
    skin_ratio = float((mask > 0).sum()) / float(total)

    # Сетка 3x3
    h, w = mask.shape
    grid = []
    for gy in range(3):
        row = []
        for gx in range(3):
            cell = mask[gy * h // 3:(gy + 1) * h // 3, gx * w // 3:(gx + 1) * w // 3]
            row.append(float((cell > 0).sum()) / float(cell.size))
        grid.append(row)

    center_skin = (grid[0][1] + grid[1][1] + grid[2][1]) / 3.0
    fill = silhouette_fill_ratio(bgr)

    # Эвристический скор 0..100
    score = 100.0 * (
        0.55 * min(skin_ratio * 2.0, 1.0) +
        0.30 * min(center_skin * 1.5, 1.0) +
        0.15 * max(0.0, 1.0 - fill)
    )
    score = max(0.0, min(100.0, score))

    return {
        "skin_ratio": round(skin_ratio, 4),
        "center_skin": round(center_skin, 4),
        "fill_ratio": round(fill, 4),
        "grid": [[round(v, 4) for v in row] for row in grid],
        "score": round(score, 1),
    }


def render_debug(image_bytes: bytes, max_side: int = 512) -> bytes:
    """Возвращает PNG с наложенной маской кожи — для отладки и прозрачности."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    mask = skin_mask(bgr)
    overlay = bgr.copy()
    overlay[mask > 0] = (0, 0, 255)
    vis = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0)

    h, w = vis.shape[:2]
    for i in range(1, 3):
        cv2.line(vis, (w * i // 3, 0), (w * i // 3, h), (0, 255, 0), 1)
        cv2.line(vis, (0, h * i // 3), (w, h * i // 3), (0, 255, 0), 1)

    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        raise ValueError("Не удалось закодировать PNG")
    return buf.tobytes()
