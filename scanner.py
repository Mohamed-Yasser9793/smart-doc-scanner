import cv2
import numpy as np


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_document(img, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array(
        [
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1],
        ],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (maxWidth, maxHeight))


def scan_document(img):
    orig = img.copy()
    h, w = img.shape[:2]
    target_h = 500.0
    ratio = h / target_h
    resized = cv2.resize(img, (int(w / ratio), int(target_h)))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 120)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edged, kernel, iterations=1)

    border = 10
    bordered = cv2.copyMakeBorder(
        dilated,
        border,
        border,
        border,
        border,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    cv2.imwrite("debug_edged.jpg", bordered)

    contours, _ = cv2.findContours(
        bordered.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    min_area = 0.10 * (resized.shape[0] * resized.shape[1])
    doc_pts = None

    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            doc_pts = approx.reshape(4, 2).astype("float32")
            break

    if doc_pts is None and contours:
        largest = contours[0]
        if cv2.contourArea(largest) >= min_area:
            rect = cv2.minAreaRect(largest)
            doc_pts = cv2.boxPoints(rect).astype("float32")

    if doc_pts is None:
        return None

    doc_pts = (doc_pts - border) * ratio
    return warp_document(orig, doc_pts)


if __name__ == "__main__":
    image = cv2.imread("photo.jpg")
    if image is None:
        print("Could not read photo.jpg")
    else:
        scanned = scan_document(image)
        if scanned is not None:
            cv2.imwrite("scanned_output.jpg", scanned)
            print("Saved scanned_output.jpg")
        else:
            print("No document contour found.")