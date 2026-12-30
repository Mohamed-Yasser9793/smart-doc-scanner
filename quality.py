import cv2
import numpy as np

def check_quality(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = np.mean(gray)
    contrast = np.std(gray)

    issues = []
    if blur < 100:
        issues.append("blurry")

    if brightness < 80:
        issues.append("too dark")
    elif brightness > 200:
        issues.append("too bright")

    if contrast < 40:
        issues.append("low contrast")

    return {
        "blur": round(float(blur), 2),
        "brightness": round(float(brightness), 2),
        "contrast": round(float(contrast), 2),
        "ok": len(issues) == 0,
        "issues": issues,
    }


if __name__ == "__main__":
    img = cv2.imread("photo.jpg")
    if img is None:
        print("couldn't load the sample.jpg")
    else:
        print(check_quality(img))