import cv2
import numpy as np
import streamlit as st
from PIL import Image
import io
import os

from scanner import scan_document
from quality import check_quality


def apply_magic_color(img):
    """Enhance color using CLAHE on the L channel of LAB color space."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_black_white(img, block_size, c_offset):
    """Adaptive thresholding with user-controlled block size and C offset."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    block = max(3, block_size // 2 * 2 + 1)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c_offset
    )


def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """Apply brightness (-100..100) and contrast (-100..100) adjustments."""
    if brightness != 0:
        img = cv2.convertScaleAbs(img, beta=brightness)
    if contrast != 0:
        alpha = 1.0 + (contrast / 100.0)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
    return img


def apply_sharpen(img):
    """Simple sharpening kernel."""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)


def rotate_image(img, angle):
    if angle == 0:
        return img
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))


def process_image(img, rotation, flip, brightness, contrast, sharpen, mode, bw_block, bw_c):
    img = rotate_image(img, rotation)
    if flip:
        img = cv2.flip(img, 1)

    img = adjust_brightness_contrast(img, brightness, contrast)
    if sharpen:
        img = apply_sharpen(img)

    if mode == "Magic Color":
        return apply_magic_color(img)
    elif mode == "Black & White":
        return apply_black_white(img, bw_block, bw_c)
    elif mode == "Grayscale":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def main():
    st.set_page_config(page_title="Smart Document Scanner", layout="wide")
    st.title("Smart Document Scanner")

    st.sidebar.header("Controls")
    mode = st.sidebar.selectbox(
        "Enhancement Mode",
        ["Magic Color", "Black & White", "Grayscale", "Original"],
    )
    bw_block = 11
    bw_c = 2
    if mode == "Black & White":
        bw_block = st.sidebar.slider("Block Size", 3, 51, 11, step=2)
        bw_c = st.sidebar.slider("C Offset", -20, 20, 2)

    rotation = st.sidebar.selectbox("Rotation", [0, 90, 180, 270])
    flip = st.sidebar.checkbox("Flip Horizontally")
    brightness = st.sidebar.slider("Brightness", -100, 100, 0)
    contrast = st.sidebar.slider("Contrast", -100, 100, 0)
    sharpen = st.sidebar.checkbox("Sharpen Text")
    show_debug = st.sidebar.checkbox("Show debug_edged.jpg")

    uploaded_file = st.file_uploader("Upload a document image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        orig_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        quality_info = check_quality(orig_img)
        st.subheader("Image Quality")
        st.write(quality_info)

        scanned = scan_document(orig_img)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB), use_container_width=True)

        with col2:
            st.subheader("Scanned Output")
            if scanned is None:
                st.error("No document contour found. Try an image with clearer edges.")
            else:
                result = process_image(
                    scanned, rotation, flip, brightness, contrast, sharpen, mode, bw_block, bw_c
                )
                if len(result.shape) == 3:
                    rgb_result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                else:
                    rgb_result = result
                st.image(rgb_result, use_container_width=True)

                ok, buf = cv2.imencode(".png", result)
                if ok:
                    st.download_button(
                        label="Download PNG",
                        data=buf.tobytes(),
                        file_name="scanned_document.png",
                        mime="image/png",
                    )

                pil_img = Image.fromarray(rgb_result)
                pdf_buf = io.BytesIO()
                pil_img.save(pdf_buf, format="PDF")
                st.download_button(
                    label="Download PDF",
                    data=pdf_buf.getvalue(),
                    file_name="scanned_document.pdf",
                    mime="application/pdf",
                )

        if show_debug and os.path.exists("debug_edged.jpg"):
            st.subheader("Debug Edges")
            st.image("debug_edged.jpg", use_container_width=True)


if __name__ == "__main__":
    main()