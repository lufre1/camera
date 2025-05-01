import argparse
import os
import numpy as np
import pytesseract
from PIL import Image
import glob
import cv2
import re
from tqdm import tqdm
import camera.util as util


def extract_red_display_roi(image):
    """Laser-focused red LED detection and cropping."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Red color mask
    # lower_red1 = np.array([0, 70, 50])
    # upper_red1 = np.array([10, 255, 255])
    # lower_red2 = np.array([170, 70, 50])
    # upper_red2 = np.array([180, 255, 255])
    lower_red1 = np.array([0, 70, 50])   # Lowered Saturation and Value threshold
    upper_red1 = np.array([10, 255, 255])
    # Range 2 (covers hues close to 180)
    lower_red2 = np.array([170, 70, 70]) # Lowered Saturation and Value threshold
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    # Morphological cleaning
    kernel = np.ones((3, 3), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Additional noise removal
    # red_mask = cv2.GaussianBlur(red_mask, (5, 5), sigmaX=0.01, sigmaY=0.01)

    red_mask = cv2.dilate(red_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Only consider large contours
    candidate_contours = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = h / float(w) if w > 0 else 0
        area = cv2.contourArea(cnt)

        if area > 50 and 1.5 < aspect_ratio < 10:  # Tall enough
            candidate_contours.append((x, y, w, h))

    if not candidate_contours:
        return None

    # Merge all candidate boxes
    x_min = min(x for (x, y, w, h) in candidate_contours)
    y_min = min(y for (x, y, w, h) in candidate_contours)
    x_max = max(x + w for (x, y, w, h) in candidate_contours)
    y_max = max(y + h for (x, y, w, h) in candidate_contours)

    # Optional: small padding
    padding = 5
    x_min = max(x_min - padding, 0)
    y_min = max(y_min - padding, 0)
    x_max = min(x_max + padding, image.shape[1])
    y_max = min(y_max + padding, image.shape[0])

    cropped = image[y_min:y_max, x_min:x_max]

    return cropped

def ocr_red_display(image_crop, args):
    """Rotate + OCR."""
    # Rotate +90 degrees to correct orientation
    rotated = cv2.rotate(image_crop, cv2.ROTATE_90_CLOCKWISE)

    gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
    # thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                            cv2.THRESH_BINARY, 11, 2)
    thresh = cv2.bitwise_not(thresh)
    thresh = cv2.resize(thresh, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    if args["debug"] and np.any(thresh):
        out_path = args["path"].replace(".png", "_preprocessed.png")
        cv2.imwrite(out_path, thresh)

    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.-'
    text = pytesseract.image_to_string(thresh, config=custom_config)
    text = text.replace('\n', ' ').strip()
    return text

def main(paths, debug):
    for path in tqdm(paths):
        args = {
            "path": path,
            "debug": debug
        }
        img = cv2.imread(path)

        cropped = util.extract_red_display_roi(img)
        if debug and np.any(cropped):
            out_path = path.replace(".png", "_cropped.png")
            cv2.imwrite(out_path, cropped)
        if cropped is None:
            print(f"{path}: No red display found.")
            continue

        numbers = ocr_red_display(cropped, args)
        print(f"{path}: {numbers}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", "-p", default="/home/pi/Desktop/timelapse/")
    parser.add_argument("--debug", "-d", action="store_true", default=True)
    args = parser.parse_args()
    paths = glob.glob(os.path.join(args.path, "**", "*.png"), recursive=True)
    paths[:] = [p for p in paths if "cropped" not in p]
    paths[:] = [p for p in paths if "processed" not in p]
    main(paths, args.debug)


# Optional: explicitly set path to tesseract binary
# pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'

# def main():
#     # Only process PNG files from your timelapse folder
#     image_paths = glob.glob('/home/pi/Desktop/timelapse/*.png')

#     for img_path in image_paths:
#         print(f"Processing {img_path}...")
        
#         # Open the image
#         img = Image.open(img_path)

#         # Run OCR to extract only digits
#         custom_config = r'--oem 3 --psm 6 outputbase digits'
#         extracted_text = pytesseract.image_to_string(img, config=custom_config)

#         print(f"Extracted numbers: {extracted_text.strip()}\n")


# Optional: set path to tesseract
# pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'

# def main():
#     image_paths = glob.glob('/home/pi/Desktop/timelapse/*.png')

#     for img_path in image_paths:
#         print(f"Processing {img_path}...")
        
#         # Load the image using OpenCV
#         img = cv2.imread(img_path)

#         # Convert to grayscale
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#         # Apply a strong threshold to get black/white image
#         _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

#         # Optional: resize (bigger images help OCR sometimes)
#         thresh = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

#         # OCR config
#         custom_config = r'--oem 3 --psm 6 outputbase digits'

#         # Extract text
#         extracted_text = pytesseract.image_to_string(thresh, config=custom_config)

#         # Clean up the result: remove anything that's not a number
#         numbers_only = re.sub(r'\D', '', extracted_text)

#         print(f"Extracted numbers: {numbers_only}\n")


# def main(paths):
#     for path in tqdm(paths):

        # # Load your focused image
        # img = cv2.imread(path)

        # # Convert to grayscale
        # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # # Threshold (invert colors, because LEDs are bright on dark)
        # _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)

        # # Resize bigger (helps Tesseract see better)
        # thresh = cv2.resize(thresh, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        # # Optional: apply slight blur to smooth
        # thresh = cv2.medianBlur(thresh, 3)

        # # OCR config: numbers and dots only
        # custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.'

        # # Run OCR
        # extracted_text = pytesseract.image_to_string(thresh, config=custom_config)

        # # Cleanup: Remove any weird linebreaks
        # extracted_text = extracted_text.replace('\n', ' ').strip()

        # print(f"Detected numbers: {extracted_text}")