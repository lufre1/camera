
import cv2
import numpy as np
import pytesseract


def turn_clockwise(image):
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return rotated

def extract_red_regions(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Red color range in HSV (covering two ranges for red)
    # lower_red1 = np.array([0, 100, 100])
    # upper_red1 = np.array([10, 255, 255])
    # lower_red2 = np.array([160, 100, 100])
    # upper_red2 = np.array([180, 255, 255])
    lower_red1 = np.array([0, 70, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    return mask

def preprocess_for_ocr(cropped, scale=3, dilate=False):
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)

    if dilate:
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=1)

    # Resize: upscale 2x or 3x
    resized = cv2.resize(thresh, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    return resized

def ocr_read_digits(cropped):
    prepocessed = preprocess_for_ocr(cropped)

    # Config for Tesseract: digits only
    config = '--psm 7 -c tessedit_char_whitelist=0123456789.-'
    text = pytesseract.image_to_string(prepocessed, config=config)

    return text.strip()

def get_red_display_region(image, mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Get bounding boxes for all valid contours
    bounding_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 5 and h > 10:  # filter noise
            bounding_boxes.append((x, y, w, h))

    if not bounding_boxes:
        return None

    # Combine all boxes into one encompassing box
    x_coords = [x for x, _, w, _ in bounding_boxes] + [x + w for x, _, w, _ in bounding_boxes]
    y_coords = [y for _, y, _, h in bounding_boxes] + [y + h for _, y, _, h in bounding_boxes]

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    # Add generous padding
    pad_x = int((x_max - x_min) * 0.2)
    pad_y = int((y_max - y_min) * 0.3)

    x_min = max(x_min - pad_x, 0)
    y_min = max(y_min - pad_y, 0)
    x_max = min(x_max + pad_x, image.shape[1])
    y_max = min(y_max + pad_y, image.shape[0])

    cropped = image[y_min:y_max, x_min:x_max]
    return cropped

def get_red_display_region(image, mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Larger padding to avoid cutting off digits
    pad_w, pad_h = int(w * 0.3), int(h * 0.4)
    x = max(x - pad_w, 0)
    y = max(y - pad_h, 0)
    w = min(w + 2 * pad_w, image.shape[1] - x)
    h = min(h + 2 * pad_h, image.shape[0] - y)

    cropped = image[y:y+h, x:x+w]
    return cropped

def extract_red_display_roi(image):
    """Laser-focused red LED detection and cropping."""
    # --- extract_red_display_roi function (Keep as is or use refined version) ---
    # Use the version with the refined HSV ranges suggested previously
    if image is None:
        print("Error: Input image is None.")
        return None

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Wider, more tolerant red color mask
    lower_red1 = np.array([0, 70, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    # Debug mask (optional)
    # cv2.imwrite("debug_mask.png", red_mask)

    # Morphological cleaning on the mask
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_dilate = np.ones((5, 5), np.uint8) # Slightly larger dilation kernel
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
    red_mask = cv2.GaussianBlur(red_mask, (5, 5), sigmaX=0)
    red_mask = cv2.dilate(red_mask, kernel_dilate, iterations=2) # Increased iterations

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidate_contours = []
    min_area = 100 # Adjusted min area
    min_aspect = 1.0 # Adjusted aspect ratio range
    max_aspect = 15.0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Calculate aspect ratio relative to the *rotated* frame later if needed
        # For initial ROI finding, this aspect ratio (h/w of contour box) is okay
        aspect_ratio_roi = h / float(w) if w > 0 else 0
        area = cv2.contourArea(cnt)

        # Filter based on area and aspect ratio - tuning might be needed
        # We are looking for individual digit segments here primarily
        if area > 50: # Focus more on area first
             candidate_contours.append(cv2.boundingRect(cnt)) # Store bounding box directly

    if not candidate_contours:
        print("No contours found for ROI")
        return None

    # Merge all candidate boxes to form the display ROI
    x_min = min(x for (x, y, w, h) in candidate_contours)
    y_min = min(y for (x, y, w, h) in candidate_contours)
    x_max = max(x + w for (x, y, w, h) in candidate_contours)
    y_max = max(y + h for (x, y, w, h) in candidate_contours)

    # Add padding to ensure entire digits are captured
    padding = 10 # Increased padding slightly
    x_min = max(x_min - padding, 0)
    y_min = max(y_min - padding, 0)
    x_max = min(x_max + padding, image.shape[1])
    y_max = min(y_max + padding, image.shape[0])

    cropped = image[y_min:y_max, x_min:x_max]

    if cropped is None or cropped.size == 0:
        print(f"Warning: Cropping resulted in an empty image slice ({y_min}:{y_max}, {x_min}:{x_max})")
        return None

    return cropped