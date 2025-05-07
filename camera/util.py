
import cv2
import numpy as np


def preprocess_image(img):
    img = turn_clockwise(img)
    # print("iamge shape", img.shape)
    mask = extract_red_regions(img)

    cropped = get_high_density_crop_sliding_window(img, mask)
    if cropped is not None:
        preprocessed = preprocess_for_ocr(cropped, descew=-3)
        # split into left and right halves
        h, w = preprocessed.shape
        mid = w // 2
        left_half = preprocessed[:, :mid]
        right_half = preprocessed[:, mid:]
        return left_half, right_half
    else:
        return None, None

def turn_clockwise(image):
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return rotated

def rotate_image(image, angle):
    """
    Rotate an image by a given angle (in degrees) without cropping content.
    """
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)

    # Rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Compute new bounding dimensions
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    # Adjust rotation matrix to account for translation
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=255)
    return rotated

def get_high_density_crop_sliding_window(image, mask):
    h_img, w_img = image.shape[:2]
    
    # Define relative window sizes
    # 2k image turned 90degree clockwise
    # then bring windows to 16:9 ratio
    # then compensate for turning by doing: x/2
    window_scales = [(0.16, 0.05), (0.24, 0.075), (0.32, 0.1)]
    best_score = -1
    best_window = None

    for scale_w, scale_h in window_scales:
        win_w, win_h = int(w_img * scale_w), int(h_img * scale_h)

        # Step size for sliding (to cover area quickly but not too slowly)
        step_x = max(win_w // 5, 1)
        step_y = max(win_h // 5, 1)

        for y in range(0, h_img - win_h + 1, step_y):
            for x in range(0, w_img - win_w + 1, step_x):
                window = mask[y:y+win_h, x:x+win_w]
                density = np.mean(window)  # Mean pixel value = red pixel density

                if density > best_score:
                    best_score = density
                    best_window = (x, y, win_w, win_h)

    if best_window is None:
        return None

    # Unpack best window and apply padding
    x, y, w, h = best_window
    pad_x = int(w * 0.3)
    pad_y = int(h * 0.1)

    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, w_img)
    y2 = min(y + h + pad_y, h_img)

    cropped = image[y1:y2, x1:x2]
    return cropped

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

def preprocess_for_ocr(cropped, descew=0, scale=2, dilate=False, erode=False, return_rgb=False):
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

    # _, thresh = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)
    # Better thresholding: adaptive to contrast
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = binary

    if descew:
        thresh = rotate_image(thresh, -descew)
    if dilate:
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=1)
    if erode:
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.erode(thresh, kernel, iterations=1)

    # Resize: upscale 2x or 3x
    resized = cv2.resize(thresh, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    return resized


def ocr_read_digits(preprocessed):
    # Config for Tesseract: digits only
    config = '--psm 11 -c tessedit_char_whitelist=0123456789'
    text = pytesseract.image_to_string(preprocessed, config=config)

    return text.strip()

def ocr_read_digits_split(preprocessed):
    import pytesseract
    # Split the image vertically into left and right halves
    h, w = preprocessed.shape
    mid = w // 2

    left_half = preprocessed[:, :mid]
    right_half = preprocessed[:, mid:]

    config = '--psm 7 -c tessedit_char_whitelist=0123456789.'

    left_text = pytesseract.image_to_string(left_half, config=config).strip()
    right_text = pytesseract.image_to_string(right_half, config=config).strip()

    return left_text.strip(), right_text.strip()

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

# ----------------------------- #
#       DEPRECATED              #
# ----------------------------- #

def preprocess_for_ocr_nn(cropped, descew=0, scale=2, dilate=False, erode=False):
    if descew:
        cropped = rotate_image(cropped, -descew)
    resized = cv2.resize(cropped, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return resized

def ocr_read_digits_split_nn(preprocessed):
    import easyocr

    reader = easyocr.Reader(['en'], gpu=False)
    h, w, _ = preprocessed.shape
    mid = w // 2

    left_half = preprocessed[:, :mid]
    right_half = preprocessed[:, mid:]

    # EasyOCR works with RGB images
    left_rgb = left_half #cv2.cvtColor(left_half, cv2.COLOR_GRAY2RGB)
    right_rgb = right_half #cv2.cvtColor(right_half, cv2.COLOR_GRAY2RGB)

    left_result = reader.readtext(left_rgb, detail=0, paragraph=False)
    right_result = reader.readtext(right_rgb, detail=0, paragraph=False)

    left_text = left_result[0] if left_result else ""
    right_text = right_result[0] if right_result else ""

    return left_text.strip(), right_text.strip()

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