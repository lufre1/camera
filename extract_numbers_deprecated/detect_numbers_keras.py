import argparse
import os
import numpy as np
# import pytesseract # No longer needed
# from PIL import Image # No longer needed unless for other image ops
import glob
import cv2
import re
from tqdm import tqdm
import keras_ocr # <<< Added Keras OCR
import camera.util as util

# --- extract_red_display_roi function (Keep as is or use refined version) ---
# Use the version with the refined HSV ranges suggested previously
# def extract_red_display_roi(image):
#     """Laser-focused red LED detection and cropping."""
#     if image is None:
#         print("Error: Input image is None.")
#         return None

#     hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

#     # Wider, more tolerant red color mask
#     lower_red1 = np.array([0, 70, 70])
#     upper_red1 = np.array([10, 255, 255])
#     lower_red2 = np.array([170, 70, 70])
#     upper_red2 = np.array([180, 255, 255])

#     mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
#     mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
#     red_mask = cv2.bitwise_or(mask1, mask2)

#     # Debug mask (optional)
#     # cv2.imwrite("debug_mask.png", red_mask)

#     # Morphological cleaning on the mask
#     kernel_open = np.ones((3, 3), np.uint8)
#     kernel_dilate = np.ones((5, 5), np.uint8) # Slightly larger dilation kernel
#     red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
#     red_mask = cv2.GaussianBlur(red_mask, (5, 5), sigmaX=0)
#     red_mask = cv2.dilate(red_mask, kernel_dilate, iterations=2) # Increased iterations

#     contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     candidate_contours = []
#     min_area = 100 # Adjusted min area
#     min_aspect = 1.0 # Adjusted aspect ratio range
#     max_aspect = 15.0

#     for cnt in contours:
#         x, y, w, h = cv2.boundingRect(cnt)
#         # Calculate aspect ratio relative to the *rotated* frame later if needed
#         # For initial ROI finding, this aspect ratio (h/w of contour box) is okay
#         aspect_ratio_roi = h / float(w) if w > 0 else 0
#         area = cv2.contourArea(cnt)

#         # Filter based on area and aspect ratio - tuning might be needed
#         # We are looking for individual digit segments here primarily
#         if area > 50: # Focus more on area first
#              candidate_contours.append(cv2.boundingRect(cnt)) # Store bounding box directly

#     if not candidate_contours:
#         print("No contours found for ROI")
#         return None

#     # Merge all candidate boxes to form the display ROI
#     x_min = min(x for (x, y, w, h) in candidate_contours)
#     y_min = min(y for (x, y, w, h) in candidate_contours)
#     x_max = max(x + w for (x, y, w, h) in candidate_contours)
#     y_max = max(y + h for (x, y, w, h) in candidate_contours)

#     # Add padding to ensure entire digits are captured
#     padding = 10 # Increased padding slightly
#     x_min = max(x_min - padding, 0)
#     y_min = max(y_min - padding, 0)
#     x_max = min(x_max + padding, image.shape[1])
#     y_max = min(y_max + padding, image.shape[0])

#     cropped = image[y_min:y_max, x_min:x_max]

#     if cropped is None or cropped.size == 0:
#         print(f"Warning: Cropping resulted in an empty image slice ({y_min}:{y_max}, {x_min}:{x_max})")
#         return None

#     return cropped

# --- NEW OCR Function using Keras OCR ---
def ocr_display_keras(image_crop, pipeline, args):
    """Rotate, run Keras OCR, and process results."""
    if image_crop is None or image_crop.size == 0:
        print("Error: Input image_crop is None or empty for Keras OCR.")
        return "Error in cropping"

    # Rotate +90 degrees to correct orientation (assuming vertical display)
    rotated = cv2.rotate(image_crop, cv2.ROTATE_90_CLOCKWISE)
    rotated = np.asarray(rotated, dtype=np.uint8)

    # --- Keras OCR Prediction ---
    # Keras OCR expects a list of images (in BGR format)
    # NO MORE MANUAL PREPROCESSING (grayscale, threshold, etc.) needed here!
    images_to_predict = [rotated]
    prediction_groups = pipeline.recognize(images_to_predict)

    # --- Process Results ---
    recognized_texts = []
    allowed_chars = set('0123456789-.')

    if prediction_groups and prediction_groups[0]: # Check if prediction exists for the first image
        # Sort detections by x-coordinate (left-to-right)
        # Box format: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
        sorted_predictions = sorted(prediction_groups[0], key=lambda x: x[1][0][0])

        current_number = ""
        for text, box in sorted_predictions:
            # Clean the recognized text: remove spaces and filter characters
            cleaned_text = "".join(filter(lambda char: char in allowed_chars, text.replace(" ", "")))
            current_number += cleaned_text
            # Simple concatenation might work if digits are detected separately
            # More sophisticated logic might be needed if numbers are split arbitrarily

        # Basic cleanup (remove potential leading/trailing dots if needed)
        current_number = current_number.strip()
        recognized_texts.append(current_number) # Add the combined number


        # Alternative: If Keras OCR correctly groups '-19.3' and '52.5'
        # You might just iterate and clean
        # for text, box in sorted_predictions:
        #    cleaned_text = "".join(filter(lambda char: char in allowed_chars, text.replace(" ", "")))
        #    if cleaned_text: # Add only if valid chars remain
        #       recognized_texts.append(cleaned_text)


    # --- Debug Output ---
    if args["debug"]:
        try:
            img_drawn = keras_ocr.tools.drawAnnotations(image=rotated, predictions=prediction_groups[0])
            out_path = args["path"].replace(".png", "_keras_ocr_detections.png")
            # Ensure the output path directory exists if saving elsewhere
            # os.makedirs(os.path.dirname(out_path), exist_ok=True)
            cv2.imwrite(out_path, np.asarray(img_drawn))
            print(f"Debug: Keras OCR detection visualization saved to {out_path}")
        except Exception as e:
            print(f"Error saving Keras OCR debug image: {e}")
            print(type(rotated))


    # Join recognized parts if they were processed separately
    final_text = " ".join(recognized_texts) # Join with space if multiple numbers were detected

    return final_text


def preprocess_crop(cropped):
    rotated = cv2.rotate(cropped, cv2.ROTATE_90_CLOCKWISE)
    return rotated

    gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
    thresh = cv2.bitwise_not(thresh)
    thresh = cv2.resize(thresh, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    return thresh


# --- main function (Modified to initialize Keras OCR pipeline) ---
def main(paths, debug):
    # Initialize the Keras OCR pipeline (loads models, might take time on first run)
    # This automatically uses pre-trained detector and recognizer
    print("Initializing Keras OCR pipeline (may download models)...")
    pipeline = keras_ocr.pipeline.Pipeline()
    print("Keras OCR pipeline initialized.")

    results = {}
    for path in tqdm(paths, desc="Processing images"):
        args = {
            "path": path,
            "debug": debug
        }
        try:
            img_orig = cv2.imread(path)
            img = cv2.resize(img_orig, (img_orig.shape[1] // 2, img_orig.shape[0] // 2))
            if img is None:
                print(f"\n{path}: Failed to load image.")
                results[path] = "Error loading image"
                continue

            # 1. Extract the display region
            cropped = util.extract_red_display_roi(img)

            if debug and cropped is not None:
                 try:
                    out_path = path.replace(".png", "_cropped.png")
                    cv2.imwrite(out_path, cropped)
                    print(f"Debug: Cropped image saved to {out_path}") # Less verbose
                 except Exception as e:
                    print(f"\nError saving cropped debug image for {path}: {e}")

            if cropped is None or cropped.size == 0:
                print(f"\n{path}: No red display found or cropping failed.")
                results[path] = "No display found/cropping failed"
                continue

            # 2. preprocess
            print("cropped.shape", cropped.shape)
            preprocessed_img = preprocess_crop(cropped)
            print("preprocessed_img.shape", preprocessed_img.shape)
            if debug and preprocessed_img is not None:
                 try:
                    out_path = path.replace(".png", "_preprocessed.png")
                    cv2.imwrite(out_path, preprocessed_img)
                    print(f"Debug: Cropped image saved to {out_path}") # Less verbose
                 except Exception as e:
                    print(f"\nError saving cropped debug image for {path}: {e}")

            # 3. Perform OCR using Keras OCR
            numbers = ocr_display_keras(preprocessed_img, pipeline, args)
            print(f"\n{path}: {numbers}") # Print with newline to avoid tqdm overlap
            results[path] = numbers

        except Exception as e:
            import traceback
            print(f"\nError processing {path}: {e}")
            traceback.print_exc() # Print full traceback for debugging
            results[path] = f"Error: {e}"
        # After processing each image
        gc.collect()
        tf.keras.backend.clear_session()
    return results


if __name__ == '__main__':
    # Add necessary imports if not already present
    import cv2
    # import pytesseract # No longer needed
    import numpy as np
    import glob
    import os
    import argparse
    from tqdm import tqdm
    import keras_ocr # Ensure import here too
    import gc
    import tensorflow as tf
    # tf.keras.backend.set_floatx('float16') 

    parser = argparse.ArgumentParser(description="Extract numbers from red LED displays using Keras OCR.")
    # Assuming images are PNGs based on previous context, adjust if needed
    parser.add_argument("--path", "-p", default="/home/pi/Desktop/timelapse/", help="Directory containing .png images or single image path.")
    parser.add_argument("--debug", "-d", action="store_true", default=True, help="Enable saving intermediate images (cropped, Keras OCR detections).")
    args = parser.parse_args()

    # Handle both directory and single file input
    img_extension = ".png" # Or .jpg if that's the input
    if os.path.isdir(args.path):
        search_pattern = os.path.join(args.path, "**", f"*{img_extension}")
        paths = glob.glob(search_pattern, recursive=True)
        # Filter out intermediate files more robustly
        paths = [p for p in paths if "_cropped" not in p and "_keras_ocr_detections" not in p]
        paths[:] = [p for p in paths if "processed" not in p]
    elif os.path.isfile(args.path) and args.path.lower().endswith(img_extension):
        paths = [args.path]
    else:
        print(f"Error: Path '{args.path}' is not a valid directory or {img_extension} file.")
        paths = []

    if not paths:
        print(f"No '{img_extension}' files found to process in '{args.path}'.")
    else:
        print(f"Found {len(paths)} images to process.")
        print(main(paths, args.debug))