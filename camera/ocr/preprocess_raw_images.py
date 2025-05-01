import argparse
from glob import glob
import os
import cv2
import numpy as np
from tqdm import tqdm
import camera.util as util


def main(paths, out_path, force_override=False):
    for path in tqdm(paths):
        img = cv2.imread(path)
        img = util.turn_clockwise(img)
        # print("iamge shape", img.shape)
        mask = util.extract_red_regions(img)

        cropped = util.get_high_density_crop_sliding_window(img, mask)
        if cropped is not None:
            preprocessed = util.preprocess_for_ocr(cropped, descew=-3)
            # split into left and right halves
            h, w = preprocessed.shape
            mid = w // 2
            left_half = preprocessed[:, :mid]
            right_half = preprocessed[:, mid:]

            left_out_name = os.path.basename(path).replace(".png", "_preprocessed_temp.png")
            right_out_name = os.path.basename(path).replace(".png", "_preprocessed_humid.png")
            left_out_path = os.path.join(out_path, left_out_name)
            right_out_path = os.path.join(out_path, right_out_name)
            if not os.path.exists(left_out_path) or force_override: 
                cv2.imwrite(left_out_path, left_half)
                print(f"Image saved to {left_out_path}")
            else:
                print(f"File already exists at {os.path.join(out_path, left_out_name)}")
            if not os.path.exists(right_out_path) or force_override:
                cv2.imwrite(right_out_path, right_half)
                print(f"Image saved to {right_out_path}")
            else:
                print(f"File already exists at {os.path.join(out_path, right_out_name)}")
        else:
            print(f"{path}: No red display found.")

        

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", "-p", default="/home/pi/Desktop/timelapse/")
    parser.add_argument("--output_path", "-o", default="/home/pi/Desktop/lcd_dataset/images/")
    parser.add_argument("--force_override", "-f", action="store_true", default=False)
    args = parser.parse_args()
    paths = glob(os.path.join(args.path, "**", "*.png"), recursive=True)
    os.makedirs(args.output_path, exist_ok=True)
    paths[:] = [p for p in paths if "cropped" not in p]
    paths[:] = [p for p in paths if "processed" not in p]
    paths[:] = [p for p in paths if "mask" not in p]
    main(paths, args.output_path, args.force_override)