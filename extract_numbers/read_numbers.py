import argparse
from glob import glob
import os
import cv2
import numpy as np
from tqdm import tqdm
import camera.util as util


def main(paths, debug):
    for path in tqdm(paths):
        args = {
            "path": path,
            "debug": debug
        }
        img = cv2.imread(path)
        img = util.turn_clockwise(img)
        mask = util.extract_red_regions(img)

        if debug and np.any(mask):
            out_path = path.replace(".png", "_mask.png")
            cv2.imwrite(out_path, mask)
        cropped = util.get_red_display_region(img, mask)
        if cropped is not None:
            if debug and np.any(cropped):
                out_path = path.replace(".png", "_cropped.png")
                cv2.imwrite(out_path, cropped)
                out_path = path.replace(".png", "_preprocessed.png")
                cv2.imwrite(out_path, util.preprocess_for_ocr(cropped))
            digits = util.ocr_read_digits(cropped)
            print(f"{path}: {digits}")
        else:
            print(f"{path}: No red display found.")

        

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", "-p", default="/home/pi/Desktop/timelapse/")
    parser.add_argument("--debug", "-d", action="store_true", default=True)
    args = parser.parse_args()
    paths = glob(os.path.join(args.path, "**", "*.png"), recursive=True)
    paths[:] = [p for p in paths if "cropped" not in p]
    paths[:] = [p for p in paths if "processed" not in p]
    paths[:] = [p for p in paths if "mask" not in p]
    main(paths, args.debug)