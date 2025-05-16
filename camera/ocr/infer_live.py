# infer_live.py
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import os
import cv2
import numpy as np
from model import OCRRegressionModel # OCRModel
from lcd_dataset import preprocess_image, LCDDigitDataset
import camera.util as util

def infer_from_image(model_path, image_paths, input_shape=(1, 128, 128), args=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OCRRegressionModel(input_shape=input_shape)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    dataset = LCDDigitDataset(csv_path=args.csv_path, image_dir=args.img_path, shape=input_shape)

    if isinstance(image_paths, str):
        image_paths = [image_paths]

    i = 0

    for img_path in image_paths:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        
        # preprocess from rgb image to gray and crop LCD display
        temp_img, humid_img = util.preprocess_image(img)
        
        # preprocesses for models requirements
        temp = preprocess_image(temp_img, shape=input_shape[1:])  # shape: (H, W)
        humid = preprocess_image(humid_img, shape=input_shape[1:])  # shape: (H, W)
        if i < 5 and args.debug:
            cv2.imwrite(f"test_image_temp_{i}.png", temp)
            cv2.imwrite(f"test_image_humid{i}.png", humid)
            i += 1
        #normalize to [0, 1]
        temp = (temp / 255.0)
        humid = (humid / 255.0)

        # print("range of img values", np.min(preprocessed), np.max(preprocessed))
        temp_tensor = torch.tensor(temp).unsqueeze(0).unsqueeze(0).float().to(device)  # (1, 1, H, W)
        humid_tensor = torch.tensor(humid).unsqueeze(0).unsqueeze(0).float().to(device)  # (1, 1, H, W)

        with torch.no_grad():
            temp_pred = model(temp_tensor)
            humid_pred = model(humid_tensor)
            temp_value = temp_pred.item() * dataset.labels_std + dataset.labels_mean
            humid_value = humid_pred.item() * dataset.labels_std + dataset.labels_mean
        filename = os.path.basename(img_path)
        print(f"{filename}: temp={temp_value:.4f}, humid={humid_value:.4f}")

if __name__ == "__main__":
    import argparse
    from glob import glob

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", default="/home/pi/Desktop/camera/models/ocr_model_best.pth")
    parser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
    parser.add_argument("--csv_path", "-c", default="/home/pi/Desktop/lcd_dataset/labels.csv")
    parser.add_argument("--shape", "-s", default=(1, 256, 256), type=eval)
    parser.add_argument("--preprocess", "-p", action="store_true", default=True)
    parser.add_argument("--debug", "-d", action="store_true", default=False)
    args = parser.parse_args()

    input_shape = args.shape #tuple(map(int, args.shape.split(",")))

    # Support both single image and folder
    if os.path.isdir(args.img_path):
        images = sorted(glob(os.path.join(args.img_path, "*.png")))
    else:
        images = [args.img_path]
    if args.preprocess:
        infer_from_image(model_path=args.model, image_paths=images, input_shape=input_shape, args=args)
    else:
        print("not implemented: reading digits from image in infer.py script")
