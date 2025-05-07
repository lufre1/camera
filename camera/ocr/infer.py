# infer.py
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

# dataset mean: 36.253125, std: 13.852727328417458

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
            cv2.imwrite(f"test_image_{i}.png", temp)
            cv2.imwrite(f"test_image_{i}.png", temp)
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

def infer(model_path, image_paths, input_shape=(1, 128, 128), args=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OCRRegressionModel(input_shape=input_shape)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    #model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    dataset = LCDDigitDataset(csv_path=args.csv_path, image_dir=args.img_path, shape=input_shape)
    label_df = pd.read_csv(args.csv_path)
    label_map = {row['filename']: row['label'] for _, row in label_df.iterrows()}

    if isinstance(image_paths, str):
        image_paths = [image_paths]

    i = 0

    for img_path in image_paths:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        preprocessed = preprocess_image(img, shape=input_shape[1:])  # shape: (H, W)
        #normalize to [0, 1]
        preprocessed = (preprocessed / 255.0)
        if i < 5 and args.debug:
            cv2.imwrite(f"test_image_{i}.png", preprocessed * 255)
            i += 1
        # print("range of img values", np.min(preprocessed), np.max(preprocessed))
        tensor_img = torch.tensor(preprocessed).unsqueeze(0).unsqueeze(0).float().to(device)  # (1, 1, H, W)

        with torch.no_grad():
            # pred = model(tensor_img)  # (1,)
            # value = pred.item()
            raw_pred = model(tensor_img)
            value = raw_pred.item() * dataset.labels_std + dataset.labels_mean
        filename = os.path.basename(img_path)
        label = label_map.get(filename, None)
        if label is not None:
            print(f"{filename}: pred={value:.4f}, label={label:.4f}")
        else:
            print(f"{filename}: pred={value:.4f}, label=UNKNOWN")
        #print(f"{os.path.basename(img_path)}: {value:.4f}")

if __name__ == "__main__":
    import argparse
    from glob import glob

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", default="/home/pi/Desktop/camera/models/ocr_model_best.pth")
    parser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
    parser.add_argument("--csv_path", "-c", default="/home/pi/Desktop/lcd_dataset/labels.csv")
    parser.add_argument("--shape", "-s", default=(1, 256, 256), type=eval)
    parser.add_argument("--preprocess", "-p", action="store_true", default=False)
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
        infer(model_path=args.model, image_paths=images, input_shape=input_shape, args=args)

# ----------------------------------------------
#           classifcation model
# ----------------------------------------------

# CHARS = "0123456789."
# BLANK_IDX = len(CHARS)
# NUM_CLASSES = len(CHARS)

# # Map label indices back to characters
# def decode_prediction(preds):
#     pred_labels = torch.argmax(preds, dim=2)  # T x B
#     pred_labels = pred_labels.permute(1, 0)   # B x T

#     decoded = []
#     for label_seq in pred_labels:
#         text = ""
#         prev = -1
#         for l in label_seq:
#             l = l.item()
#             if l != prev and l != BLANK_IDX:
#                 text += CHARS[l]
#             prev = l
#         decoded.append(text)
#     return decoded

# # Inference function for a folder or single image
# def infer(model_path, image_paths):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = OCRModel(num_classes=NUM_CLASSES)
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.to(device)
#     model.eval()

#     transform = transforms.Compose([
#         transforms.ToTensor(),
#         transforms.Normalize((0.5,), (0.5,))
#     ])

#     if isinstance(image_paths, str):
#         image_paths = [image_paths]

#     for img_path in image_paths:
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         preprocessed = preprocess_image(img)  # custom resizing/prep for inference
#         cv2.imwrite(os.path.basename(img_path).replace(".png", "inf_preproc.png"), (preprocessed * 255.0).astype(np.uint8))
#         tensor_img = transform(preprocessed).unsqueeze(0).to(device)

#         with torch.no_grad():
#             preds = model(tensor_img)
#             preds = preds.log_softmax(2).permute(1, 0, 2)  # T x B x C
#             texts = decode_prediction(preds)

#         print(f"{os.path.basename(img_path)}: {texts[0]}")

# if __name__ == "__main__":
#     import argparse
#     from glob import glob

#     parser = argparse.ArgumentParser()
#     parser.add_argument("--model", "-m", default="/home/pi/Desktop/camera/models/ocr_model_best.pth")
#     parser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
#     args = parser.parse_args()

#     # Support both single image and folder
#     if os.path.isdir(args.img_path):
#         images = sorted(glob(os.path.join(args.img_path, "*.png")))
#     else:
#         images = [args.img_path]

#     infer(model_path=args.model, image_paths=images)