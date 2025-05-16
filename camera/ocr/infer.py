# infer.py
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import os
import cv2
import numpy as np
from model import OCRRegressionModel, OCRResnetModel # OCRModel
from lcd_dataset import preprocess_image, LCDDigitDataset
import camera.util as util

# dataset mean: 36.253125, std: 13.852727328417458

def infer_from_image(model_path, image_paths, input_shape=(1, 128, 128), args=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # breakpoint()
    if "resnet" in model_path:
        model = OCRResnetModel(input_shape=input_shape, backbone='resnet50', pretrained=False)
    else:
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
        if args.debug:
            os.makedirs("preprocessed_images", exist_ok=True)
            cv2.imwrite(os.path.join("preprocessed_images", f"{os.path.basename(img_path)}_temp.png"), temp)
            cv2.imwrite(os.path.join("preprocessed_images", f"{os.path.basename(img_path)}_humid.png"), humid)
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
            # temp_value = temp_pred.item() * 100 # dataset.labels_std + dataset.labels_mean
            # humid_value = humid_pred.item() * 100 # dataset.labels_std + dataset.labels_mean
            temp_value = temp_pred.item() * dataset.labels_std + dataset.labels_mean
            humid_value = humid_pred.item() * dataset.labels_std + dataset.labels_mean
        filename = os.path.basename(img_path)
        print(f"{filename}: temp={temp_value:.4f}, humid={humid_value:.4f}")

def predict_with_tta(model, img, n=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tta_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            transforms.RandomAffine(
                degrees=3,
                translate=(0.01, 0.01),
                scale=(0.98, 1.02)
            ),
            transforms.RandomPerspective(distortion_scale=0.02, p=0.3),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
        ], p=0.7),
        transforms.ToTensor()
    ])
    model.eval()
    preds = []
    for _ in range(n):
        aug_img = tta_transforms(img)  # apply test-time transform
        tensor_img = aug_img.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(tensor_img)
            preds.append(pred.item())
    return np.mean(preds)


def infer(model_path, image_paths, input_shape=(1, 128, 128), args=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "resnet" in model_path:
        model = OCRResnetModel(input_shape=input_shape, backbone='resnet50')
    else:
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
    all_preds = []
    all_labels = []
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
            raw_pred = predict_with_tta(model, tensor_img.squeeze(0))  # model(tensor_img)
            value = raw_pred.item() * dataset.labels_std + dataset.labels_mean
        filename = os.path.basename(img_path)
        label = label_map.get(filename, None)
        if label is not None:
            # Store for metrics
            all_preds.append(value)
            all_labels.append(label)
            # Compute metrics
            mse = (value - label) ** 2
            mae = abs(value - label)

            print(f"{filename}: \tpred={value:.2f}, label={label:.2f}, MSE={mse:.2f}, MAE={mae:.2f}")
        else:
            print(f"{filename}: \tpred={value:.2f}, label=UNKNOWN")
        #print(f"{os.path.basename(img_path)}: {value:.4f}")
        # --- Overall Metrics ---
    if all_preds:
        all_preds_np = np.array(all_preds)
        all_labels_np = np.array(all_labels)

        overall_mse = np.mean((all_preds_np - all_labels_np) ** 2)
        overall_mae = np.mean(np.abs(all_preds_np - all_labels_np))
        r2 = 1 - (np.sum((all_preds_np - all_labels_np) ** 2) / np.sum((all_labels_np - np.mean(all_labels_np)) ** 2))

        print("\n=== Overall Metrics ===")
        print(f"MSE: {overall_mse:.4f}")
        print(f"MAE: {overall_mae:.4f}")
        print(f"R²:  {r2:.4f}")

# === Overall Metrics ===
# MSE: 1.7043
# MAE: 1.0853
# R²:  0.9889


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
    parser.add_argument("--all", "-a", action="store_true", default=False)
    args = parser.parse_args()

    input_shape = args.shape #tuple(map(int, args.shape.split(",")))

    # Support both single image and folder
    if os.path.isdir(args.img_path):
        images = sorted(glob(os.path.join(args.img_path, "*.png")), reverse=True)
        if not args.all:
            images[:] = [p for p in images if "cropped" not in p]
            images[:] = [p for p in images if "processed" not in p]
            images[:] = [p for p in images if "mask" not in p]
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