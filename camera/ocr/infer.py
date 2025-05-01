# infer.py
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import os
import cv2
import numpy as np
from model import OCRRegressionModel # OCRModel
from lcd_dataset import preprocess_image


def infer(model_path, image_paths, input_shape=(1, 128, 128)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OCRRegressionModel(input_shape=input_shape)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    if isinstance(image_paths, str):
        image_paths = [image_paths]

    for img_path in image_paths:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        preprocessed = preprocess_image(img, shape=input_shape[1:])  # shape: (H, W)
        tensor_img = torch.tensor(preprocessed).unsqueeze(0).unsqueeze(0).float().to(device)  # (1, 1, H, W)

        with torch.no_grad():
            pred = model(tensor_img)  # (1,)
            value = pred.item()

        print(f"{os.path.basename(img_path)}: {value:.4f}")

if __name__ == "__main__":
    import argparse
    from glob import glob

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", default="/home/pi/Desktop/camera/models/ocr_model_best.pth")
    parser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
    parser.add_argument("--shape", "-s", default="1,128,128", help="Input shape as comma-separated values, e.g. 1,128,128")
    args = parser.parse_args()

    input_shape = tuple(map(int, args.shape.split(",")))

    # Support both single image and folder
    if os.path.isdir(args.img_path):
        images = sorted(glob(os.path.join(args.img_path, "*.png")))
    else:
        images = [args.img_path]

    infer(model_path=args.model, image_paths=images, input_shape=input_shape)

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