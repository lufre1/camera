# # train.py
# import argparse
# import os
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from torch.nn.utils.rnn import pad_sequence
# from lcd_dataset import LCDDigitDataset
# from model import OCRModel

# from tqdm import tqdm

# CHARS = "0123456789."
# BLANK_IDX = len(CHARS)
# NUM_CLASSES = len(CHARS)

# def collate_fn(batch):
#     images, labels, lengths = zip(*batch)
#     images = torch.stack(images)
#     label_flattened = torch.cat(labels)
#     label_lengths = torch.tensor(lengths, dtype=torch.long)
#     return images, label_flattened, label_lengths

# def train(img_path, csv_path):
#     dataset = LCDDigitDataset(csv_path, img_path)
#     loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

#     model = OCRModel(num_classes=NUM_CLASSES)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)

#     criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

#     for epoch in range(20):
#         model.train()
#         epoch_loss = 0

#         for images, labels, label_lengths in tqdm(loader):
#             images = images.to(device)
#             labels = labels.to(device)

#             preds = model(images)  # B x W x C
#             preds = preds.log_softmax(2)
#             preds = preds.permute(1, 0, 2)  # for CTCLoss: T x B x C

#             input_lengths = torch.full(size=(images.size(0),), fill_value=preds.size(0), dtype=torch.long)

#             loss = criterion(preds, labels, input_lengths, label_lengths)
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()

#             epoch_loss += loss.item()

#         print(f"Epoch {epoch + 1} - Loss: {epoch_loss:.4f}")

#         # Save model
#         os.makedirs("models", exist_ok=True)
#         torch.save(model.state_dict(), os.path.join("models", f"ocr_model_epoch_{epoch+1}.pth"))

# if __name__ == "__main__":
#     argsparser = argparse.ArgumentParser()
#     argsparser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
#     argsparser.add_argument("--csv_path", "-c", default="/home/pi/Desktop/lcd_dataset/labels.csv")
#     args = argsparser.parse_args()
#     train(img_path=args.img_path, csv_path=args.csv_path)

import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lcd_dataset import LCDDigitDataset
from model import OCRRegressionModel #OCRModel
from tqdm import tqdm

CHARS = "0123456789."
BLANK_IDX = len(CHARS)
NUM_CLASSES = len(CHARS)

# def collate_fn(batch):
#     images, labels, lengths = zip(*batch)
#     images = torch.stack(images)
#     label_flattened = torch.cat(labels)
#     label_lengths = torch.tensor(lengths, dtype=torch.long)
#     return images, label_flattened, label_lengths
def collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.float32)
    return images, labels

def train(img_path, csv_path, shape):
    dataset = LCDDigitDataset(csv_path, img_path, shape=shape)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    model = OCRRegressionModel(input_shape=shape)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    os.makedirs("models", exist_ok=True)
    best_loss = float("inf")

    for epoch in range(20):
        model.train()
        epoch_loss = 0

        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.to(device)

            preds = model(images)  # B x W x C
            # preds = preds.log_softmax(2)
            # preds = preds.permute(1, 0, 2)  # T x B x C

            # input_lengths = torch.full(size=(images.size(0),), fill_value=preds.size(0), dtype=torch.long)

            loss = criterion(preds, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        print(f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.4f}")

        # Save latest model
        torch.save(model.state_dict(), os.path.join("models", "ocr_model_latest.pth"))

        # Save best model if loss improved
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join("models", "ocr_model_best.pth"))
            print(f"Best model saved at epoch {epoch + 1} with loss {best_loss:.4f}")

if __name__ == "__main__":
    argsparser = argparse.ArgumentParser()
    argsparser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
    argsparser.add_argument("--csv_path", "-c", default="/home/pi/Desktop/lcd_dataset/labels.csv")
    argsparser.add_argument("--shape", "-s", default=(1, 128, 128))
    args = argsparser.parse_args()
    train(img_path=args.img_path, csv_path=args.csv_path, shape=args.shape)