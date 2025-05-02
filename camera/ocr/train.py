import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lcd_dataset import LCDDigitDataset
from model import OCRRegressionModel #OCRModel
from tqdm import tqdm


def collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.float32)
    return images, labels

class EarlyStopper:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def check(self, loss):
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
            return False  # don't stop
        else:
            self.counter += 1
            return self.counter >= self.patience

def train(img_path, csv_path, shape, args):
    dataset = LCDDigitDataset(csv_path, img_path, shape=shape)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    model = OCRRegressionModel(input_shape=shape)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.MSELoss()

    # Optimizer selection
    optimizer = {
        "adam": torch.optim.Adam(model.parameters(), lr=args.lr),
        "sgd": torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9),
    }[args.optimizer.lower()]

    # Scheduler (optional)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    os.makedirs("models", exist_ok=True)
    early_stopper = EarlyStopper(patience=args.patience)
    best_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0

        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.to(device)

            preds = model(images)
            # debug
            # print("pred", preds[:5])
            # print("label", labels[:5])

            loss = criterion(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        print(f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.4f}")

        scheduler.step(avg_loss)  # Step the scheduler

        # Save latest model
        torch.save(model.state_dict(), os.path.join("models", "ocr_model_latest.pth"))

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join("models", "ocr_model_best.pth"))
            print(f"Best model saved at epoch {epoch + 1} with loss {best_loss:.4f}")

        # Check early stopping
        if early_stopper.check(avg_loss):
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

if __name__ == "__main__":
    argsparser = argparse.ArgumentParser()
    argsparser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
    argsparser.add_argument("--csv_path", "-c", default="/home/pi/Desktop/lcd_dataset/labels.csv")
    argsparser.add_argument("--shape", "-s", default=(1, 128, 128), type=eval)
    argsparser.add_argument("--epochs", "-e", default=100, type=int)
    argsparser.add_argument("--optimizer", "-o", default="adam", choices=["adam", "sgd"])
    argsparser.add_argument("--lr", type=float, default=0.005)
    argsparser.add_argument("--patience", type=int, default=10)
    args = argsparser.parse_args()

    train(img_path=args.img_path, csv_path=args.csv_path, shape=args.shape, args=args)

# def collate_fn(batch):
#     images, labels = zip(*batch)
#     images = torch.stack(images)
#     labels = torch.tensor(labels, dtype=torch.float32)
#     return images, labels

# def train(img_path, csv_path, shape, args):
#     dataset = LCDDigitDataset(csv_path, img_path, shape=shape)
#     loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

#     model = OCRRegressionModel(input_shape=shape)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)

#     # criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
#     criterion = nn.MSELoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

#     os.makedirs("models", exist_ok=True)
#     best_loss = float("inf")

#     for epoch in range(args.epochs):
#         model.train()
#         epoch_loss = 0

#         for images, labels in tqdm(loader):
#             images = images.to(device)
#             labels = labels.to(device)

#             preds = model(images)  # B x W x C
#             # preds = preds.log_softmax(2)
#             # preds = preds.permute(1, 0, 2)  # T x B x C

#             # input_lengths = torch.full(size=(images.size(0),), fill_value=preds.size(0), dtype=torch.long)

#             loss = criterion(preds, labels)
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()

#             epoch_loss += loss.item()

#         avg_loss = epoch_loss / len(loader)
#         print(f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.4f}")

#         # Save latest model
#         torch.save(model.state_dict(), os.path.join("models", "ocr_model_latest.pth"))

#         # Save best model if loss improved
#         if avg_loss < best_loss:
#             best_loss = avg_loss
#             torch.save(model.state_dict(), os.path.join("models", "ocr_model_best.pth"))
#             print(f"Best model saved at epoch {epoch + 1} with loss {best_loss:.4f}")

# if __name__ == "__main__":
#     argsparser = argparse.ArgumentParser()
#     argsparser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
#     argsparser.add_argument("--csv_path", "-c", default="/home/pi/Desktop/lcd_dataset/labels.csv")
#     argsparser.add_argument("--shape", "-s", default=(1, 128, 128))
#     argsparser.add_argument("--epochs", "-e", default=100, type=int)
#     args = argsparser.parse_args()
#     train(img_path=args.img_path, csv_path=args.csv_path, shape=args.shape, args=args)