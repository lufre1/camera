import argparse
import csv
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from contextlib import redirect_stdout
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
    def __init__(self, patience=15, min_delta=1e-4):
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
    shape_string = str(shape[1:]).replace(', ', '_').replace('(', '').replace(')', '')
    # Create logs directory if needed
    os.makedirs("logs", exist_ok=True)
    # Path to the log file
    log_path = os.path.join("logs", f"{args.name}_ps{shape_string}.log")

    dataset = LCDDigitDataset(csv_path, img_path, shape=shape)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    models_path = os.path.join("models", f"{args.name}_ps{shape_string}")
    os.makedirs(models_path, exist_ok=True)
    checkpoint_path = os.path.join(models_path, "ocr_model_best.pth")

    model = OCRRegressionModel(input_shape=shape)
    # Optimizer selection
    optimizer = {
        "adam": torch.optim.Adam(model.parameters(), lr=args.lr),
        "sgd": torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9),
    }[args.optimizer.lower()]
    # Scheduler (optional)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    best_loss = float("inf")

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        best_loss = checkpoint.get('best_loss', best_loss)
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"✅ Loaded checkpoint from {checkpoint_path}")
        with open(log_path, mode='a', newline='') as file:
            with redirect_stdout(file):
                print(f"✅ Loaded checkpoint from {checkpoint_path}")

    else:
        print("⚠️ No checkpoint found, training from scratch.")
        with open(log_path, mode='a', newline='') as file:
            with redirect_stdout(file):
                
                print("Model architecture:\n")
                print(model)  # prints full architecture
                print(f"\nModel input shape ({shape_string}):\n")

                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

                print(f"\nTotal parameters: {total_params:,}")
                print(f"Trainable parameters: {trainable_params:,}\n")
                print("---------- logs ----------\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.SmoothL1Loss() # nn.MSELoss()

    # Train
    early_stopper = EarlyStopper(patience=args.patience)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0

        for images, labels in tqdm(loader):
            # save images from epoch 1 to current dir
            # if epoch % 2 == 0:
            #     for i, img in enumerate(images):
            #         arr = ((img.squeeze().numpy() * dataset.std/255 + dataset.mean/255) * 255).astype(np.uint8)
            #         cv2.imwrite(f"epoch_{epoch}_image_{i}.png", arr)
            images = images.to(device)
            labels = labels.to(device)

            preds = model(images)
            print("preds and labels\n",
                  preds * dataset.labels_std + dataset.labels_mean,
                  "\n",
                  labels * dataset.labels_std + dataset.labels_mean)
            # debug
            # print("pred", preds[:5])
            # print("label", labels[:5])

            loss = criterion(preds, labels)
            print("loss of batch:", loss.item())

            optimizer.zero_grad()
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        print(f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.4f}")

        scheduler.step(avg_loss)  # Step the scheduler

        # Save latest model
        # torch.save(model.state_dict(), os.path.join(models_path, "ocr_model_latest.pth"))

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_loss': best_loss,
            }, os.path.join(models_path, "ocr_model_best.pth"))
            print(f"Best model saved at epoch {epoch + 1} with loss {best_loss:.4f}")
            # Save best loss and epoch to CSV
            with open(log_path, mode='a', newline='') as file:
                with redirect_stdout(file):
                    print(f"Best model saved at epoch {epoch + 1} with loss {best_loss:.4f}")

        # Check early stopping
        if early_stopper.check(avg_loss):
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

if __name__ == "__main__":
    argsparser = argparse.ArgumentParser()
    argsparser.add_argument("--name", "-n", default="ocr_model")
    argsparser.add_argument("--img_path", "-i", default="/home/pi/Desktop/lcd_dataset/images/")
    argsparser.add_argument("--csv_path", "-c", default="/home/pi/Desktop/lcd_dataset/labels.csv")
    argsparser.add_argument("--shape", "-s", default=(1, 256, 256), type=eval)
    argsparser.add_argument("--epochs", "-e", default=500, type=int)
    argsparser.add_argument("--optimizer", "-o", default="adam", choices=["adam", "sgd"])
    argsparser.add_argument("--lr", type=float, default=5e-4) # 0.005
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