import torch
from torch.utils.data import Dataset
import cv2
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler as Scaler
from torchvision import transforms
import random

def preprocess_image(img, shape=(128, 128), scaler=None):
    """ Resize image to fixed height, proportional width (maintain aspect ratio) """
    if scaler is None:
        scaler = None #Scaler()
    if len(shape) == 3:
        shape = shape[1:]
    resized = cv2.resize(img, shape)
    # standardize
    # resized = scaler.fit_transform(resized)
    #resized = resized / 255.0
    resized = resized.astype('float32')
    return resized


class LCDDigitDataset(Dataset):
    def __init__(self, csv_path, image_dir, shape=(128, 128), transform=None):
        self.labels = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.shape = shape
        self.chars = "0123456789."
        self.scaler = Scaler()

        self.labels_mean = self.labels['label'].mean()
        self.labels_std = self.labels['label'].std()
        # print(f"dataset mean: {self.mean}, std: {self.std}")

        if transform is not None:
            self.transform = transform
        else:
            # Default augmentations for grayscale # EASY
            # self.transform = transforms.Compose([
            #     transforms.ToPILImage(),
            #     transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Safe for LCD screens
            #     transforms.ToTensor(),
            # ])
            # Default augmentations for grayscale # AGGRESSIVE
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.RandomApply([
                    transforms.RandomRotation(5),
                    transforms.RandomAffine(
                        degrees=0,
    	                translate=(0.02, 0.02),
                        scale=(0.98, 1.02),
                        # shear=2
                    ),
                    transforms.RandomPerspective(distortion_scale=0.05, p=0.3),
                ], p=0.5),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
                transforms.ToTensor(),  # Converts to (C, H, W) and normalizes to [0,1]
                # transforms.Lambda(lambda x: x + 0.01 * torch.randn_like(x)),
            ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_name = self.labels.iloc[idx, 0]
        label_text = self.labels.iloc[idx, 1]

        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # shape (H, W)
        image = preprocess_image(image, shape=self.shape, scaler=self.scaler)

        image = image.astype("uint8")  # needed for PIL input
        if self.transform:
            image = self.transform(image)  # result is torch.Tensor (1, H, W)

        # if still shape (H, W), add channel
        if len(image.shape) == 2:
            image = image.unsqueeze(0)

        # You are doing float regression for now
        label_value = float(label_text)
        label_tensor = torch.tensor((label_value - self.labels_mean) / self.labels_std, dtype=torch.float32)
        # label_tensor = torch.tensor(label_value / 100, dtype=torch.float32)
        # label_tensor = torch.tensor(label_value, dtype=torch.float32)

        return image, label_tensor
    
# class LCDDigitDataset(Dataset):
#     def __init__(self, csv_path, image_dir, shape=(128,128), transform=None):
#         self.labels = pd.read_csv(csv_path)
#         self.image_dir = image_dir
#         self.transform = transform
#         self.chars = "0123456789."  # all possible characters
#         self.scaler = Scaler()
#         self.shape = shape

#     def __len__(self):
#         return len(self.labels)

#     def __getitem__(self, idx):
#         img_name = self.labels.iloc[idx, 0]
#         label_text = self.labels.iloc[idx, 1]

#         img_path = os.path.join(self.image_dir, img_name)
#         image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         # image = cv2.resize(image, (128, 32)) #(128, 32))  # normalize input size
#         # image = image / 255.0  # normalize pixel values
#         image = preprocess_image(image, shape=self.shape, scaler=self.scaler)
#         if len(image.shape) == 2:
#             image = torch.tensor(image).unsqueeze(0).float()  # (1, H, W)
            
#         #label_encoded = [self.chars.index(c) for c in label_text]
#         #label_tensor = torch.tensor(label_encoded, dtype=torch.long)
#         label_value = float(label_text)
#         label_tensor = torch.tensor(label_value, dtype=torch.float32)

#         return image, label_tensor 
    