import torch
from torch.utils.data import Dataset
import cv2
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler as Scaler

def preprocess_image(img, shape=(128, 128), scaler=None):
    """ Resize image to fixed height, proportional width (maintain aspect ratio) """
    if scaler is None:
        scaler = Scaler()
    if len(shape) == 3:
        shape = shape[1:]
    resized = cv2.resize(img, shape)
    # standardize
    # resized = scaler.fit_transform(resized)
    resized = resized / 255.0
    resized = resized.astype('float32')
    return resized

class LCDDigitDataset(Dataset):
    def __init__(self, csv_path, image_dir, shape=(128,64), transform=None):
        self.labels = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform
        self.chars = "0123456789."  # all possible characters
        self.scaler = Scaler()
        self.shape = shape

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_name = self.labels.iloc[idx, 0]
        label_text = self.labels.iloc[idx, 1]

        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        # image = cv2.resize(image, (128, 32)) #(128, 32))  # normalize input size
        # image = image / 255.0  # normalize pixel values
        image = preprocess_image(image, shape=self.shape, scaler=self.scaler)
        if len(image.shape) == 2:
            image = torch.tensor(image).unsqueeze(0).float()  # (1, H, W)
            
        #label_encoded = [self.chars.index(c) for c in label_text]
        #label_tensor = torch.tensor(label_encoded, dtype=torch.long)
        label_value = float(label_text)
        label_tensor = torch.tensor(label_value, dtype=torch.float32)

        return image, label_tensor 
    