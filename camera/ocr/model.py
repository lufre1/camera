# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class OCRRegressionModel(nn.Module):
    def __init__(self, input_shape=(1, 32, 128)):
        super(OCRRegressionModel, self).__init__()
        # self.cnn = nn.Sequential(
        #     nn.Conv2d(1, 64, 3, padding=1),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
        #     nn.Conv2d(64, 128, 3, padding=1),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
        # )

        # model that always predicts ~39.5
        # self.cnn = nn.Sequential(
        #     nn.Conv2d(1, 64, 3, padding=1),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
            
        #     nn.Conv2d(64, 128, 3, padding=1),
        #     nn.BatchNorm2d(128),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),

        #     nn.Conv2d(128, 256, 3, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(),
        #     nn.AdaptiveAvgPool2d((1, 1))
        # )

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))  # adaptive pooling ensures fixed size output
        )

        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            cnn_out = self.cnn(dummy)
            self.flatten_size = cnn_out.view(1, -1).size(1)

        # self.fc = nn.Sequential(
        #     nn.Linear(self.flatten_size, 128),
        #     nn.ReLU(),
        #     nn.Linear(128, 1)
        # )
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        return self.fc(x).squeeze(1)  # Output shape: (B,)

# class OCRModel(nn.Module):
#     def __init__(self, num_classes, input_shape=(1, 32, 128), rnn_hidden=128):
#         super(OCRModel, self).__init__()
#         self.cnn = nn.Sequential(
#             nn.Conv2d(1, 64, 3, padding=1),  # (B, 64, H, W)
#             nn.ReLU(),
#             nn.MaxPool2d(2, 2),              # (B, 64, H/2, W/2)
#             nn.Conv2d(64, 128, 3, padding=1),# (B, 128, H/2, W/2)
#             nn.ReLU(),
#             nn.MaxPool2d(2, 2),              # (B, 128, H/4, W/4)
#         )

#         # 🔍 Calculate the RNN input size dynamically
#         with torch.no_grad():
#             dummy = torch.zeros(1, *input_shape)
#             dummy_out = self.cnn(dummy)
#             b, c, h, w = dummy_out.size()
#             self.rnn_input_size = c * h

#         self.rnn = nn.LSTM(
#             input_size=self.rnn_input_size,
#             hidden_size=rnn_hidden,
#             bidirectional=True,
#             batch_first=True,
#         )
#         self.fc = nn.Linear(rnn_hidden * 2, num_classes + 1)  # +1 for CTC blank token

#     def forward(self, x):
#         x = self.cnn(x)                    # (B, C, H', W')
#         b, c, h, w = x.size()
#         x = x.permute(0, 3, 1, 2)          # (B, W', C, H')
#         x = x.contiguous().view(b, w, -1)  # (B, W', C*H')
#         x, _ = self.rnn(x)                 # (B, W', 2*hidden)
#         x = self.fc(x)                     # (B, W', num_classes + 1)
#         return x
