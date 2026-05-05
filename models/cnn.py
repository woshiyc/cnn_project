import torch.nn as nn
from models.blocks import ConvBlockWithPool


class CNN(nn.Module):
    def __init__(self, input_channels: int = 3, num_classes: int = 10):
        super().__init__()
        #
        self.block1 = ConvBlockWithPool(input_channels, 32)   # 32x16x16
        self.block2 = ConvBlockWithPool(32, 64)               # 64x8x8
        self.block3 = ConvBlockWithPool(64, 128)             # 128x4x4

        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.fc2(x)