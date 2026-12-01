import torch
import torch.nn as nn
from model_layers import *


class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        """
        Build a three-stage CNN with two residual blocks per stage.

        Args:
            num_classes: Number of output logits per image; defaults to the 10 CIFAR-10 classes.

        Notes:
            Use stage widths 8, 16, 32, downsample at the start of stages 2 and 3,
            then apply global average pooling and a linear classifier.
        """
        super().__init__()

        # O = [I - K + 2P]/S + 1
        self.layers = [
            # 850 x 500 x 3 -> 425 x 250 x 64 (original paper: 224 x 224 x 64)
            nn.Sequential(ConvBNReLU(3, 64, kernel_size=7, stride=2, padding=3)),
            # 425 x 250 x 64 -> 212 x 125 x 64 (original paper: 112 x 112 x 64)
            nn.MaxPool2d((2, 2), stride=2),

            # 212 x 125 x 64 -> 212 x 125 x 192 (original paper: 112 x 112 x 192)
            nn.Sequential(ConvBNReLU(64, 192, kernel_size=3, stride=1, padding=1)),
            # 212 x 125 x 192 -> 106 x 62 x 192
            nn.MaxPool2d((2, 2), stride=2),

            nn.Sequential(
                # 106 x 62 x 192 -> 106 x 62 x 128
                ConvBNReLU(192, 128, kernel_size=1, stride=1, padding=0),
                # 106 x 62 x 128 -> 106 x 62 x 256
                ConvBNReLU(128, 256, kernel_size=3, stride=1, padding=1),
                # 106 x 62 x 256 -> 106 x 62 x 256
                ConvBNReLU(256, 256, kernel_size=1, stride=1, padding=0),
                # 106 x 62 x 256 -> 106 x 62 x 512
                ConvBNReLU(256, 512, kernel_size=3, stride=1, padding=1)
            ),
            # 106 x 62 x 512 -> 53 x 31 x 512
            nn.MaxPool2d((2, 2), stride=2),

            nn.Sequential(
                ConvBNReLU(512, 256, kernel_size=1, stride=1, padding=0),
                ConvBNReLU(256, 512, kernel_size=3, stride=1, padding=1),
                ConvBNReLU(512, 256, kernel_size=1, stride=1, padding=0),
                ConvBNReLU(256, 512, kernel_size=3, stride=1, padding=1),
                ConvBNReLU(512, 256, kernel_size=1, stride=1, padding=0),
                ConvBNReLU(256, 512, kernel_size=3, stride=1, padding=1),
                ConvBNReLU(512, 256, kernel_size=1, stride=1, padding=0),
                ConvBNReLU(256, 512, kernel_size=3, stride=1, padding=1),

                ConvBNReLU(512, 512, kernel_size=1, stride=1, padding=0),
                ConvBNReLU(512, 1024, kernel_size=3, stride=1, padding=1),
            ),
            # 53 x 31 x 1024 -> 26 x 15 x 1024
            nn.MaxPool2d((2, 2), stride=2),

            nn.Sequential(
                ConvBNReLU(1024, 512, kernel_size=1, stride=1, padding=0),
                ConvBNReLU(512, 1024, kernel_size=3, stride=1, padding=1),
                ConvBNReLU(1024, 512, kernel_size=1, stride=1, padding=0),
                ConvBNReLU(512, 1024, kernel_size=3, stride=1, padding=1),

                ConvBNReLU(1024, 1024, kernel_size=3, stride=1, padding=1),
                # 26 x 15 x 1024 -> 13 x 8 x 1024
                ConvBNReLU(1024, 1024, kernel_size=3, stride=2, padding=1),
            ),

            # 13 x 7 x 1024 -> 13 x 8 x 1024
            nn.Sequential(
                ConvBNReLU(1024, 1024, kernel_size=3, stride=1, padding=1),
                ConvBNReLU(1024, 1024, kernel_size=3, stride=1, padding=1),
            ),

            nn.Flatten(),
            nn.Linear(13*8*1024, 2048),
            nn.Dropout(0.5),
            nn.Linear(2048, 13*8*(5+5+5))
        ]

    def forward(self, x):
        """Map a minibatch of RGB images to raw class logits.

        Args:
            x: Input image tensor of shape (B, 3, 32, 32).

        Returns:
            Logits of shape (B, num_classes), without softmax, suitable for cross-entropy.
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def initialize_weights(module):
    """
    Initialize supported layer weights and biases in place.

    Args:
        module: One nn.Module visited by model.apply(initialize_weights).

    Returns:
        None. Initialize Conv2d with He normal (fan_in, ReLU), BatchNorm2d
        with unit scale and zero shift, and Linear with normal std=0.01
        and zero bias. Leave other module types unchanged.
    """
    # He normal initialization for nn.Conv2d
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(
            module.weight, mode="fan_in", nonlinearity="relu"
        )
    # weight to 1 and bias to 0 for nn.BatchNorm2d
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    # initialize weight ~ N(0, 0.01^2) and bias to 0 for nn.Linear
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)