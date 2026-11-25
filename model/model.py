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

        self.stem = nn.Sequential(
            ConvBNReLU(3, 8, kernel_size=3, stride=1, padding=1)
        )
        self.stage1 = nn.Sequential(
            SkipConnectionBlock(8, 8),
            SkipConnectionBlock(8, 8)
        )
        self.stage2 = nn.Sequential(
            SkipConnectionBlock(8, 16, stride=2),
            SkipConnectionBlock(16, 16, stride=1)
        )
        self.stage3 = nn.Sequential(
            SkipConnectionBlock(16, 32, stride=2),
            SkipConnectionBlock(32, 32, stride=1)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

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