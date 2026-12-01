import torch.nn as nn

'''
X -> Conv2d -> BatchNorm2d -> ReLU
'''
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        """
        Construct a bias-free convolution followed by BatchNorm and ReLU.
        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            kernel_size: Convolution kernel size; defaults to 3.
            stride: Convolution stride; defaults to 1.
            padding: Convolution padding; defaults to 1.
        """
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        Applies convolution, BatchNorm, and ReLU (in that order)

        Args:
            x: Input tensor X of shape (B, in_channels, H, W).

        Returns:
            Tensor of shape (B, out_channels, H_out, W_out), with spatial sizes
            determined by the convolution kernel, stride, and padding.
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

'''
X -> Conv-BN-ReLU -> Conv-BN -> F(X)
Shortcut path S(X) is X if the input and output shapes 
are the same and BN(Conv(X)) otherwise.

Final output Y = ReLU(F(X) + S(X))
'''
class SkipConnectionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        """Construct the two-convolution main path and a matching shortcut.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of channels produced by both paths.
            stride: Stride of the first main-path convolution and projection; defaults to 1.

        Notes:
            Use an identity shortcut only when stride is 1 and channel counts agree.
            Otherwise use a 1x1 convolution plus BatchNorm to match the main path.
        """
        super().__init__()

        self.block1 = nn.Sequential(ConvBNReLU(in_channels, out_channels, stride=stride))
        self.block2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=1, bias=False)
        self.block3 = nn.BatchNorm2d(out_channels)
        if stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """Compute Y = ReLU(F(X) + S(X)) with matching path shapes.

        Args:
            x: Input X of shape (B, in_channels, H, W).

        Returns:
            Tensor Y of shape (B, out_channels, H_out, W_out); stride controls
            spatial downsampling, and ReLU follows the residual addition.
        """
        s = self.shortcut(x)
        f = self.block1(x)
        f = self.block2(f)
        f = self.block3(f)
        x = self.relu(f + s)
        return x