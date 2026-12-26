"""AttNet-T1 (Attentive Convolution, arXiv:2510.20092), re-implementation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.drop import DropPath
from timm.layers.norm import RmsNorm2d


class Context2Kernel(nn.Module):
    def __init__(self, kernel_size, input_channels):
        super().__init__()
        self.kernel_size = kernel_size
        self.pointwise_conv = nn.Conv2d(input_channels, input_channels, kernel_size=1)
        self.adaptive_avg_pooling = nn.AdaptiveAvgPool1d(kernel_size ** 2)  # as in the official code
        self.gelu = nn.GELU()
        self.output_projection_kernel = nn.Linear(kernel_size ** 2, kernel_size ** 2)

    def forward(self, X):
        b, c, h, w = X.shape
        X = self.pointwise_conv(X).flatten(-2, -1)
        X = self.gelu(self.adaptive_avg_pooling(X))
        X = self.output_projection_kernel(X)
        return X.reshape(b, c, self.kernel_size, self.kernel_size)


class DifferentialKernelModulation(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.gamma = nn.Parameter(torch.zeros(in_channels))

    def forward(self, x):
        mean = x.mean(dim=(-2, -1), keepdim=True)
        inhibition = self.sigmoid(self.gamma).view(1, -1, 1, 1)
        return x - inhibition * mean


class AttentiveConvolutionBlock(nn.Module):
    def __init__(self, in_channels, kernel_size):
        super().__init__()
        assert kernel_size % 2 == 1, "Use an odd kernel size to preserve spatial dimensions."
        self.kernel_size = kernel_size
        self.c2k = Context2Kernel(kernel_size, in_channels)
        self.dkm = DifferentialKernelModulation(in_channels)
        self.value_projection = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.output_projection = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        kernels = self.dkm(self.c2k(x)).reshape(B * C, 1, K, K)
        values = self.value_projection(x).reshape(1, B * C, H, W)
        output = F.conv2d(values, kernels, padding=K // 2, groups=B * C)
        return self.output_projection(output.reshape(B, C, H, W))


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GLU(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer, drop=0.,
                 glu_dconv=False, glu_norm=True):
        super().__init__()
        self.fc1 = nn.Conv2d(in_features, hidden_features * 2, 1)
        self.fc2 = nn.Conv2d(hidden_features, in_features, 1)
        if glu_dconv:
            self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3,
                                    padding=1, groups=hidden_features, bias=True)
        else:
            self.dwconv = nn.Identity()
        self.norm_layer = RmsNorm2d(hidden_features, eps=1e-6) if glu_norm else nn.Identity()
        self.act = act_layer()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x, v = self.fc1(x).chunk(2, dim=1)
        x = self.act(self.dwconv(x)) * v
        x = self.drop(self.norm_layer(x))
        return self.drop(self.fc2(x))


class LayerScale(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(1e-6 * torch.ones(channels))

    def forward(self, x):
        return x * self.gamma.view(1, -1, 1, 1)


class AttNetBlock(nn.Module):
    def __init__(self, input_channels, exp_rate, drop_path_rate=0.1):
        super().__init__()
        hidden = int(2 * input_channels * exp_rate / 3)
        self.lnorm1 = LayerNorm2d(input_channels, eps=1e-6)
        self.attConv = AttentiveConvolutionBlock(input_channels, kernel_size=3)
        self.layer_scale_1 = LayerScale(input_channels)
        self.lnorm2 = LayerNorm2d(input_channels, eps=1e-6)
        self.glu = GLU(input_channels, hidden, nn.GELU, glu_dconv=True)
        self.layer_scale_2 = LayerScale(input_channels)
        self.drop_path = DropPath(drop_path_rate)

    def forward(self, x):
        x = x + self.drop_path(self.layer_scale_1(self.attConv(self.lnorm1(x))))
        x = x + self.drop_path(self.layer_scale_2(self.glu(self.lnorm2(x))))
        return x


def conv_bn(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(o),
    )


class AttNetT1(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        depths = [2, 3, 12, 3]
        dims = [48, 96, 224, 384]
        exps = [8, 8, 4, 4]
        stem = nn.Sequential(conv_bn(3, 24), nn.GELU(), conv_bn(24, 48))
        self.downsample_layers = nn.ModuleList(
            [stem, conv_bn(48, 96), conv_bn(96, 224), conv_bn(224, 384)])
        self.stages = nn.ModuleList([
            nn.Sequential(*[AttNetBlock(dims[i], exps[i]) for _ in range(depths[i])])
            for i in range(4)])
        self.norm = nn.LayerNorm(384, eps=1e-5)
        self.head = nn.Linear(384, num_classes)

    def forward(self, x):
        for down, stage in zip(self.downsample_layers, self.stages):
            x = stage(down(x))
        return self.head(self.norm(x.mean(dim=(-2, -1))))
