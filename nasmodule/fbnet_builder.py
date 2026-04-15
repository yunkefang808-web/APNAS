from __future__ import absolute_import, division, print_function, unicode_literals

import copy
import logging
import math
from collections import OrderedDict

import torch
import torch.nn as nn
from .layers import (
    BatchNorm2d,
    Conv2d,
    FrozenBatchNorm2d,
    interpolate,
    _NewEmptyTensorOp
)
from torchvision.transforms import Resize

PRIMITIVES = {
    # "skip": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
    #     C_in, C_out, stride
    # ),
    # "ir_k3": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
    #     C_in, C_out, 1, stride,kernel=3, **kwargs
    # ),
    # "ir_k5": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
    #     C_in, C_out, 1, stride, kernel=5, **kwargs
    # ),
    # "ir_k3_e1": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
    #     C_in, C_out, 1, stride, kernel=3, **kwargs
    # ),
    "ir_k3_e3": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
        C_in, C_out, 3, stride, kernel=3, **kwargs
    ),
    "ir_k3_e6": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
        C_in, C_out, 6, stride, kernel=3, **kwargs
    ),
    "ir_k5_e3": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
        C_in, C_out, 3, stride, kernel=5, **kwargs
    ),
    "ir_k5_e6": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
        C_in, C_out, 6, stride, kernel=5, **kwargs
    ),
    "ir_k7_e3": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
        C_in, C_out, 3, stride, kernel=7, **kwargs
    ),
    "ir_k7_e6": lambda C_in, C_out, expansion, stride, **kwargs: LinearBottleNeck(
        C_in, C_out, 6, stride, kernel=7, **kwargs
    ),
}

class LinearBottleNeck(nn.Module):
    def __init__(self, in_channels, out_channels, e=6, stride=1 , kernel=3, class_num=100):
        super().__init__()

        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * e, 1),
            nn.BatchNorm2d(in_channels * e),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(in_channels * e, in_channels * e, kernel, stride=stride, padding=(kernel // 2), groups=in_channels * e),#原先的padding=1,后来为了使不同卷积核尺寸的卷积候选模块的运算特征图结果能保持相同尺寸，根据卷积尺寸计算公式，采用了padding=（kernel//2）
            nn.BatchNorm2d(in_channels * e),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(in_channels * e, out_channels, 1),
            nn.BatchNorm2d(out_channels)
        )

        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):

        residual = self.residual(x)

        if self.stride == 1 and self.in_channels == self.out_channels:
            residual += x

        return residual