"""mobilenetv2 in pytorch



[1] Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen

    MobileNetV2: Inverted Residuals and Linear Bottlenecks
    https://arxiv.org/abs/1801.04381
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Resize


class LinearBottleNeck(nn.Module):

    def __init__(self, in_channels, out_channels, stride, t=6, class_num=100):
        super().__init__()

        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * t, 1),
            nn.BatchNorm2d(in_channels * t),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(in_channels * t, in_channels * t, 3, stride=stride, padding=1, groups=in_channels * t),
            nn.BatchNorm2d(in_channels * t),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(in_channels * t, out_channels, 1),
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


class SE_Block(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SE_Block, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

    def forward_hook(self, module, input, output):
        self.attention = output

class MobileNetV2(nn.Module):

    def __init__(self, class_num=100):
        super().__init__()

        self.pre = nn.Sequential(
            nn.Conv2d(3, 32, 1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        self.stage1 = LinearBottleNeck(32, 16, 1, 1)
        self.stage2 = self._make_stage(2, 16, 24, 2, 6)
        self.stage3 = self._make_stage(3, 24, 32, 2, 6)
        self.stage4 = self._make_stage(4, 32, 64, 2, 6)
        self.stage5 = self._make_stage(3, 64, 96, 1, 6)
        self.stage6 = self._make_stage(3, 96, 160, 1, 6)
        self.stage7 = LinearBottleNeck(160, 320, 1, 6)

        self.conv1 = nn.Sequential(
            nn.Conv2d(320, 1280, 1),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True)
        )

        self.conv2 = nn.Conv2d(1280, class_num, 1)

    def forward(self, x):
        x = self.pre(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.conv1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)

        return x

    def _make_stage(self, repeat, in_channels, out_channels, stride, t):
        layers = []
        layers.append(LinearBottleNeck(in_channels, out_channels, stride, t))

        while repeat - 1:
            layers.append(LinearBottleNeck(out_channels, out_channels, 1, t))
            repeat -= 1

        return nn.Sequential(*layers)

class MobileNetV2_modify(nn.Module):

    def __init__(self, class_num=10):
        super().__init__()

        self.pre = nn.Sequential(
            nn.Conv2d(1, 32, 1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        self.stage1 = LinearBottleNeck(32, 16, 1, 1)
        self.stage2 = self._make_stage(2, 16, 24, 2, 6)
        self.stage3 = self._make_stage(3, 24, 32, 2, 6)
        self.stage4 = self._make_stage(4, 32, 64, 2, 6)
        self.stage5 = self._make_stage(3, 64, 96, 1, 6)
        self.stage6 = self._make_stage(3, 96, 320, 1, 6)#self.stage6 = self._make_stage(3, 96, 160, 1, 6)
        self.stage7 = LinearBottleNeck(320, 640, 1, 6)#self.stage7 = LinearBottleNeck(160, 320, 1, 6)

        self.conv1 = nn.Sequential(
            nn.Conv2d(640, 1280, 1),#nn.Conv2d(320, 1280, 1)
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True)
        )

        self.conv2 = nn.Conv2d(1280, class_num, 1)

    def forward(self, x):
        x = self.pre(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.conv1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)

        return x

    def _make_stage(self, repeat, in_channels, out_channels, stride, t):

        layers = []
        layers.append(LinearBottleNeck(in_channels, out_channels, stride, t))

        while repeat - 1:
            layers.append(LinearBottleNeck(out_channels, out_channels, 1, t))
            repeat -= 1

        return nn.Sequential(*layers)

from .mobilenetv2_complex import ComplexConv_first
class MobileNetV2_modify_mix(nn.Module): #这里尝试将第一层换成复数域卷积对导入的复数域图像进行处理

    def __init__(self, class_num=4):
        super().__init__()

        self.pre = nn.Sequential(
            #nn.Conv2d(3, 32, 1, padding=1),
            ComplexConv_first(3, int(32), 1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        self.stage1 = LinearBottleNeck(32, 16, 1, 1)
        self.stage2 = self._make_stage(2, 16, 24, 2, 6)
        self.stage3 = self._make_stage(3, 24, 32, 2, 6)
        self.stage4 = self._make_stage(4, 32, 64, 2, 6)
        self.stage5 = self._make_stage(3, 64, 96, 1, 6)
        self.stage6 = self._make_stage(3, 96, 160, 1, 6)#self.stage6 = self._make_stage(3, 96, 160, 1, 6)
        self.stage7 = LinearBottleNeck(160, 320, 1, 6)#self.stage7 = LinearBottleNeck(160, 320, 1, 6)

        self.conv1 = nn.Sequential(
            nn.Conv2d(320, 1280, 1), #nn.Conv2d(320, 1280, 1),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True)
        )

        self.conv2 = nn.Conv2d(1280, class_num, 1)

    def forward(self, x):
        x = self.pre(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.conv1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)

        return x

    def _make_stage(self, repeat, in_channels, out_channels, stride, t):
        layers = []
        layers.append(LinearBottleNeck(in_channels, out_channels, stride, t))

        while repeat - 1:
            layers.append(LinearBottleNeck(out_channels, out_channels, 1, t))
            repeat -= 1

        return nn.Sequential(*layers)

class MobileNetV2_modify_mix_2(nn.Module): #这里尝试在MobileNetV2_modify_mix的基础上（将第一层换成复数域卷积对导入的复数域图像进行处理），加入类似PIHA方法中的注意力机制应用到相位域的情况
    '''
    方案一：在复数域计算后（self.pre计算后）引出一轮旁支，接到self.stage4的计算结果后与其相乘
    方案二：在复数域计算前的原始输入数据中，单独引出支路对相位通道进行计算，再接到self.stage4的计算结果后与其相乘
    '''
    def __init__(self, class_num=10):
        super().__init__()

        self.phase = nn.Sequential(
            nn.Conv2d(32, 32, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),

            nn.Conv2d(32, 64, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),

            nn.Conv2d(64, 96, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU6(inplace=True),

            nn.Conv2d(96, 160, stride=1, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU6(inplace=True),
        )
        self.pre = nn.Sequential(
            #nn.Conv2d(3, 32, 1, padding=1),
            ComplexConv_first(3, int(32), 1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        self.stage1 = LinearBottleNeck(32, 16, 1, 1)
        self.stage2 = self._make_stage(2, 16, 24, 2, 6)
        self.stage3 = self._make_stage(3, 24, 32, 2, 6)
        self.stage4 = self._make_stage(4, 32, 64, 2, 6)
        self.stage5 = self._make_stage(3, 64, 96, 1, 6)
        self.stage6 = self._make_stage(3, 96, 160, 1, 6)#self.stage6 = self._make_stage(3, 96, 160, 1, 6)
        self.stage7 = LinearBottleNeck(160, 320, 1, 6)#self.stage7 = LinearBottleNeck(160, 320, 1, 6)

        self.conv1 = nn.Sequential(
            nn.Conv2d(320, 1280, 1), #nn.Conv2d(320, 1280, 1),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True)
        )

        self.conv2 = nn.Conv2d(1280, class_num, 1)

    def forward(self, x):
        x = self.pre(x)
        y = self.phase(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        # print(x.size())
        # print(y.size())
        x = self.stage5(x)
        x = self.stage6(x)
        x = y * x
        x = self.stage7(x)
        x = self.conv1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)

        return x

    def _make_stage(self, repeat, in_channels, out_channels, stride, t):
        layers = []
        layers.append(LinearBottleNeck(in_channels, out_channels, stride, t))

        while repeat - 1:
            layers.append(LinearBottleNeck(out_channels, out_channels, 1, t))
            repeat -= 1

        return nn.Sequential(*layers)

class MobileNetV2_modify_mix_3(nn.Module): #这里尝试在MobileNetV2_modify_mix的基础上（将第一层换成复数域卷积对导入的复数域图像进行处理），加入类似PIHA方法中的注意力机制应用到相位域的情况
    '''
    方案一：在复数域计算后（self.pre计算后）引出一轮旁支，接到self.stage4的计算结果后与其相乘
    方案二：在复数域计算前的原始输入数据中，单独引出支路对相位通道进行计算，再接到self.stage4的计算结果后与其相乘
    '''
    def __init__(self, class_num=10):
        super().__init__()

        self.phase = nn.Sequential(
            nn.Conv2d(1, 32, stride=1, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 32, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 64, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(64, 96, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),

            nn.Conv2d(96, 160, stride=1, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            #nn.ReLU6(inplace=True),
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),
        )
        self.pre = nn.Sequential(
            #nn.Conv2d(3, 32, 1, padding=1),
            ComplexConv_first(3, int(32), 1, padding=1),
            nn.BatchNorm2d(32),
            #nn.ReLU6(inplace=True)
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),
        )

        self.stage1 = LinearBottleNeck(32, 16, 1, 1)
        self.stage2 = self._make_stage(2, 16, 24, 2, 6)
        self.stage3 = self._make_stage(3, 24, 32, 2, 6)
        self.stage4 = self._make_stage(4, 32, 64, 2, 6)
        self.stage5 = self._make_stage(3, 64, 96, 1, 6)
        self.stage6 = self._make_stage(3, 96, 160, 1, 6)#self.stage6 = self._make_stage(3, 96, 160, 1, 6)
        self.stage7 = LinearBottleNeck(160, 320, 1, 6)#self.stage7 = LinearBottleNeck(160, 320, 1, 6)

        self.conv1 = nn.Sequential(
            nn.Conv2d(320, 1280, 1), #nn.Conv2d(320, 1280, 1),
            nn.BatchNorm2d(1280),
            #nn.ReLU6(inplace=True)
            #nn.ReLU(inplace=True),
            nn.SiLU(inplace=True),
        )

        self.conv2 = nn.Conv2d(1280, class_num, 1)
        self.torch_resize = Resize([ 17, 17])
        self.se_S1 = SE_Block(160, 2)

    def forward(self, x):
        y = self.phase(x[:, 1,].unsqueeze(1))
        x = self.pre(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.torch_resize(y) * x
        x = self.se_S1(x)

        x = self.stage7(x)
        x = self.conv1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)

        return x

    def _make_stage(self, repeat, in_channels, out_channels, stride, t):
        layers = []
        layers.append(LinearBottleNeck(in_channels, out_channels, stride, t))

        while repeat - 1:
            layers.append(LinearBottleNeck(out_channels, out_channels, 1, t))
            repeat -= 1

        return nn.Sequential(*layers)

def mobilenetv2():
    return MobileNetV2()

def mobilenetv2_modify():
    return MobileNetV2_modify()

def mobilenetv2_modify_mix():
    return MobileNetV2_modify_mix()

def mobilenetv2_modify_mix_3():
    return MobileNetV2_modify_mix_3()