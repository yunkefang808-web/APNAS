"""mobilenetv2 in pytorch



[1] Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen

    MobileNetV2: Inverted Residuals and Linear Bottlenecks
    https://arxiv.org/abs/1801.04381
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ComplexConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ComplexConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ## Model components
        self.conv_re = nn.Conv2d(int(in_channels/2), int(out_channels/2), kernel_size, )
        self.conv_im = nn.Conv2d(int(in_channels/2), int(out_channels/2), kernel_size, )

    def forward(self, x):  # shpae of x : [batch,channel,axis1,axis2]
        # print("------------------\n")
        # print(x.shape)
        # print(x[:, : int(self.in_channels/2)].shape)
        # print(self.conv_re(x[:, : int(self.in_channels/2)]).shape)
        # print("------------------\n")
        real = self.conv_re(x[:, : int(self.in_channels/2)]) - self.conv_im(x[:, int(self.in_channels/2):])
        imaginary = self.conv_re(x[:, int(self.in_channels/2):]) + self.conv_im(x[:, : int(self.in_channels/2)])
        output = torch.cat((real, imaginary), dim=1)
        return output

class ComplexConv_first(nn.Module): #第一层卷积层，需要对传入的复数图像进行特殊处理，第一通道是幅度，第二通道是相位，第三通道还是幅度
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(ComplexConv_first, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.padding = padding

        ## Model components
        self.conv_re = nn.Conv2d(1, int(out_channels/2), kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)
        self.conv_im = nn.Conv2d(1, int(out_channels/2), kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)

    def forward(self, x):  # shpae of x : [batch,channel,axis1,axis2]
        # print("------------------\n")
        # print(x.shape)
        # print(x[:, 0].shape)
        # print("------------------\n")
        real = self.conv_re(x[:, 0].unsqueeze(1)) - self.conv_im(x[:, 1].unsqueeze(1)) #这里添加了"unsqueeze(1)"是因为在实际的训练中，x的输入尺寸是[batch,channel,axis1,axis2]，因为第一层比较特殊，为了获取幅度图和相位图，需要分别从最开始输入的3通道图像中单独提取第0通道和第1通道，而只提取单通道，提取出的特征图尺寸就会变为[batch,axis1,axis2],因此需要在第1维度位置进行扩充维度
        imaginary = self.conv_re(x[:, 1].unsqueeze(1)) + self.conv_im(x[:, 0].unsqueeze(1))
        output = torch.cat((real, imaginary), dim=1)
        return output


class LinearBottleNeck(nn.Module):

    def __init__(self, in_channels, out_channels, stride, t=6, class_num=100):
        super().__init__()

        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * t, 1),
            nn.BatchNorm2d(in_channels * t),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * t, in_channels * t, 3, stride=stride, padding=1, groups=in_channels * t),
            nn.BatchNorm2d(in_channels * t),
            nn.ReLU6(inplace=True),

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

class LinearBottleNeck_complex(nn.Module):

    def __init__(self, in_channels, out_channels, stride, t=6, class_num=100):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ## Model components
        self.conv_re = LinearBottleNeck(int(in_channels/2), int(out_channels/2), stride=stride,t=t)
        self.conv_im = LinearBottleNeck(int(in_channels/2), int(out_channels/2), stride=stride,t=t)

    def forward(self,x):
        real = self.conv_re(x[:, : int(self.in_channels/2)]) - self.conv_im(x[:, int(self.in_channels/2):])
        imaginary = self.conv_re(x[:, int(self.in_channels/2):]) + self.conv_im(x[:, : int(self.in_channels/2)])
        output = torch.cat((real, imaginary), dim=1)
        return output

# class MobileNetV2_complex(nn.Module):
#
#     def __init__(self, class_num=10):
#         super().__init__()
#
#         self.pre = nn.Sequential(
#             ComplexConv_first(3, 32, 1, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU6(inplace=True)
#         )
#
#         self.stage1 = LinearBottleNeck_complex(32, 16, 1, 1)
#         self.stage2 = self._make_stage(2, 16, 24, 2, 6) #参数列表第一个数字表示重复的次数
#         self.stage3 = self._make_stage(3, 24, 32, 2, 6)
#         self.stage4 = self._make_stage(4, 32, 64, 2, 6)
#         self.stage5 = self._make_stage(3, 64, 96, 1, 6)
#         self.stage6 = self._make_stage(3, 96, 160, 1, 6)
#         self.stage7 = LinearBottleNeck_complex(160, 320, 1, 6)
#
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(320, 1280, 1),
#             nn.BatchNorm2d(1280),
#             nn.ReLU6(inplace=True)
#         )
#
#         self.conv2 = nn.Conv2d(1280, class_num, 1)
#
#     def forward(self, x):
#         x = self.pre(x)
#         x = self.stage1(x)
#         x = self.stage2(x)
#         x = self.stage3(x)
#         x = self.stage4(x)
#         x = self.stage5(x)
#         x = self.stage6(x)
#         x = self.stage7(x)
#         x = self.conv1(x)
#         x = F.adaptive_avg_pool2d(x, 1)
#         x = self.conv2(x)
#         x = x.view(x.size(0), -1)
#
#         return x
#
#     def _make_stage(self, repeat, in_channels, out_channels, stride, t):
#
#         layers = []
#         layers.append(LinearBottleNeck_complex(in_channels, out_channels, stride, t))
#
#         while repeat - 1:
#             layers.append(LinearBottleNeck_complex(out_channels, out_channels, 1, t))
#             repeat -= 1
#
#         return nn.Sequential(*layers)

class MobileNetV2_complex(nn.Module):

    def __init__(self, class_num=10,expand = 1):
        super().__init__()

        self.pre = nn.Sequential(
            ComplexConv_first(3, int(32*expand), 1, padding=1),
            nn.BatchNorm2d(int(32*expand)),
            nn.ReLU6(inplace=True)
        )

        self.stage1 = LinearBottleNeck_complex(int(32*expand), int(16*expand), 1, 1)
        self.stage2 = self._make_stage(2, int(16*expand), int(24*expand), 2, 6) #参数列表第一个数字表示重复的次数
        self.stage3 = self._make_stage(3, int(24*expand), int(32*expand), 2, 6)
        self.stage4 = self._make_stage(4, int(32*expand), int(64*expand), 2, 6)
        self.stage5 = self._make_stage(3, int(64*expand), int(96*expand), 1, 6)
        self.stage6 = self._make_stage(3, int(96*expand), int(160*expand), 1, 6)
        self.stage7 = LinearBottleNeck_complex(int(160*expand), int(320*expand), 1, 6)

        self.conv1 = nn.Sequential(
            #nn.Conv2d(int(320*expand), int(1280*expand), 1),
            ComplexConv(int(320 * expand), int(1280 * expand), 1),
            nn.BatchNorm2d(int(1280*expand)),
            nn.ReLU6(inplace=True)
        )

        #self.conv2 = nn.Conv2d(int(1280*expand), class_num, 1)
        self.conv2 = ComplexConv(int(1280 * expand), class_num, 1)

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
        layers.append(LinearBottleNeck_complex(in_channels, out_channels, stride, t))

        while repeat - 1:
            layers.append(LinearBottleNeck_complex(out_channels, out_channels, 1, t))
            repeat -= 1

        return nn.Sequential(*layers)

def mobilenetv2_complex():
    return MobileNetV2_complex()

def mobilenetv2_complex_expand2():
    return MobileNetV2_complex(expand=2)

def mobilenetv2_complex_expand3():
    return MobileNetV2_complex(expand=3)