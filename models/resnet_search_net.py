'''本部分文件是根据nas搜出的结构结果来建立新的网络模型并训练'''
"""resnet in pytorch



[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun.

    Deep Residual Learning for Image Recognition
    https://arxiv.org/abs/1512.03385v1
"""

import torch
import torch.nn as nn
from nasmodule.fbnet_builder_v1 import PRIMITIVES
from nasmodule.lookup_table_builder_resnet import CANDIDATE_BLOCKS,SEARCH_SPACE


class ComplexConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(ComplexConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.padding = padding

        ## Model components
        self.conv_re = nn.Conv2d(int(in_channels/2), int(out_channels/2), kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)
        self.conv_im = nn.Conv2d(int(in_channels/2), int(out_channels/2), kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)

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

class BasicBlock_complex(nn.Module):
    """Basic Block for resnet 18 and resnet 34

    """

    #BasicBlock and BottleNeck block
    #have different output size
    #we use class attribute expansion
    #to distinct
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        #residual function
        self.residual_function = nn.Sequential(
            ComplexConv(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            ComplexConv(out_channels, out_channels * BasicBlock_complex.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock_complex.expansion)
        )

        #shortcut
        self.shortcut = nn.Sequential()

        #the shortcut output dimension is not the same with residual function
        #use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock_complex.expansion * out_channels:
            self.shortcut = nn.Sequential(
                ComplexConv(in_channels, out_channels * BasicBlock_complex.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock_complex.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))

class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers

    """
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, stride=stride, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * BottleNeck.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * BottleNeck.expansion),
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels * BottleNeck.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BottleNeck.expansion, stride=stride, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels * BottleNeck.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))

class ResNet_complex(nn.Module):#增添了“expand”参数来指定每一层通道的扩展倍数，同时对于expand可能出现带小数位的情况，对乘上expand参数的通道数外面添加了int()来转化成整型

    def __init__(self, block, num_block, num_classes=10,expand=1):
        super().__init__()

        self.expand = expand #这里是方便拓宽每层卷积层的宽度（通道数）而设定的系数，默认为1
        self.in_channels = int(64 * expand)

        self.conv1 = nn.Sequential(
            ComplexConv_first(999, int(64 * expand), kernel_size=3, padding=1, bias=False),#nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),#这里999代表当前输入的参数的值不影响运行，只是占位防报错
            nn.BatchNorm2d(int(64 *expand)),
            nn.ReLU(inplace=True))
        #we use a different inputsize than the original paper
        #so conv2_x's stride is 1
        self.conv2_1 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][0][0],C_out = SEARCH_SPACE["channel_size"][0],expansion = 999, stride = SEARCH_SPACE["strides"][0])
        self.conv2_2 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][1][0],C_out = SEARCH_SPACE["channel_size"][1],expansion = 999, stride = SEARCH_SPACE["strides"][1])
        self.conv2_3 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][1][0],
                                                       C_out=SEARCH_SPACE["channel_size"][1], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][1])
        self.conv2_4 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][1][0],
                                                       C_out=SEARCH_SPACE["channel_size"][1], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][1])
        self.conv3_1 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][2][0],C_out = SEARCH_SPACE["channel_size"][2],expansion = 999, stride = SEARCH_SPACE["strides"][2])
        self.conv3_2 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][3][0],C_out = SEARCH_SPACE["channel_size"][3],expansion = 999, stride = SEARCH_SPACE["strides"][3])
        self.conv3_3 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][3][0],
                                                       C_out=SEARCH_SPACE["channel_size"][3], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][3])
        self.conv3_4 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][3][0],
                                                       C_out=SEARCH_SPACE["channel_size"][3], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][3])
        self.conv4_1 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][4][0],C_out = SEARCH_SPACE["channel_size"][4],expansion = 999, stride = SEARCH_SPACE["strides"][4])
        self.conv4_2 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][5][0],C_out = SEARCH_SPACE["channel_size"][5],expansion = 999, stride = SEARCH_SPACE["strides"][5])
        self.conv4_3 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][5][0],
                                                       C_out=SEARCH_SPACE["channel_size"][5], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][5])
        self.conv4_4 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][5][0],
                                                       C_out=SEARCH_SPACE["channel_size"][5], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][5])
        self.conv4_5 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][5][0],
                                                       C_out=SEARCH_SPACE["channel_size"][5], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][5])
        self.conv4_6 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][5][0],
                                                       C_out=SEARCH_SPACE["channel_size"][5], expansion=999,
                                                       stride=SEARCH_SPACE["strides"][5])
        self.conv5_1 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][6][0],C_out = SEARCH_SPACE["channel_size"][6],expansion = 999, stride = SEARCH_SPACE["strides"][6])
        self.conv5_2 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][7][0],C_out = SEARCH_SPACE["channel_size"][7],expansion = 999, stride = SEARCH_SPACE["strides"][7])
        self.conv6_1 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][7][0],C_out=SEARCH_SPACE["channel_size"][7], expansion=999,stride=SEARCH_SPACE["strides"][7])
        self.conv6_2 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in=SEARCH_SPACE["input_shape"][7][0],C_out=SEARCH_SPACE["channel_size"][7], expansion=999,stride=SEARCH_SPACE["strides"][7])
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(int(512*expand * block.expansion), num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """make resnet layers(by layer i didnt mean this 'layer' was the
        same as a neuron netowork layer, ex. conv layer), one layer may
        contain more than one residual block

        Args:
            block: block type, basic block or bottle neck block
            out_channels: output depth channel number of this layer
            num_blocks: how many blocks per layer
            stride: the stride of the first block of this layer

        Return:
            return a resnet layer
        """

        # we have num_block blocks per layer, the first block
        # could be 1 or 2, other blocks would always be 1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        output = self.conv1(x)
        output = self.conv2_1(output)
        output = self.conv2_2(output)
        #output = self.conv2_3(output)
        #output = self.conv2_4(output)
        output = self.conv3_1(output)
        output = self.conv3_2(output)
        # output = self.conv3_3(output)
        # output = self.conv3_4(output)
        output = self.conv4_1(output)
        output = self.conv4_2(output)
        # output = self.conv4_3(output)
        # output = self.conv4_4(output)
        # output = self.conv4_5(output)
        # output = self.conv4_6(output)
        output = self.conv5_1(output)
        output = self.conv5_2(output)
        #output = self.conv6_1(output)
        #output = self.conv6_2(output)
        output = self.avg_pool(output)
        output = output.view(output.size(0), -1)
        output = self.fc(output)

        return output

def resnet18_search_net():
    """返回搜索结果"""
    return ResNet_complex(BasicBlock_complex, [2, 2, 2, 2],expand=2)

#ResNet_complex(BasicBlock_complex, [2, 2, 2, 2],expand=1.5)


