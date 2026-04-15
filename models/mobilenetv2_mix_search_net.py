"""mobilenetv2 in pytorch



[1] Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen

    MobileNetV2: Inverted Residuals and Linear Bottlenecks
    https://arxiv.org/abs/1801.04381
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Resize
from nasmodule.lookup_table_builder import LookUpTable, CANDIDATE_BLOCKS, SEARCH_SPACE
from nasmodule.fbnet_builder import PRIMITIVES
from nasmodule.darknet_search import MixedOperation
from .mobilenetv2_complex import ComplexConv_first


class LinearBottleNeck(nn.Module):

    def __init__(self, in_channels, out_channels, stride, t=6, class_num=100):
        super().__init__()

        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * t, 1),
            nn.BatchNorm2d(in_channels * t),
            #nn.ReLU6(inplace=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(in_channels * t, in_channels * t, 3, stride=stride, padding=1, groups=in_channels * t),
            nn.BatchNorm2d(in_channels * t),
            #nn.ReLU6(inplace=True),
            nn.ReLU(inplace=True),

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
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            #nn.ReLU6(inplace=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            #nn.ReLU6(inplace=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 96, stride=2, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            #nn.ReLU6(inplace=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(96, 160, stride=1, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            #nn.ReLU6(inplace=True),
            nn.ReLU(inplace=True),
        )
        self.pre = nn.Sequential(
            #nn.Conv2d(3, 32, 1, padding=1),
            ComplexConv_first(3, int(32), 1, padding=1),
            nn.BatchNorm2d(32),
            #nn.ReLU6(inplace=True)
            nn.ReLU(inplace=True),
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
            nn.ReLU(inplace=True),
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

class MobileNetV2_modify_mix_nas(nn.Module):

    def __init__(self, class_num=10):
        super().__init__()

        lookup_table = LookUpTable()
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
        self.stage1 = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(0,1)
        ])
        self.stage2 = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(1,3)
        ])
        self.stage3 = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(3,6)
        ])
        self.stage4 = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(6,10)
        ])
        self.stage5 = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(10,13)
        ])
        self.stage6 = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(13,16)
        ])
        self.stage7 = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(16,17)
        ])

        self.conv1 = nn.Sequential(
            nn.Conv2d(320, 1280, 1), #nn.Conv2d(320, 1280, 1),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True)
        )

        self.conv2 = nn.Conv2d(1280, class_num, 1)
        self.torch_resize = Resize([ 17, 17])
        self.se_S1 = SE_Block(160, 2)

    from torch.autograd import Variable
    def forward(self, x, latency_to_accumulate=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda(),
                flops_to_accumulate=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda(),
                param_to_accumulate=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda(),
                b_accumulate_flops=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda()):
        y = self.phase(x[:, 1,].unsqueeze(1))
        x = self.pre(x)
        for mixed_op in self.stage1:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        for mixed_op in self.stage2:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        for mixed_op in self.stage3:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        for mixed_op in self.stage4:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        for mixed_op in self.stage5:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        for mixed_op in self.stage6:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        x = self.torch_resize(y) * x
        x = self.se_S1(x)

        for mixed_op in self.stage7:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        x = self.conv1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)

        return x

class MobileNetV2_mix_search_net(nn.Module):

    def __init__(self, class_num=10):#class_num=10
        super().__init__()

        lookup_table = LookUpTable()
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
        self.stage1 = PRIMITIVES[CANDIDATE_BLOCKS[2]](C_in = SEARCH_SPACE["input_shape"][0][0],C_out=SEARCH_SPACE["channel_size"][0], expansion=999,stride=SEARCH_SPACE["strides"][0])
        self.stage2_1 = PRIMITIVES[CANDIDATE_BLOCKS[0]](C_in=SEARCH_SPACE["input_shape"][1][0],C_out=SEARCH_SPACE["channel_size"][1], expansion=999,stride=SEARCH_SPACE["strides"][1])
        self.stage2_2 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][2][0],C_out=SEARCH_SPACE["channel_size"][2], expansion=999,stride=SEARCH_SPACE["strides"][2])
        self.stage3_1 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][3][0],C_out=SEARCH_SPACE["channel_size"][3], expansion=999,stride=SEARCH_SPACE["strides"][3])
        self.stage3_2 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][4][0],C_out=SEARCH_SPACE["channel_size"][4], expansion=999,stride=SEARCH_SPACE["strides"][4])
        self.stage3_3 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][5][0],C_out=SEARCH_SPACE["channel_size"][5], expansion=999,stride=SEARCH_SPACE["strides"][5])
        self.stage4_1 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][6][0],C_out=SEARCH_SPACE["channel_size"][6], expansion=999,stride=SEARCH_SPACE["strides"][6])
        self.stage4_2 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][7][0],C_out=SEARCH_SPACE["channel_size"][7], expansion=999,stride=SEARCH_SPACE["strides"][7])
        self.stage4_3 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][8][0],C_out=SEARCH_SPACE["channel_size"][8], expansion=999,stride=SEARCH_SPACE["strides"][8])
        self.stage4_4 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][9][0],C_out=SEARCH_SPACE["channel_size"][9], expansion=999,stride=SEARCH_SPACE["strides"][9])
        self.stage5_1 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][10][0],C_out=SEARCH_SPACE["channel_size"][10], expansion=999,stride=SEARCH_SPACE["strides"][10])
        self.stage5_2 = PRIMITIVES[CANDIDATE_BLOCKS[1]](C_in=SEARCH_SPACE["input_shape"][11][0],C_out=SEARCH_SPACE["channel_size"][11], expansion=999,stride=SEARCH_SPACE["strides"][11])
        self.stage5_3 = PRIMITIVES[CANDIDATE_BLOCKS[1]](C_in=SEARCH_SPACE["input_shape"][12][0],C_out=SEARCH_SPACE["channel_size"][12], expansion=999,stride=SEARCH_SPACE["strides"][12])
        self.stage6_1 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][13][0],C_out=SEARCH_SPACE["channel_size"][13], expansion=999,stride=SEARCH_SPACE["strides"][13])
        self.stage6_2 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][14][0],C_out=SEARCH_SPACE["channel_size"][14], expansion=999,stride=SEARCH_SPACE["strides"][14])
        self.stage6_3 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in=SEARCH_SPACE["input_shape"][15][0],C_out=SEARCH_SPACE["channel_size"][15], expansion=999,stride=SEARCH_SPACE["strides"][15])
        self.stage7 = PRIMITIVES[CANDIDATE_BLOCKS[3]](C_in = SEARCH_SPACE["input_shape"][16][0],C_out=SEARCH_SPACE["channel_size"][16], expansion=999,stride=SEARCH_SPACE["strides"][16])

        self.conv1 = nn.Sequential(
            nn.Conv2d(320, 1280, 1), #nn.Conv2d(320, 1280, 1),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True)
        )

        self.conv2 = nn.Conv2d(1280, class_num, 1)
        self.torch_resize = Resize([ 17, 17])
        self.se_S1 = SE_Block(160, 2)

    def forward(self, x):
        y = self.phase(x[:, 1, ].unsqueeze(1))
        x = self.pre(x)
        x = self.stage1(x)
        x = self.stage2_1(x)
        x = self.stage2_2(x)
        x = self.stage3_1(x)
        x = self.stage3_2(x)
        x = self.stage3_3(x)
        x = self.stage4_1(x)
        x = self.stage4_2(x)
        x = self.stage4_3(x)
        x = self.stage4_4(x)
        x = self.stage5_1(x)
        x = self.stage5_2(x)
        x = self.stage5_3(x)
        x = self.stage6_1(x)
        x = self.stage6_2(x)
        x = self.stage6_3(x)
        x = self.torch_resize(y) * x
        x = self.se_S1(x)

        x = self.stage7(x)
        x = self.conv1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)

        return x

def mobilenetv2_modify_mix_3():
    return MobileNetV2_modify_mix_3()

def mobilenetv2_modify_mix_nas():
    return MobileNetV2_modify_mix_nas()

def mobilenetv2_mix_search_net():
    return MobileNetV2_mix_search_net()