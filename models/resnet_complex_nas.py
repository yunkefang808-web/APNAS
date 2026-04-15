import torch
from torch import nn
from collections import OrderedDict
from nasmodule.fbnet_builder_v1 import ConvBNRelu, Flatten
from nasmodule.lookup_table_builder_resnet import LookUpTable
import numpy as np
from nasmodule.darknet_search import MixedOperation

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

class ResNet_complex_nas(nn.Module):

    def __init__(self, num_classes=100, ):
        super().__init__()

        lookup_table = LookUpTable()
        self.in_channels = int(64) #经过第一个初始卷积层后，传给nas结构的特征图的通道数

        self.conv1 = nn.Sequential(
            ComplexConv_first(999, self.in_channels, kernel_size=3, padding=1, bias=False),
            # nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),#这里999代表当前输入的参数的值不影响运行，只是占位防报错
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU(inplace=True)
        )
        self.conv2_x = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(0,2)
        ])

        self.conv3_x = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(2,4)
        ])

        self.conv4_x = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(4,6)
        ])

        self.conv5_x = nn.ModuleList([MixedOperation(
            lookup_table.layers_parameters[layer_id],# 列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
            lookup_table.lookup_table_operations,# self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
            lookup_table.lookup_table_latency[layer_id],  # 记录当前layer_id层的各block的推理时间消耗
            lookup_table.flops_table[layer_id],  # 记录当前layer_id层的各block的推理计算量
            lookup_table.param_table[layer_id],  # 记录当前layer_id层的各block的参数量
            layer_id,
            ) for layer_id in range(6,8)
        ])
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(int(512), num_classes)

        # 更换新的MixedOperation _with_flops_param函数之后配套backbone的forward函数
    from torch.autograd import Variable
    def forward(self, x, latency_to_accumulate=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda(),
                flops_to_accumulate=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda(),
                param_to_accumulate=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda(),
                b_accumulate_flops=Variable(torch.Tensor([[0.0]]), requires_grad=True).cuda()):
        x = self.conv1(x)
        for mixed_op in self.conv2_x:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        for mixed_op in self.conv3_x:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)
        for mixed_op in self.conv4_x:
            x, latency_to_accumulate, flops_to_accumulate, param_to_accumulate, b_accumulate_flops = mixed_op(x,
                                                                                                              latency_to_accumulate,
                                                                                                              flops_to_accumulate,
                                                                                                              param_to_accumulate,
                                                                                                              b_accumulate_flops)

        for mixed_op in self.conv5_x:
            x,latency_to_accumulate,flops_to_accumulate,param_to_accumulate,b_accumulate_flops = mixed_op(x,
                                                                                                          latency_to_accumulate,
                                                                                                          flops_to_accumulate,
                                                                                                          param_to_accumulate,
                                                                                                          b_accumulate_flops)
        output = self.avg_pool(x)
        output = output.view(output.size(0), -1)
        output = self.fc(output)

        return output

def resnet18_complex_nas():
    '''
    return a resnet18 complex nas supernetwork
    '''
    return ResNet_complex_nas()