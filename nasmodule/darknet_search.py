import torch
from torch import nn
from collections import OrderedDict
from .fbnet_builder_v1 import ConvBNRelu, Flatten
from .lookup_table_builder_resnet import LookUpTable
import numpy as np

#MixedOperation_with_backbone_flops
class MixedOperation(nn.Module):

    # Arguments:
    # proposed_operations is a dictionary {operation_name : op_constructor}
    # latency is a dictionary {operation_name : latency}
    def __init__(self, layer_parameters, proposed_operations, latency, flops, param,layer_id):
        '''
        layer_parameters是一个元组，这个元组储存了一个小层输入输出图像的信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
        proposed_operations以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
        latency是一个从双重字典中提取出来的字典，储存了一个小层下所有待选操作情况（即这个操作对应不同的输入输出图像尺寸要求的情况）下的运行时间信息（这里时间单位为微秒）
        flop与param也与latency相似，储存了一个小层下所有待选操作对应的运算量flops和参数量param
        '''
        super(MixedOperation, self).__init__()
        ops_names = [op_name for op_name in proposed_operations]  # ops_names是一个列表：储存了所有待选操作的名称

        self.ops = nn.ModuleList([proposed_operations[op_name](*layer_parameters)  # self.ops储存了所有操作在这一小层的设计参数下的形式
                                  for op_name in ops_names])
        self.latency = [latency[op_name] for op_name in ops_names]  # self.latency是一个列表，储存了所有操作在这一小层的设计参数下的花费时间
        self.flops = [flops[op_name] for op_name in ops_names] #self.flops是一个列表，储存了所有操作在这一小层的设计参数下的运算量
        self.param = [param[op_name] for op_name in ops_names] #self.param是一个列表，储存了所有操作在这一小层的设计参数下的参数量
        #根据测量，在yolox的16层搜索结构中，前13层的模型实际部件flops值是单独测量时的8.17倍；后3层是2.04倍，故根据此来调整超网搜索时的主干各层flops累加计算结果
        if layer_id < 13:
            self.flops_coefficient = 8.17
        else:
            self.flops_coefficient = 2.04

        # self.thetas 是用来和各个操作相乘并想加来规定各个操作在总和中的比重,用nn.Parameter()来将这个初始化后的self.thetas注册为可学习的参数Parameter。
        '''
        并且从pythorch对模型中参数的命名规则：pytorch模型中的最终保存下来的权重名字是在模型的_init_函数中定义的成员变量名。
        下面将self.thetas = nn.Parameter()后这一部分的参数名称就是或者包含‘thetas’
        在supernet_main_file.py代码中使用model.named_parameters()得到的模型参数名称中self.thetas这一tensor代表的模型参数的名称就是或者包含‘thetas’
        '''
        self.thetas = nn.Parameter(torch.Tensor([1.0 / len(ops_names) for i in range(len(ops_names))]))
        self.device = torch.device('cuda')

    # 下面的前向传播forward()返回两个结果：
    # output:所有操作与其对应个数的总和为1的向量元素（gumbel_softmax()函数分布返回结果）一一对应相乘再相加的结果；
    # latency_to_accumulate：本MixedOperation类的实例操作阶段对应操作所耗时长与gumbel_softmax()函数分布返回结果向量元素一一相乘得到的时长latency与一开始传入进来的前面的时长信息latency_to_accumulate相加得到的新的总时长latency_to_accumulate
    def forward(self, x, latency_to_accumulate=None, flops_to_accumulate=None,param_to_accumulate=None,b_accumulate_flops=None,temperature = 1, ):
        #soft_mask_variables = nn.functional.gumbel_softmax(self.thetas, temperature)
        soft_mask_variables = nn.functional.softmax(self.thetas)
        output = sum(m * op(x) for m, op in zip(soft_mask_variables, self.ops))
        latency = sum(m * lat for m, lat in zip(soft_mask_variables, self.latency))
        latency_to_accumulate = latency_to_accumulate + latency
        flops = sum(m * lat for m, lat in zip(soft_mask_variables, self.flops))
        flops_to_accumulate.to(self.device)
        flops_to_accumulate = flops_to_accumulate + flops
        param = sum(m * lat for m, lat in zip(soft_mask_variables, self.param))
        param_to_accumulate = param_to_accumulate + param
        b_accumulate_flops = self.backbone_flops(b_accumulate_flops,soft_mask_variables)

        return output,latency_to_accumulate,flops_to_accumulate,param_to_accumulate,b_accumulate_flops
    def backbone_flops(self,b_accumulate_flops,soft_mask_variables):
        #该函数接收上一层传递来的累计的backbone_flops并与该层当前序号最大的计算模块的flops值相加得到新的backbone_flops
        op_id = np.argmax(soft_mask_variables.detach().cpu().numpy())
        b_flops = self.flops[op_id]
        b_accumulate_flops = b_accumulate_flops + b_flops * self.flops_coefficient
        return b_accumulate_flops
