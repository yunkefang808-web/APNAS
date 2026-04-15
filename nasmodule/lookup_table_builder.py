import timeit
import torch
from collections import OrderedDict
import gc
from .fbnet_builder import PRIMITIVES
from .supernet_utils import *

# CANDIDATE_BLOCKS = ["skip","ir_k3","ir_k5",
#                     "ir_k3_e1","ir_k3_e3",
#                     ]
CANDIDATE_BLOCKS = ["ir_k3_e6","ir_k5_e3",
                    "ir_k5_e6","ir_k7_e6",
                    ]
# SEARCH_SPACE = OrderedDict([
#     #OrderedDict是可以声明一个按照有序插入顺序存储的有序字典。 除此之外还可根据key， val进行排序。
#     #### table 1. input shapes of 22 searched layers (considering with strides)
#     # Note: the second and third dimentions are recommended (will not be used in training) and written just for debagging
#     ("input_shape", [
#                         #第一层卷积先使用ComplexConv_first，NAS部分从第二层开始
#                         (64, 112, 112), (64, 112, 112),
#                         (64, 112, 112), (128, 56, 56),
#                         (128, 56, 56),  (256, 28, 28),
#                         (256, 28, 28),  (512, 14, 14),
#
#                      ]),
#     # table 1. filter numbers over the 22 layers
#     ("channel_size", [
#                         64, 64,
#                         128, 128,
#                         256, 256,
#                         512,512,
#
#                       ]),
#     # table 1. strides over the 22 layers
#     ("strides", [
#                  1, 1,
#                  2, 1,
#                  2, 1,
#                  2, 1,
#
#                  ])
# ])

SEARCH_SPACE = OrderedDict([ #这里是通道数乘以2倍
    #OrderedDict是可以声明一个按照有序插入顺序存储的有序字典。 除此之外还可根据key， val进行排序。
    #### table 1. input shapes of 22 searched layers (considering with strides)
    # Note: the second and third dimentions are recommended (will not be used in training) and written just for debagging
    ("input_shape", [
                        #第一层卷积先使用ComplexConv_first，NAS部分从self.stage1到self.stage7部分，self.pre和self.phase不使用NAS
                        (32, 112, 112), #self.stage1 层数：1，布距：1
                        (16, 112, 112), (24, 56, 56), #self.stage2 层数：2，布距：2
                        (24, 56, 56),  (32, 28, 28),  (32, 28, 28), #self.stage3 层数：3，布距：2
                        (32, 28, 28),  (64, 14, 14),  (64, 14, 14),  (64, 14, 14), #self.stage4 层数：4，布距：2
                        (64, 28, 28),  (96, 14, 14),  (96, 14, 14), #self.stage5 层数：3，布距：1
                        (96, 28, 28),  (160, 28, 28),  (160, 28, 28), #self.stage6 层数：3，布距：1
                        (160, 28, 28), #self.stage7 层数：1，布距：1

                     ]),
    # table 1. filter numbers over the 22 layers
    ("channel_size", [
                        16, #self.stage1 层数：1，布距：1
                        24, 24, #self.stage2 层数：2，布距：2
                        32, 32, 32, #self.stage3 层数：3，布距：2
                        64, 64, 64, 64, #self.stage4 层数：4，布距：2
                        96, 96, 96, #self.stage5 层数：3，布距：1
                        160, 160, 160,#self.stage6 层数：3，布距：1
                        320,#self.stage7 层数：1，布距：1

                      ]),
    # table 1. strides over the 22 layers
    ("strides", [
                 1, #self.stage1 层数：1，布距：1
                 2, 1, #self.stage2 层数：2，布距：2
                 2, 1, 1, #self.stage3 层数：3，布距：2
                 2, 1, 1, 1, #self.stage4 层数：4，布距：2
                 1, 1, 1, #self.stage5 层数：3，布距：1
                 1, 1, 1, # self.stage6 层数：3，布距：1
                 1, # self.stage7 层数：1，布距：1
                 ])
])

# **** to recalculate latency use command:
# l_table = LookUpTable(calulate_latency=True, path_to_file='lookup_table.txt', cnt_of_runs=50)
# results will be written to './supernet_functions/lookup_table.txt''
# **** to read latency from the another file use command:
# l_table = LookUpTable(calulate_latency=False, path_to_file='lookup_table.txt')
from ptflops import get_model_complexity_info
path_to_lookup_table = './lookup_table.txt'
flops_path_to_lookup_table = './flops_lookup_table.txt'
param_path_to_lookup_table = './param_lookup_table.txt'

class LookUpTable:
    def __init__(self, candidate_blocks=CANDIDATE_BLOCKS, search_space=SEARCH_SPACE,
                 calulate_latency=True, calulate_flops_param=True, ):
        self.cnt_layers = len(search_space["input_shape"])  # cnt是count的缩写，用作计数器。self.cnt_layers表示总共要搜索多少个小层
        # constructors for each operation
        # self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
        self.lookup_table_operations = {op_name: PRIMITIVES[op_name] for op_name in
                                        candidate_blocks}  # candidate_blocks储存了用来组合待搜索block的所有操作；PRIMITIVES是实现规定好的操作字典，包含许多操作名以及他们对应的实现代码
        # arguments for the ops constructors. one set of arguments for all 9 constructors at each layer
        # input_shapes just for convinience
        self.layers_parameters, self.layers_input_shapes = self._generate_layers_parameters(search_space)

        # lookup_table
        self.lookup_table_latency = None

        # 对候选的block计算花费时间并储存
        if calulate_latency:
            self._create_from_operations(cnt_of_runs=50, write_to_file=path_to_lookup_table)
        else:
            self._create_from_file(path_to_file=path_to_lookup_table)
        # 对候选的block计算flops和param信息
        if calulate_flops_param:
            self.flops_table, self.param_table = self._calculate_flops_param(self.lookup_table_operations,
                                                                             self.layers_parameters,
                                                                             self.layers_input_shapes)
        print("已生成LookUpTable实例")

    def _generate_layers_parameters(self, search_space):
        '''
        本函数将储存规定待搜索层（共22层）的尺寸信息的OrderedDict类型的字典search_space中的信息进行提取。返回列表layers_parameters和列表layers_input_shapes
        其中列表layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
        列表layers_input_shapes对每一小层以元组的形式储存输入图像尺寸信息input_shape:（该小层输入图像的信道大小，输入图像的高？宽？，输入图像的高？宽？）
        '''
        # layers_parameters are : C_in, C_out, expansion, stride
        layers_parameters = [(search_space["input_shape"][layer_id][0],
                              search_space["channel_size"][layer_id],
                              # expansion (set to -999) embedded into operation and will not be considered
                              # (look fbnet_building_blocks/fbnet_builder_v1.py - this is facebookresearch code
                              # and I don't want to modify it)
                              -999,
                              search_space["strides"][layer_id]
                              ) for layer_id in range(self.cnt_layers)]

        # layers_input_shapes are (C_in, input_w, input_h)
        layers_input_shapes = search_space["input_shape"]

        return layers_parameters, layers_input_shapes

    # CNT_OP_RUNS us number of times to check latency (we will take average)
    def _create_from_operations(self, cnt_of_runs, write_to_file=None):
        '''
        这个函数用来计算我们每个设定的待搜索操作的运行所需时间，cnt_of_runs表示我们运行这个操作多少次之后再取这么多次操作的平均时间来记录
        '''
        self.lookup_table_latency = self._calculate_latency(self.lookup_table_operations,
                                                            self.layers_parameters,
                                                            self.layers_input_shapes,
                                                            cnt_of_runs)
        if write_to_file is not None:
            self._write_lookup_table_to_file(write_to_file)

    def _calculate_latency(self, operations, layers_parameters, layers_input_shapes, cnt_of_runs):
        '''
        operations就是self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码
        layers_parameters就是上面定义的类函数_generate_layers_parameters()返回的列表layers_parameters，layers_parameters对每一小层以元组的形式储存对应的尺寸信息：（该小层输入图像的信道大小，该小层输出的信道大小或者可以说该小层的滤波器个数，-999或许与expansion有关，每一小层操作的stride值）
        layers_input_shapes就是上面定义的类函数_generate_layers_parameters()返回的列表layers_input_shapes，列表layers_input_shapes对每一小层以元组的形式储存输入图像尺寸信息input_shape:（该小层输入图像的信道大小，输入图像的高？宽？，输入图像的高？宽？）
        cnt_of_runs表示我们运行这个操作多少次之后再取这么多次操作的平均时间来记录
        最后该函数运行结果是返回了一个储存了每一个小层下对每个本次搜索待选的操作的对应的时间的双重字典
        '''
        LATENCY_BATCH_SIZE = 1
        latency_table_layer_by_ops = [{} for i in range(self.cnt_layers)]

        for layer_id in range(self.cnt_layers):  # 将每一个小层规定的输入和输出图像的信道数、stride等信息分别与所有待组成block的操作搭配计算时间
            for op_name in operations:  # 在每个小层上尝试每种待组成block的操作
                op = operations[op_name](*layers_parameters[layer_id])  # layer_id指定了对应小层的序号
                input_sample = torch.randn((LATENCY_BATCH_SIZE, *layers_input_shapes[
                    layer_id]))  # torch.randn()返回一个符合均值为0，方差为1的正态分布（标准正态分布）中填充随机数的张量
                # 这里input_sample是用torch.randn()随机生成的测试操作计算时间的“图片”
                globals()['op'], globals()['input_sample'] = op, input_sample
                '''
                timeit.timeit(stmt="pass", setup="pass", timer=default_timer,number=default_number, globals=None)用来计算一个函数的运行时间，参数含义如下：
                stmt：指定要执行的语句/statement,值可以是字符串形式的表达式，也可以是一个函数，或者是一个变量的形式。
                setup：这个参数可以将stmt的环境传进去。比如各种import以及参数。多个值用分号；分隔开
                timer：指定计数器函数，使用默认time.perf_counter就好
                number：指定stmt语句执行的次数，默认值为一百万次
                '''
                total_time = timeit.timeit('output = op(input_sample)', setup="gc.enable()", \
                                           globals=globals(), number=cnt_of_runs)
                # measured in micro-second
                latency_table_layer_by_ops[layer_id][
                    op_name] = total_time / cnt_of_runs / LATENCY_BATCH_SIZE * 1e6  # 这里的1e6表示10的6次方，之所以要将结果再乘上10的六次方是因为这里想将最后的时间的单位换成微秒

        return latency_table_layer_by_ops  # 这里返回了一个储存了每一个小层下对每个本次搜索待选的操作的对应的时间的双重字典

    def _write_lookup_table_to_file(self, path_to_file):
        '''该函数将计算统计得到的各block运行时间写入到路径"path_to_file"中"'''
        clear_files_in_the_list([path_to_file])  # 该函数按list_of_paths列表中记录的文件地址依次创建文件
        ops = [op_name for op_name in
               self.lookup_table_operations]  # self.lookup_table_operations这个类属性就是以字典方式储存了本次架构搜索中用来组合block的所有操作名称以及它们对因的实现代码,这里是将所有的操作名都存到ops这个列表中
        text = [op_name + " " for op_name in ops[:-1]]  # 将ops列表储存的操作名词除最后一个以外分别和空格组合并存入列表text中
        text.append(ops[-1] + "\n")  # 将ops列表储存的最后一个操作名词外加\n加入到列表text中（在后面将text内容写入文件时，\n会变成换行符号）

        for layer_id in range(self.cnt_layers):
            for op_name in ops:
                text.append(str(self.lookup_table_latency[layer_id][
                                    op_name]))  # 类属性self.lookup_table_latency是一个储存了每一个小层下对每个本次搜索待选的操作的对应的时间的双重字典
                text.append(" ")
            text[-1] = "\n"
        text = text[:-1]

        text = ''.join(text)
        '''
        join()函数语法为： 'sep'.join(seq)
        sep：分隔符。可以为空，seq：要连接的元素序列、字符串、元组、字典
        上面的语法即：以sep作为分隔符，将seq所有的元素合并成一个新的字符串
        返回值：返回一个以分隔符sep连接各个元素后生成的字符串
        '''
        add_text_to_file(text, path_to_file)  # 将text内容以追加模式写入到path_to_file所指定的文件中

    def _create_from_file(self,
                          path_to_file):  # 调用下面的_create_from_file()函数来将记录各操作延迟时间的双重字典赋值给类属性self.lookup_table_latency
        self.lookup_table_latency = self._read_lookup_table_from_file(path_to_file)

    def _read_lookup_table_from_file(self, path_to_file):  # 如果已经存在记录各操作延迟时间的txt文件，则使用该函数进行读取并以双重字典的形式返回
        latences = [line.strip('\n') for line in open(path_to_file)]
        ops_names = latences[0].split(" ")
        latences = [list(map(float, layer.split(" "))) for layer in latences[1:]]

        lookup_table_latency = [{op_name: latences[i][op_id]
                                 for op_id, op_name in enumerate(ops_names)
                                 } for i in range(self.cnt_layers)]
        return lookup_table_latency

    def _calculate_flops_param(self, operations, layers_parameters, layers_input_shapes):
        flops_table_layer_by_ops = [{} for i in range(self.cnt_layers)]
        param_table_layer_by_ops = [{} for i in range(self.cnt_layers)]
        for layer_id in range(self.cnt_layers):
            for op_name in operations:
                op = operations[op_name](*layers_parameters[layer_id])
                input_size = layers_input_shapes[layer_id]
                flops, param = get_model_complexity_info(op, input_size, as_strings=False, print_per_layer_stat=False)
                flops_table_layer_by_ops[layer_id][op_name] = flops
                param_table_layer_by_ops[layer_id][op_name] = param

        self.write_table_to_file(flops_path_to_lookup_table, flops_table_layer_by_ops)
        self.write_table_to_file(param_path_to_lookup_table, param_table_layer_by_ops)
        return flops_table_layer_by_ops, param_table_layer_by_ops

    # def write_table_to_file(self,path_to_file, table): #可以将上面计算得到的flops或param信息写入txt文件保存
    #     clear_files_in_the_list([path_to_file])
    #     ops = [op_name for op_name in self.lookup_table_operations]
    #     text = [op_name + " " for op_name in ops[:-1]]
    #     text.append(ops[-1] + "\n")
    #     for layer_id in range(self.cnt_layers):
    #         for op_name in ops:
    #             text.append(str(table[layer_id][op_name]))
    #             text.append(" ")
    #         text[-1] = "\n"
    #     text = text[:-1]
    #
    #     text = ''.join(text)
    #     add_text_to_file(text, path_to_file)
    def write_table_to_file(self, path_to_file, table):  # 可以将上面计算得到的flops或param信息写入txt文件保存
        clear_files_in_the_list([path_to_file])
        ops = [op_name for op_name in self.lookup_table_operations]
        text = [op_name.ljust(15) for op_name in ops]
        text.append("\n")
        for layer_id in range(self.cnt_layers):
            for op_name in ops:
                text.append(str(table[layer_id][op_name]).ljust(15))
            text.append("\n")
        text = text[:-1]

        text = ''.join(text)
        add_text_to_file(text, path_to_file)