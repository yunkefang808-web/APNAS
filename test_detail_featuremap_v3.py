#test.py
#!/usr/bin/env python3

""" test neuron network performace
print top1 and top5 err on test dataset
of a model

author baiyu
"""

import argparse

from matplotlib import pyplot as plt

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from conf import settings
from utils import get_network, get_test_dataloader
import modify_tool
from PIL import Image
import numpy as np
import cv2
import torchvision
import random
import torchvision.models._utils as _utils


# 定义函数，随机从0-end的一个序列中抽取size个不同的数
def random_num(size, end):
    range_ls = [i for i in range(end)]
    num_ls = []
    for i in range(size):
        num = random.choice(range_ls)
        range_ls.remove(num)
        num_ls.append(num)
    return num_ls

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-net', type=str, default='mobilenetv2_mix_search_net')#required=True, help='net type')
    parser.add_argument('-weights', type=str, default="checkpoint/mobilenetv2_mix_search_net/Monday_05_February_2024_12h_37m_37s/mobilenetv2_mix_search_net-189-best.pth")#required=True, help='the weights file you want to test')
    parser.add_argument('-image_path', type=str,default="image_samples/")#存放图片的地址文件夹 #"data/samples/"
    parser.add_argument('-image_name', type=str, default="HB19882_combination.jpg") #幅度相位拼接图
    parser.add_argument('-gpu', action='store_true', default=True, help='use gpu or not')
    parser.add_argument('-b', type=int, default=16, help='batch size for dataloader')
    #parser.add_argument('-data_path', type=str, default='./data/MSTAR_complex')
    parser.add_argument('-num_works', type=int, default=8)
    args = parser.parse_args()
    stage1_hook = '1'

    net = get_network(args) #这里注意在之前的网络设置中，默认目标种类为100，后面如果修改成10的话再导入之前按种类数为100训练的权重会报错
    net.load_state_dict(torch.load(args.weights))#这里注意在之前的网络设置中，默认目标种类为100，后面如果修改成10的话再导入之前按种类数为100训练的权重会报错
    print(net)

    layer_outputs = []
    def hook(module,input,output):
        layer_outputs.append(output)
    #net.phase.register_forward_hook(hook)
    #net.pre.register_forward_hook(hook)
    #net.stage1.register_forward_hook(hook) #stage1和stage2_1效果差不多
    #net.stage2_1.register_forward_hook(hook) #stage2_1效果不错
    #net.stage7.register_forward_hook(hook) #stage7中心较模糊
    #net.se_S1.register_forward_hook(hook)
    #net.conv1.register_forward_hook(hook) #conv1较stage7相比更为集中

    if stage1_hook:
        net.stage1.register_forward_hook(hook)
        position = '-stage1-'
    else:
        net.conv1.register_forward_hook(hook)
        position = '-conv1-'

    data_transform = {
        "train": transforms.Compose([#transforms.RandomResizedCrop(128),
                                     transforms.Resize((128, 128)),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.RandomRotation(15),
                                     transforms.ToTensor(),
                                     ]),
        "val": transforms.Compose([transforms.Resize((128,128)),
                                   transforms.ToTensor(),
                                   ])}


    image = Image.open(args.image_path + args.image_name)
    input_tensor = data_transform["val"](image) #将图片转换为tensor类型
    input_batch = input_tensor.unsqueeze(0).to('cuda:0') #为输入的图片tensor添加一个batch维度

    net.eval()
    with torch.no_grad():
        output = net(input_batch)

    v = layer_outputs[0]

    # 取消Tensor的梯度并转成三维tensor，否则无法绘图
    v = v.cpu().data.squeeze(0)

    print(v.shape)

    # 随机选取15个通道的特征图
    channel_num = random_num(15, v.shape[0]) #第一个参数表示抽取通道的个数25
    plt.figure(figsize=(10, 10))
    for index, channel in enumerate(channel_num):
        ax = plt.subplot(3, 6, index + 1, )
        plt.axis('off')  # 图片不显示坐标轴
        plt.imshow(v[channel, :, :],) #这里加上cmap="gray"，就得到了灰度图形式，不加就是正常的形式
    #plt.savefig("feature.jpg", dpi=300) #保存图片
    plt.savefig(args.image_path + args.image_name[:-4] + position + '-feature.jpg', dpi=300)  # 保存图片
    plt.show()

    # #生成热力图
    # heatmap_value = layer_outputs[0]
    # heatmap = torch.sum(heatmap_value,dim=1)
    # max_value = torch.max(heatmap)
    # min_value = torch.min(heatmap)
    # #heatmap = (heatmap - min_value) / (max_value - min_value) * 255
    # heatmap = (max_value - heatmap) / (max_value - min_value) * 255
    # #heatmap = (max_value - min_value) / (heatmap - min_value)  * 255
    #
    # heatmap = heatmap.cpu().numpy().astype(np.uint8).transpose(1, 2, 0)  # 提取热力图
    # heatmap = cv2.resize(heatmap, (128, 128), interpolation=cv2.INTER_LINEAR)  # 还原尺寸
    #
    # # 将矩阵转换为image类
    # heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    # heatimg = Image.fromarray(heatmap)
    # plt.imshow(heatimg)
    # plt.show()




