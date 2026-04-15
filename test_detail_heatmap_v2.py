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

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-net', type=str, default='mobilenetv2_mix_search_net')#required=True, help='net type')
    parser.add_argument('-weights', type=str, default="checkpoint/mobilenetv2_mix_search_net/Monday_05_February_2024_12h_37m_37s/mobilenetv2_mix_search_net-189-best.pth")#required=True, help='the weights file you want to test')
    #SOC-C_P_N-0.9971-10: "mobilenetv2_mix_search_net" : checkpoint/mobilenetv2_mix_search_net/Monday_05_February_2024_12h_37m_37s/mobilenetv2_mix_search_net-189-best.pth
    #EOC-C_P-0.9957-10:"mobilenetv2_modify_mix_3" : checkpoint/mobilenetv2_modify_mix_3/Friday_23_February_2024_02h_19m_25s/mobilenetv2_modify_mix_3-183-best.pth
    #EOC-C_P_N-0.9957-4: "mobilenetv2_mix_search_net": "checkpoint/mobilenetv2_mix_search_net/Friday_23_February_2024_10h_50m_22s/mobilenetv2_mix_search_net-145-best.pth"
    #Fine grained-C_P_N-0.9781-8 :"mobilenetv2_mix_search_net" : checkpoint/mobilenetv2_mix_search_net/Saturday_10_February_2024_10h_11m_09s/mobilenetv2_mix_search_net-229-best.pth
    parser.add_argument('-image_path', type=str,default="image_samples/")#存放图片的地址文件夹
    parser.add_argument('-image_name', type=str, default="HB19400_combination.jpg") #幅度相位拼接图
    parser.add_argument('-amplitude_name', type=str, default="HB19400_amplitude.jpg") #对应SAR的幅度图
    parser.add_argument('-gpu', action='store_true', default=True, help='use gpu or not')
    parser.add_argument('-b', type=int, default=16, help='batch size for dataloader')
    parser.add_argument('-data_path', type=str, default='./data/MSTAR_complex')
    parser.add_argument('-num_works', type=int, default=8)
    parser.add_argument('-save_path', type=str, default='./image_samples/')
    args = parser.parse_args()
    phase_hook = '1'

    net = get_network(args) #这里注意在之前的网络设置中，默认目标种类为100，后面如果修改成10的话再导入之前按种类数为100训练的权重会报错

    layer_outputs = []
    def hook(module,input,output):
        layer_outputs.append(output)
    #net.phase.register_forward_hook(hook)
    #net.se_S1.register_forward_hook(hook)
    #net.conv1.register_forward_hook(hook) #效果不错，热力图基本集中在中心

    if phase_hook:
        net.phase.register_forward_hook(hook)
        position = '-phase-'
    else:
        net.conv1.register_forward_hook(hook)
        position = '-conv1-'

    # cifar100_test_loader = get_test_dataloader(
    #     settings.CIFAR100_TRAIN_MEAN,
    #     settings.CIFAR100_TRAIN_STD,
    #     #settings.CIFAR100_PATH,
    #     num_workers=4,
    #     batch_size=args.b,
    # )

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
    # val_info, val_classes_info = modify_tool.read_data(root=args.data_path, mode='val', plot_image=False)
    # mydata_val_dataloader = modify_tool.get_my_val_dataloader(val_info=val_info,
    #                                   batch_size=args.b,
    #                                   num_works=args.num_works,
    #                                   transform_way=data_transform["val"],
    #                                   shuffle=False)
    #
    # val_images_path, val_images_label = val_info
    # val_classes_name, val_classes_num = val_classes_info

    image = Image.open(args.image_path + args.image_name) #这里读取的是幅值相位结合图
    image_amplitude = Image.open(args.image_path + args.amplitude_name) #这里读取的是上面幅值相位结合图对应的幅度图，用于和热力图组合
    input_tensor = data_transform["val"](image) #将图片转换为tensor类型
    input_batch = input_tensor.unsqueeze(0).to('cuda:0') #为输入的图片tensor添加一个batch维度

    net.load_state_dict(torch.load(args.weights))#这里注意在之前的网络设置中，默认目标种类为10，后面如果修改成4,8等其他数的话再导入之前按种类数为10训练的权重会报错
    print(net)
    net.eval()
    with torch.no_grad():
        output = net(input_batch)

    #生成热力图
    heatmap_value = layer_outputs[0]
    print(heatmap_value.size())
    heatmap = torch.sum(heatmap_value,dim=1)
    max_value = torch.max(heatmap)
    min_value = torch.min(heatmap)
    #heatmap = (heatmap - min_value) / (max_value - min_value) * 255
    heatmap = (max_value - heatmap) / (max_value - min_value) * 255
    #heatmap = (max_value - min_value) / (heatmap - min_value)  * 255

    heatmap = heatmap.cpu().numpy().astype(np.uint8).transpose(1, 2, 0)  # 提取热力图
    heatmap = cv2.resize(heatmap, (128, 128), interpolation=cv2.INTER_LINEAR)  # 还原尺寸

    # 将矩阵转换为image类
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatimg = Image.fromarray(heatmap)
    plt.axis('off') #图片不显示坐标轴
    plt.imshow(heatimg)
    plt.savefig(args.image_path + args.image_name[:-4] + position +'heatmap_only' + '.png', format='png')
    plt.show()

    # 将热力图叠加到原图上
    image = image_amplitude #这里将image换为sar幅度图，用来核heatmap叠加显示
    org_size = image.size
    heatimg = heatimg.resize(org_size)  # 将热力图变回输入图像的尺寸
    plt.axis('off')
    plt.imshow(image)
    plt.imshow(heatimg, alpha=0.5)  # alpha为热力图的透明度

    # 显示叠加后的图形
    plt.savefig(args.image_path + args.image_name[:-4] + position + 'heatmap_overlay' + '.png', format='png')
    plt.show()



