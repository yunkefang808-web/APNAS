'''
本脚本文件主要对分类神经网络使用的数据集处理、导入训练时需要的函数、类进行设计定义
'''
import os
import json
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch.utils.data import Dataset

def read_data(root,mode,plot_image = False):
    '''该函数输入要导入训练的文件夹地址，返回图片地址列表、图像标签值列表、类别名称列表
    参数：
    root(string)：要处理的数据的文件夹地址，例如："/home/w180662/my_project/my_github/data_set/flower_data/flower_photos"
    mode(string)：当前处理的数据批次是训练集合还是测试集，"train"或者"val"
    plot_image(bool): 是否绘制当前输入数据的统计柱状图

    '''
    if mode == "train":
        root = os.path.join(root, 'train')
    elif mode == "val":
        root = os.path.join(root,'val')
    else:
        raise Exception('请指定输入数据是“train”还是“val”！')

    assert os.path.exists(root), "dataset root: {} does not exist.".format(root)

    # 遍历文件夹，一个文件夹对应一个类别
    class_names = [cla for cla in os.listdir(root) if os.path.isdir(os.path.join(root, cla))] #os.listdir() 方法用于返回指定的文件夹包含的文件或文件夹的名字的列表。
    # 排序，保证各平台顺序一致
    class_names.sort()
    # 生成类别名称以及对应的数字索引
    class_indices = dict((k, v) for v, k in enumerate(class_names))
    json_str = json.dumps(dict((val, key) for key, val in class_indices.items()), indent=4)
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json_str)

    images_path = []  # 存储训练集/验证集的所有图片路径
    images_label = []  # 存储训练集/验证集图片对应索引信息
    every_class_num = []  # 存储每个类别的样本总数
    supported = [".jpg", ".JPG", ".png", ".PNG"]  # 支持的文件后缀类型

    # 遍历每个文件夹下的文件
    for cla in class_names:
        cla_path = os.path.join(root, cla)
        # 遍历获取supported支持的所有文件路径
        images = [os.path.join(root, cla, i) for i in os.listdir(cla_path)
                  if os.path.splitext(i)[-1] in supported]
        # 排序，保证各平台顺序一致
        images.sort()
        # 获取该类别对应的索引值
        image_class = class_indices[cla]
        # 记录该类别的样本数量
        every_class_num.append(len(images))
        #开始将图片地址和对应标签分别保存在对应的列表中
        for img_path in images:
            images_path.append(img_path)
            images_label.append(image_class)

    print("{} images were found in the {} dataset.".format(sum(every_class_num),mode))
    assert len(images_path) > 0, "number of {} images must greater than 0.".format(mode)

    if plot_image:
        # 绘制每种类别个数柱状图
        plt.bar(range(len(class_names)), every_class_num, align='center')
        # 将横坐标0,1,2,3,4替换为相应的类别名称
        plt.xticks(range(len(class_names)), class_names)
        # 在柱状图上添加数值标签
        for i, v in enumerate(every_class_num):
            plt.text(x=i, y=v + 5, s=str(v), ha='center')
        # 设置x坐标
        plt.xlabel('image class')
        # 设置y坐标
        plt.ylabel('number of images')
        # 设置柱状图的标题
        plt.title('flower class distribution')
        plt.show()

    return [images_path, images_label], [class_names, every_class_num]#len(class_names)

class MyDataSet(Dataset):
    '''
    专门处理自己的数据集的类MyDataSet（实现迭代返回数据）
    '''

    def __init__(self, images_path: list, images_class: list, transform=None):
        '''
        :param images_path:图片地址列表
        :param images_class:图像标签值列表
        :param transform:数据的预处理定义（类transforms.Compose的实例）
        '''
        self.images_path = images_path
        self.images_class = images_class
        self.transform = transform

    def __len__(self):
        return len(self.images_path)

    def __getitem__(self, item):
        img = Image.open(self.images_path[item])
        # RGB为彩色图片，L为灰度图片(这里如果不注释掉训练灰度图时会报错)
        # if img.mode != 'RGB':
        #     #raise ValueError("image: {} isn't RGB mode.".format(self.images_path[item]))
        #     # print("-------------------------------------\n")
        #     # print(img.mode)
        #     img = img.convert('L')
        label = self.images_class[item]

        if self.transform is not None:
            img = self.transform(img)

        return img, label

    @staticmethod
    def collate_fn(batch):
        # 官方实现的default_collate可以参考
        # https://github.com/pytorch/pytorch/blob/67b7e751e6b5931a9f45274653f4f653a4e6cdf6/torch/utils/data/_utils/collate.py
        images, labels = tuple(zip(*batch))

        images = torch.stack(images, dim=0)
        labels = torch.as_tensor(labels)
        return images, labels

def get_my_training_dataloader(train_info,batch_size=16, num_works=0, transform_way=None,shuffle=True):
    train_images_path, train_images_label = train_info
    # 实例化训练数据集
    train_data_set = MyDataSet(images_path=train_images_path,
                               images_class=train_images_label,
                               transform=transform_way)
    train_loader = torch.utils.data.DataLoader(train_data_set,
                                               batch_size=batch_size,
                                               shuffle=shuffle,
                                               pin_memory=True,
                                               num_workers=num_works,
                                               collate_fn=train_data_set.collate_fn)

    return train_loader

def get_my_val_dataloader(val_info,batch_size=16, num_works=0, transform_way=None,shuffle=False):
    val_images_path, val_images_label = val_info
    # 实例化验证数据集
    val_data_set = MyDataSet(images_path=val_images_path,
                               images_class=val_images_label,
                               transform=transform_way)
    val_loader = torch.utils.data.DataLoader(val_data_set,
                                             batch_size=batch_size,
                                             shuffle=shuffle,
                                             pin_memory=True,
                                             num_workers=num_works,
                                             collate_fn=val_data_set.collate_fn)
    return val_loader