#test.py
#!/usr/bin/env python3

""" test neuron network performace
print top1 and top5 err on test dataset
of a model

author baiyu
"""

import argparse

# import matplotlib
# #matplotlib.use('Qt5Agg')
# from matplotlib import pyplot as plt


import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from conf import settings
from utils import get_network, get_test_dataloader
import modify_tool
import numpy as np
from sklearn.metrics import confusion_matrix #针对真实标签和检测结果绘制混淆矩阵图

import matplotlib
from matplotlib import pyplot as plt



if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-net', type=str, default='mobilenetv2_mix_search_net')#required=True, help='net type')
    parser.add_argument('-weights', type=str, default="checkpoint/mobilenetv2_mix_search_net/Saturday_10_February_2024_10h_11m_09s/mobilenetv2_mix_search_net-229-best.pth")#required=True, help='the weights file you want to test')
    #SOC-C_P_N-0.9971-10: "mobilenetv2_mix_search_net" : checkpoint/mobilenetv2_mix_search_net/Monday_05_February_2024_12h_37m_37s/mobilenetv2_mix_search_net-189-best.pth
    #EOC-C_P-0.9957-10:"mobilenetv2_modify_mix_3" : checkpoint/mobilenetv2_modify_mix_3/Friday_23_February_2024_02h_19m_25s/mobilenetv2_modify_mix_3-183-best.pth
    #EOC-C_P_N-0.9957-4: "mobilenetv2_mix_search_net": "checkpoint/mobilenetv2_mix_search_net/Friday_23_February_2024_10h_50m_22s/mobilenetv2_mix_search_net-145-best.pth"
    #Fine grained-C_P_N-0.9781-8 :"mobilenetv2_mix_search_net" : checkpoint/mobilenetv2_mix_search_net/Saturday_10_February_2024_10h_11m_09s/mobilenetv2_mix_search_net-229-best.pth
    parser.add_argument('-gpu', action='store_true', default=True, help='use gpu or not')
    parser.add_argument('-b', type=int, default=16, help='batch size for dataloader')
    parser.add_argument('-data_path', type=str, default='./data/MSTAR_T72_complex')#MSTAR_complex #MSTAR_EOC1_complex #MSTAR_T72_complex
    parser.add_argument('-num_works', type=int, default=8)
    parser.add_argument('-save_path', type=str, default='./image_samples/')
    args = parser.parse_args()

    net = get_network(args) #这里注意在之前的网络设置中，默认目标种类为10，后面如果修改成4,8等其他数的话再导入之前按种类数为10训练的权重会报错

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
    val_info, val_classes_info = modify_tool.read_data(root=args.data_path, mode='val', plot_image=False)
    mydata_val_dataloader = modify_tool.get_my_val_dataloader(val_info=val_info,
                                      batch_size=args.b,
                                      num_works=args.num_works,
                                      transform_way=data_transform["val"],
                                      shuffle=False)

    val_images_path, val_images_label = val_info
    val_classes_name, val_classes_num = val_classes_info

    net.load_state_dict(torch.load(args.weights))#这里注意在之前的网络设置中，默认目标种类为100，后面如果修改成10的话再导入之前按种类数为100训练的权重会报错
    print(net)
    net.eval()

    correct_1 = 0.0
    correct_5 = 0.0
    total = 0

    label_true = []
    net_pred = []
    with torch.no_grad():
        for n_iter, (image, label) in enumerate(mydata_val_dataloader):
            print("iteration: {}\ttotal {} iterations".format(n_iter + 1, len(mydata_val_dataloader)))
            label_true.extend(label.tolist())
            if args.gpu:
                image = image.cuda()
                label = label.cuda()
                # print('GPU INFO.....')
                # print(torch.cuda.memory_summary(), end='')


            output = net(image)
            _, pred = output.topk(4, 1, largest=True, sorted=True)#output.topk(5, 1, largest=True, sorted=True)
            net_pred.extend(pred[:,0].tolist())


            label = label.view(label.size(0), -1).expand_as(pred)


            correct = pred.eq(label).float()

            #compute top 5
            correct_5 += correct[:, :5].sum()

            #compute top1
            correct_1 += correct[:, :1].sum()

    #correct_total = net_pred.eq(label_true).float()
    # if args.gpu:
    #     print('GPU INFO.....')
    #     print(torch.cuda.memory_summary(), end='')

    print()
    print("Top 1 正确率: ", correct_1 / len(val_images_label))
    print("Top 5 正确率", correct_5 / len(val_images_label))
    print("Parameter numbers: {}".format(sum(p.numel() for p in net.parameters())))



cm = confusion_matrix(label_true, net_pred, labels=None, sample_weight=None)
print(cm) #打印混淆矩阵信息

#下面内容为根据混淆矩阵信息绘制混淆矩阵图

FP = sum(cm.sum(axis=0)) - sum(np.diag(cm)) #假正样本数
FN = sum(cm.sum(axis=1)) - sum(np.diag(cm)) #假负样本数
TP = sum(np.diag(cm)) #真正样本数
TN = sum(cm.sum().flatten()) - (FP + FN + TP) #真负样本数
SUM = TP+FP
PRECISION = TP / (TP+FP)  # 查准率，又名准确率
RECALL = TP / (TP+FN)  # 查全率，又名召回率

def plot_confusion_matrix(cm, savename, classes=val_classes_name,title='Confusion Matrix'): #绘制混淆矩阵
    plt.figure(figsize=(12, 8), dpi=100)
    np.set_printoptions(precision=2)
    # 在混淆矩阵中每格的概率值
    ind_array = np.arange(len(classes)+1)
    x, y = np.meshgrid(ind_array, ind_array)#生成坐标矩阵
    diags = np.diag(cm)#对角TP值
    TP_FNs, TP_FPs = [], []
    for x_val, y_val in zip(x.flatten(), y.flatten()):#并行遍历
        max_index = len(classes)
        if x_val != max_index and y_val != max_index:#绘制混淆矩阵各格数值
            c = cm[y_val][x_val]
            plt.text(x_val, y_val, c, color='black', fontsize=15, va='center', ha='center')
        elif x_val == max_index and y_val != max_index:#绘制最右列即各数据类别的查全率
            TP = diags[y_val]
            TP_FN = cm.sum(axis=1)[y_val]
            recall = TP / (TP_FN)
            if recall != 0.0 and recall > 0.01:
                recall = str('%.2f'%(recall*100,))
            elif recall == 0.0:
                recall = '0'
            TP_FNs.append(TP_FN)
            plt.text(x_val, y_val, str(TP_FN)+'\n'+ ' ' +str(recall)+'%' + ' ' , color='black', va='center', ha='center')
        elif x_val != max_index and y_val == max_index:#绘制最下行即各数据类别的查准率
            TP = diags[x_val]
            TP_FP = cm.sum(axis=0)[x_val]
            precision = TP / (TP_FP)
            if precision != 0.0 and precision > 0.01:
                precision = str('%.2f'%(precision*100,))+'%'
            elif precision == 0.0:
                precision = '0'
            TP_FPs.append(TP_FP)
            plt.text(x_val, y_val, str(TP_FP)+'\n'+ ' ' + str(precision) + ' ' , color='black', va='center', ha='center')
    cm = np.insert(cm,max_index,TP_FNs,1)
    cm = np.insert(cm,max_index,np.append(TP_FPs,SUM),0)
    plt.text(max_index, max_index, str(SUM)+'\n'+str('%.2f'%(PRECISION*100,))+'%', color='red', va='center', ha='center') #在混淆矩阵右下角的数值信息
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues,aspect='auto') #cmap=plt.cm.Blues #cmap这里是matplotlib库中的色彩映射函数，例如BuPu\OrRd\Oranges
    plt.title(title)
    plt.colorbar()
    xlocations = np.array(range(len(classes)))
    plt.xticks(xlocations, classes,rotation=45)#rotation=90)
    plt.yticks(xlocations, classes)
    plt.ylabel('actual label')
    plt.xlabel('predict label')
    # offset the tick
    tick_marks = np.array(range(len(classes))) + 0.5 #+ 0.5
    plt.gca().set_xticks(tick_marks, minor=True)
    plt.gca().set_yticks(tick_marks, minor=True)
    plt.gca().xaxis.set_ticks_position('none')
    plt.gca().yaxis.set_ticks_position('none')
    plt.grid(True, which='minor', linestyle='-')
    #plt.gcf().subplots_adjust(bottom=0.15)
    # show confusion matrix
    plt.savefig(savename, format='png')

    plt.show()

plot_confusion_matrix(cm, args.save_path + 'cm_'+ args.net + ' in Fine-grained' +'.png', title='confusion matrix of ' + 'APNas in' + ' Fine-grained')