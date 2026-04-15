# train.py
#!/usr/bin/env	python3

""" train network using pytorch

author baiyu
train_mydata.py是在原训练脚本train.py的基础上加入了对自己数据集训练的功能
本训练脚步在train_mydata.py的基础上加入针对NAS超网络的训练设计
"""

import os
import sys
import argparse
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from conf import settings
from utils import get_network, get_training_dataloader, get_test_dataloader, WarmUpLR, \
    most_recent_folder, most_recent_weights, last_epoch, best_acc_weights
import modify_tool
import math
from thop import profile, clever_format

def train(epoch):

    start = time.time()
    net.train()
    for batch_index, (images, labels) in enumerate(mydata_training_dataloader):

        if args.gpu:
            labels = labels.cuda()
            images = images.cuda()

        optimizer.zero_grad()
        outputs = net(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        n_iter = (epoch - 1) * len(mydata_training_dataloader) + batch_index + 1

        last_layer = list(net.children())[-1]
        for name, para in last_layer.named_parameters():
            if 'weight' in name:
                writer.add_scalar('LastLayerGradients/grad_norm2_weights', para.grad.norm(), n_iter)
            if 'bias' in name:
                writer.add_scalar('LastLayerGradients/grad_norm2_bias', para.grad.norm(), n_iter)

        if (batch_index * args.b + len(images)) % 150 == 0:
            print('Training Epoch: {epoch} [{trained_samples}/{total_samples}]\tLoss: {:0.4f}\tLR: {:0.6f}'.format(
                loss.item(),
                optimizer.param_groups[0]['lr'],
                epoch=epoch,
                trained_samples=batch_index * args.b + len(images),
                total_samples=len(mydata_training_dataloader.dataset)
            ))
            with open(os.path.join(settings.LOG_DIR, args.net, settings.TIME_NOW) + '.txt', 'a') as result_log:
                result_log.write('Training Epoch: {epoch} [{trained_samples}/{total_samples}]\tLoss: {:0.4f}\tLR: {:0.6f}\n'.format(
                                loss.item(),
                                optimizer.param_groups[0]['lr'],
                                epoch=epoch,
                                trained_samples=batch_index * args.b + len(images),
                                total_samples=len(mydata_training_dataloader.dataset)
                            ))

        #update training loss for each iteration
        writer.add_scalar('Train/loss', loss.item(), n_iter)

        if epoch <= args.warm:
            warmup_scheduler.step()

    for name, param in net.named_parameters():
        layer, attr = os.path.splitext(name)
        attr = attr[1:]
        writer.add_histogram("{}/{}".format(layer, attr), param, epoch)

    finish = time.time()

    print('epoch {} training time consumed: {:.2f}s'.format(epoch, finish - start))

@torch.no_grad()
def eval_training(epoch=0, tb=True):

    start = time.time()
    net.eval()

    test_loss = 0.0 # cost function error
    correct = 0.0

    for (images, labels) in mydata_val_dataloader:

        if args.gpu:
            images = images.cuda()
            labels = labels.cuda()

        outputs = net(images)
        loss = loss_function(outputs, labels)

        test_loss += loss.item()
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum()

    finish = time.time()
    # if args.gpu:
    #     print('GPU INFO.....')
    #     print(torch.cuda.memory_summary(), end='')
    print('Evaluating Network.....')
    print('Test set: Epoch: {}, Average loss: {:.4f}, Accuracy: {:.4f}, Time consumed:{:.2f}s'.format(
        epoch,
        test_loss / len(val_info[1]),#2347,#len(mydata_val_dataloader),
        correct.float() / len(val_info[1]),# len(mydata_val_dataloader),
        finish - start
    ))
    print()
    with open(os.path.join(settings.LOG_DIR, args.net, settings.TIME_NOW) + '.txt', 'a') as result_log:
        result_log.write('Test set: Epoch: {}, Average loss: {:.4f}, Accuracy: {:.4f}, Time consumed:{:.2f}s\n'.format(
        epoch,
        test_loss / len(val_info[1]),#2347,#len(mydata_val_dataloader),
        correct.float() / len(val_info[1]),# len(mydata_val_dataloader),
        finish - start
    ))

    #add informations to tensorboard
    if tb:
        writer.add_scalar('Test/Average loss', test_loss / len(mydata_val_dataloader.dataset), epoch)
        writer.add_scalar('Test/Accuracy', correct.float() / len(mydata_val_dataloader.dataset), epoch)

    return correct.float() / len(mydata_val_dataloader.dataset)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-net', type=str, required=True, help='net type')
    parser.add_argument('-gpu', action='store_true', default=False, help='use gpu or not')
    parser.add_argument('-b', type=int, default=16, help='batch size for dataloader')#128
    parser.add_argument('-warm', type=int, default=1, help='warm up training phase')
    parser.add_argument('-lr', type=float, default=0.001, help='initial learning rate')#0.00001
    parser.add_argument('-resume', action='store_true', default=False, help='resume training')
    parser.add_argument('-data_path', type=str, default='./data/MSTAR')
    parser.add_argument('-num_works', type=int, default=44)
    parser.add_argument('-epochs', type=int, default=400)
    parser.add_argument('-lrf', type=float, default=0.1)
    parser.add_argument('-MSTAR_type', type=str, help='to choose the MSTAR train data type --> "amplitude" or "combination"')
    args = parser.parse_args()

    net = get_network(args)
    #torch.backends.cudnn.enabled = False #在训练幅度和相位结合的图像时使用这条命令，但会使gpu失去加速训练的效果
    #因为windows版本的cudnn实现有问题，导致了本代码在训练幅度和相位结合的图像时出现了严重的显存内存不足问题，所以使用该命令
    #torch.backends.cudnn.benchmark = True

    #数据整理成可以导入DataLoader类声明的形式
    train_info , train_classes_info = modify_tool.read_data(root=args.data_path, mode='train',plot_image=False)
    val_info, val_classes_info = modify_tool.read_data(root=args.data_path, mode='val', plot_image=False)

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


    mydata_training_dataloader = modify_tool.get_my_training_dataloader(train_info=train_info,
                                           batch_size=args.b,
                                           num_works=args.num_works,
                                           transform_way=data_transform["train"],
                                           shuffle=True)
    mydata_val_dataloader = modify_tool.get_my_val_dataloader(val_info=val_info,
                                      batch_size=args.b,
                                      num_works=args.num_works,
                                      transform_way=data_transform["val"],
                                      shuffle=False)


    # #data preprocessing:
    # cifar100_training_loader = get_training_dataloader(
    #     settings.CIFAR100_TRAIN_MEAN,
    #     settings.CIFAR100_TRAIN_STD,
    #     num_workers=0,#4
    #     batch_size=args.b,
    #     shuffle=True
    # )
    #
    # cifar100_test_loader = get_test_dataloader(
    #     settings.CIFAR100_TRAIN_MEAN,
    #     settings.CIFAR100_TRAIN_STD,
    #     num_workers=0,#4
    #     batch_size=args.b,
    #     shuffle=True
    # )

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.5e-4) #weight_decay=5e-4
    train_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=settings.MILESTONES, gamma=0.2) #learning rate decay
    # lf = lambda x: ((1 + math.cos(x * math.pi / args.epochs)) / 2) * (1 - args.lrf) + args.lrf  # cosine
    # train_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    iter_per_epoch = len(mydata_training_dataloader)
    warmup_scheduler = WarmUpLR(optimizer, iter_per_epoch * args.warm)

    if args.resume:
        recent_folder = most_recent_folder(os.path.join(settings.CHECKPOINT_PATH, args.net), fmt=settings.DATE_FORMAT)
        if not recent_folder:
            raise Exception('no recent folder were found')

        checkpoint_path = os.path.join(settings.CHECKPOINT_PATH, args.net, recent_folder)

    else:
        checkpoint_path = os.path.join(settings.CHECKPOINT_PATH, args.net, settings.TIME_NOW)

    #use tensorboard
    if not os.path.exists(settings.LOG_DIR):
        os.mkdir(settings.LOG_DIR)

    #since tensorboard can't overwrite old values
    #so the only way is to create a new tensorboard log
    writer = SummaryWriter(log_dir=os.path.join(
            settings.LOG_DIR, args.net, settings.TIME_NOW))
    if args.MSTAR_type == 'amplitude':
        input_tensor = torch.Tensor(1, 1, 32, 32)
        input = torch.randn(1, 1, 32, 32).to('cuda:0')
        flops,params = profile(net,inputs=(input,))
    elif args.MSTAR_type == 'combination':
    #elif args.MSTAR_type == 'combination' or args.MSTAR_type == 'combination_EOC1' or args.MSTAR_type == 'combination_EOC2_C' or args.MSTAR_type == 'combination_EOC2_V':
        input_tensor = torch.Tensor(1, 3, 32, 32) #采用输入通道为1的模型结构时，需要改成input_tensor = torch.Tensor(1, 1, 32, 32)；采用输入通道为3的模型结构时，需要改成input_tensor = torch.Tensor(1, 3, 32, 32)
        input = torch.randn(1, 3, 32, 32).to('cuda:0')
        flops,params = profile(net,inputs=(input,))
    else:
        print('you must choose the type of the MSTAR data in "args.MSTAR_type"!')
        sys.exit()
    print("the flops is {}, params is {}".format(flops,params))
    if args.gpu:
        input_tensor = input_tensor.cuda()
    #writer.add_graph(net, input_tensor)  #训练nas的时候注释掉这一行
    with open(os.path.join(settings.LOG_DIR, args.net, settings.TIME_NOW)+'.txt','a') as result_log:
        result_log.write('------the train begin!-----\nthe flops is {}, params is {}\n'.format(flops,params))

    #create checkpoint folder to save model
    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)
    checkpoint_path = os.path.join(checkpoint_path, '{net}-{epoch}-{type}.pth')

    best_acc = 0.0
    if args.resume:
        best_weights = best_acc_weights(os.path.join(settings.CHECKPOINT_PATH, args.net, recent_folder))
        if best_weights:
            weights_path = os.path.join(settings.CHECKPOINT_PATH, args.net, recent_folder, best_weights)
            print('found best acc weights file:{}'.format(weights_path))
            print('load best training file to test acc...')
            net.load_state_dict(torch.load(weights_path))
            best_acc = eval_training(tb=False)
            print('best acc is {:0.2f}'.format(best_acc))

        recent_weights_file = most_recent_weights(os.path.join(settings.CHECKPOINT_PATH, args.net, recent_folder))
        if not recent_weights_file:
            raise Exception('no recent weights file were found')
        weights_path = os.path.join(settings.CHECKPOINT_PATH, args.net, recent_folder, recent_weights_file)
        print('loading weights file {} to resume training.....'.format(weights_path))
        net.load_state_dict(torch.load(weights_path))

        resume_epoch = last_epoch(os.path.join(settings.CHECKPOINT_PATH, args.net, recent_folder))


    for epoch in range(1, args.epochs + 1):#settings.EPOCH + 1
        if epoch > args.warm:
            train_scheduler.step(epoch)

        if args.resume:
            if epoch <= resume_epoch:
                continue

        train(epoch)
        acc = eval_training(epoch)

        #start to save best performance model after learning rate decay to 0.01
        if epoch > settings.MILESTONES[1] and best_acc < acc:
            weights_path = checkpoint_path.format(net=args.net, epoch=epoch, type='best')
            print('saving weights file to {}'.format(weights_path))
            torch.save(net.state_dict(), weights_path)
            best_acc = acc
            with open(os.path.join(settings.LOG_DIR, args.net, settings.TIME_NOW) + '.txt', 'a') as result_log:
                result_log.write('----------The current best result is epoch{} , Accuracy: {}---------------\n'.format(epoch,acc.item(),))
            continue

        if not epoch % settings.SAVE_EPOCH:
            weights_path = checkpoint_path.format(net=args.net, epoch=epoch, type='regular')
            print('saving weights file to {}'.format(weights_path))
            torch.save(net.state_dict(), weights_path)

    writer.close()
