import torch
from utils import get_network
import argparse

#ckpt_file = "checkpoint/resnet18_complex_nas/Friday_19_January_2024_20h_45m_10s/resnet18_complex_nas-10-regular.pth"
ckpt_file = "checkpoint/mobilenetv2_modify_mix_nas/Sunday_04_February_2024_23h_51m_49s/mobilenetv2_modify_mix_nas-136-best.pth"

parser = argparse.ArgumentParser()
parser.add_argument('-net', default='resnet18_complex_nas',type=str, help='net type')
parser.add_argument('-gpu', action='store_true', default=False, help='use gpu or not')
parser.add_argument('-b', type=int, default=4, help='batch size for dataloader')  # 128
parser.add_argument('-warm', type=int, default=1, help='warm up training phase')
parser.add_argument('-lr', type=float, default=0.001, help='initial learning rate')  # 0.00001
parser.add_argument('-resume', action='store_true', default=False, help='resume training')
parser.add_argument('-data_path', type=str, default='./data/MSTAR')
parser.add_argument('-num_works', type=int, default=44)
parser.add_argument('-epochs', type=int, default=400)
parser.add_argument('-lrf', type=float, default=0.1)
# parser.add_argument('-MSTAR_type', type=str,
#                     help='to choose the MSTAR train data type --> "amplitude" or "combination"')
args = parser.parse_args()
#args.net = 'resnet18_complex_nas'
args.net = 'mobilenetv2_modify_mix_nas'

ckpt = torch.load(ckpt_file)
# model = get_network(args)
# model.load_state_dict(ckpt)
# model = torch.nn.DataParallel(model)

# for name,parameters in model.named_parameters():
#     if "thetas" in name: #筛选，只看各模块中thetas这一参数信息
#         #print(name, ':', parameters.size())#打印参数名称和具体数值（tensor格式）内容的尺寸
#         print(name,':',parameters) #打印参数名称和具体数值（tensor格式）内容
#         #print(parameters.detach().cpu().numpy())#这是只提取parameters中的tensor数据而不要说明文字部分，并将提取的tensor数据复制到cpu上、再转化成numpy格式并打印

for name in ckpt.keys():
    if "thetas" in name: #筛选，只看各模块中thetas这一参数信息
        print("参数{} 的对应值为: {}".format(name,ckpt[name]))
