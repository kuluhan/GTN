import sys
import os

import wandb
import torch
import torch.nn as nn
import torch.optim as optim
from KD.SCKD import SCKD
from KD.DKD import DKD
from KD.sftn_kd import SftnKD
from KD.standard_kd import StandardKD
from models.sftn import sftn_teacher

import argparse

from utils import load_train_dataset, load_test_dataset, init_model, eval_model, get_optimiser, get_feature_dims, get_feature_dims_SCKD, DATA_ROOT, MODEL_ROOT, train_and_test_model, RESOLUTION_DICT

parser = argparse.ArgumentParser(description='KD Training')
parser.add_argument('--teacher_path', type=str)
parser.add_argument('--student_path', type=str)
parser.add_argument('--student_config_path', type=str)
parser.add_argument('--teacher', type=str, default='resnet32', choices=['resnet32','efficientnet-b0','WRN40-2'])
parser.add_argument('--student', type=str, default='resnet8', choices=['resnet8','isolated_normal','supernet'])
parser.add_argument('--data', type=str, default=DATA_ROOT)
parser.add_argument('--model_dir', type=str, default=MODEL_ROOT)
parser.add_argument('--dataset', default='CIFAR10', type=str, choices=['CIFAR100','TINY-IMAGENET'])
parser.add_argument('--kdtrain', default='sftn', type=str, choices=['vanilla', 'sftn', 'SCKD', 'DKD'])
parser.add_argument('--n_epochs_t', default='240', type=int)
parser.add_argument('--lr_t', default='0.05', type=float)
parser.add_argument('--lr_s', default='0.01', type=float)
parser.add_argument('--bs', default='64', type=int)
parser.add_argument('--stu_save_postfix', type=str)
parser.add_argument('--teacher_lr_sched', nargs='+', type=int)
parser.add_argument('--ft_teacher', action='store_true')
parser.add_argument('--wandb', action='store_true')
parser.add_argument('--wandb_group', type=str)
parser.add_argument('--wandb_log_name', default='cifar100/teacher-accuracy:', type=str)
parser.add_argument('--wandb_name', default='1', type=str)
args = parser.parse_args()

if args.wandb:
    wandb.init(project="PROJECT_NAME", entity="ENTITY_NAME", group=args.wandb_group, name=args.wandb_name)
    wandb.config = vars(args)

train_bs = args.bs
test_bs = 256

torch.cuda.empty_cache()
torch.autograd.set_detect_anomaly(True)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print('==> Preparing data..')
# Load the dataset
train_set, train_loader = load_train_dataset(args, train_bs)
test_set, test_loader = load_test_dataset(args, test_bs)

print('==> Building model..')
# Initialize teacher model
teacher = init_model(args, args.teacher).to(device)
if args.teacher_path is not None:
    ckpt = torch.load(args.teacher_path, map_location="cuda:0")
    try:
        teacher.load_state_dict(ckpt['state_dict'])
    except:
        teacher.load_state_dict(ckpt)

# Evaluate teacher model
print('Teacher accuracy: ')
teacher.eval()
eval_model(teacher, data_test=test_set, data_test_loader=test_loader)

args.width = 128

# Initialize student model
student = init_model(args, args.student).to(device)

# In case user wants to fine-tune a pre-trained student, load the checkpoints
if args.student_path is not None:
    ckpt = torch.load(args.student_path)
    try:
        student.load_state_dict(ckpt['state_dict'])
    except:
        student.load_state_dict(ckpt)


if args.ft_teacher:
    # fine-tune pre-trained teacher
    teacher = train_and_test_model(teacher, optim.SGD(teacher.parameters(), lr=args.lr_t, momentum=0.9, weight_decay=1e-5),
                                    train_loader, test_set, test_loader, 10)

# get feature shapes per layer for projection
teacher_f = get_feature_dims(args, teacher, train_loader)
student_f = get_feature_dims(args, student, train_loader)

t_shapes = [x.output_shape for x in teacher_f]
s_shapes = [x.input_shape for x in student_f]

if (('supernet' in args.student) or ('isolated' in args.student)):
    s_shapes = [None] + s_shapes

teacher = sftn_teacher(teacher, args, args.student, t_shapes, s_shapes).to(device)

teacher = nn.DataParallel(teacher)
student = nn.DataParallel(student)

# Initialize optimisers
teacher_optimiser = get_optimiser(teacher, args.teacher, lr=args.lr_t)
teacher_sched = optim.lr_scheduler.CosineAnnealingLR(teacher_optimiser, args.n_epochs_t)

student_optimiser = optim.SGD(student.parameters(), lr=args.lr_s, momentum=0.9)
student_sched = optim.lr_scheduler.CosineAnnealingLR(student_optimiser, args.n_epochs_t)

print('==> Training teachers..')
postfix = 0
sub_folder = "sftn-teachers/new/" if ('supernet' not in args.student) else "super-sftn-teachers/new/"
sftn_teacher_save_pth = "checkpoints/" + sub_folder + args.dataset + "_teacher_" + args.teacher + "_for_" +  args.student + "_"
while os.path.exists(sftn_teacher_save_pth+str(postfix)+'_'+args.stu_save_postfix+'_sftn.pt'):
    postfix += 1

distiller = SftnKD(teacher, student, train_loader, test_loader, teacher_optimiser, student_optimiser, teacher_sched, student_sched, is_supernet_kd=('supernet' in args.student), device=device, log=True, args=args)

distiller.train_teacher(epochs=args.n_epochs_t, save_model_pth=sftn_teacher_save_pth+str(postfix)+'_'+args.stu_save_postfix+'_sftn.pt')

# Load the best teacher checkpoint
teacher = init_model(args, args.teacher).to(device)
ckpt = torch.load(sftn_teacher_save_pth+str(postfix)+'_'+args.stu_save_postfix+'_sftn.pt')
try:
    teacher.load_state_dict(ckpt['state_dict'])
except:
    teacher.load_state_dict(ckpt)
teacher = nn.DataParallel(teacher)
    
eval_model(teacher, data_test=test_set, data_test_loader=test_loader)
