import os
import wandb
import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from KD.SCKD import SCKD
from KD.DKD import DKD
from KD.sftn_kd import SftnKD
from KD.standard_kd import StandardKD

from utils import load_train_dataset, load_test_dataset, init_model, eval_model, get_optimiser, DATA_ROOT, MODEL_ROOT, RESOLUTION_DICT, get_feature_dims_SCKD

parser = argparse.ArgumentParser(description='KD Training')
parser.add_argument('--teacher', type=str, default='resnet32', choices=['resnet32','efficientnet-b0','WRN40-2'])
parser.add_argument('--teacher_path', type=str)
parser.add_argument('--student', type=str, default='resnet8', choices=['resnet8','isolated_normal','supernet'])
parser.add_argument('--student_path', type=str)
parser.add_argument('--student_config_path', type=str)
parser.add_argument('--n_epochs_s', default='240', type=int)
parser.add_argument('--lr_s', default='0.01', type=float)
parser.add_argument('--bs', default='64', type=int)
parser.add_argument('--data', type=str, default=DATA_ROOT)
parser.add_argument('--model_dir', type=str, default=MODEL_ROOT)
parser.add_argument('--dataset', default='CIFAR10', type=str, choices=['CIFAR100','TINY-IMAGENET'])
parser.add_argument('--kdtrain', default='sftn', type=str, choices=['vanilla', 'sftn', 'SCKD', 'DKD'])
parser.add_argument('--stu_save_postfix', type=str)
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

# Load the dataset
train_set, train_loader = load_train_dataset(args, train_bs)
test_set, test_loader = load_test_dataset(args, test_bs)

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

if args.kdtrain == 'SCKD':
    # get feature shapes per layer for projection
    teacher_f = get_feature_dims_SCKD(args, teacher, train_loader)
    student_f = get_feature_dims_SCKD(args, student, train_loader)

    t_shapes = [x.shape for x in teacher_f]
    s_shapes = [x.shape for x in student_f]

teacher_optimiser = None
teacher_sched = None

student_optimiser = optim.SGD(student.parameters(), lr=args.lr_s, momentum=0.9)
student_sched = optim.lr_scheduler.CosineAnnealingLR(student_optimiser, args.n_epochs_s)

if args.kdtrain == 'vanilla':
    distiller = StandardKD(teacher, student, train_loader, test_loader, teacher_optimiser, student_optimiser, student_sched, is_supernet_kd=('supernet' in args.student),device=device, log=True, args=args)

if args.kdtrain == 'SCKD':
    distiller = SCKD(teacher, student, train_loader, test_loader, teacher_optimiser, student_optimiser, student_sched, is_supernet_kd=('supernet' in args.student),device=device, log=True, args=args, t_shapes=t_shapes, s_shapes=s_shapes)

if args.kdtrain == 'DKD':
    distiller = DKD(teacher, student, train_loader, test_loader, teacher_optimiser, student_optimiser, student_sched, is_supernet_kd=('supernet' in args.student),device=device, log=True, args=args)

if args.kdtrain == 'sftn':
    distiller = SftnKD(teacher, student, train_loader, test_loader, teacher_optimiser, student_optimiser, student_sched, is_supernet_kd=('supernet' in args.student),device=device, log=True, args=args)

distiller.train_student(epochs=args.n_epochs_s, plot_losses=True, save_model=True, save_model_pth="checkpoints/model.pt")
eval_model(student, data_test=test_set, data_test_loader=test_loader)

