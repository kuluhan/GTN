import json
import torch.nn as nn
import torch.nn.functional as F

from KD.base_class import BaseClass
from supernet_modules.mix_op import *

def kldiv( logits, targets, T=1.0, reduction='batchmean'):
    q = F.log_softmax(logits/T, dim=1)
    p = F.softmax( targets/T, dim=1 )
    return F.kl_div( q, p, reduction=reduction ) * (T*T)
    
class KLDiv(nn.Module):
    def __init__(self, T=1.0, reduction='batchmean'):
        super().__init__()
        self.T = T
        self.reduction = reduction

    def forward(self, logits, targets):
        return kldiv(logits, targets, T=self.T, reduction=self.reduction)

class StandardKD(BaseClass):
    """
    Original implementation of Knowledge distillation from the paper "Distilling the
    Knowledge in a Neural Network" https://arxiv.org/pdf/1503.02531.pdf
    :param teacher_model (torch.nn.Module): Teacher model
    :param student_model (torch.nn.Module): Student model
    :param train_loader (torch.utils.data.DataLoader): Dataloader for training
    :param val_loader (torch.utils.data.DataLoader): Dataloader for validation/testing
    :param optimizer_student (torch.optim.*): Optimizer used for training student
    :param loss_fn (torch.nn.Module):  Calculates loss during distillation
    :param temp (float): Temperature parameter for distillation
    :param distil_weight (float): Weight paramter for distillation loss
    :param device (str): Device used for training; 'cpu' for cpu and 'cuda' for gpu
    :param log (bool): True if logging required
    :param logdir (str): Directory for storing logs
    """

    def __init__(
        self,
        teacher_model,
        student_model,
        train_loader,
        val_loader,
        optimizer_teacher,
        optimizer_student,
        student_sched=None,
        is_supernet_kd=False,
        temp=20.0,
        distil_weight=0.5,
        device="cpu",
        log=False,
        args=None,
        logdir="./Experiments",
    ):
        super(StandardKD, self).__init__(
            teacher_model,
            student_model,
            train_loader,
            val_loader,
            optimizer_teacher,
            optimizer_student,
            None,
            student_sched,
            is_supernet_kd,
            temp,
            distil_weight,
            device,
            log,
            args,
            logdir,
        )
        self.criterion = nn.CrossEntropyLoss()
        self.kd_criterion = KLDiv()

    def teacher_step(self, data, label, ep):
        out = self.teacher_model(data)
        loss = self.calculate_teacher_loss(out, label)

        if isinstance(out, tuple) or isinstance(out, list):
            out = out[0]

        self.optimizer_teacher.zero_grad()
        loss.backward()

        self.optimizer_teacher.step()
        
        pred = out.argmax(dim=1, keepdim=True)
        correct = pred.eq(label.view_as(pred)).sum().item()
        epoch_loss = loss.item()

        return [correct, epoch_loss]

    def kd_step(self, data, label, ep):
        if self.is_supernet_kd:
            student_model = self.student_model.module if isinstance(self.student_model, nn.DataParallel) else self.student_model
            '''update operation params'''
            student_model.reset_binary_gates()  # random sample binary gates
            student_model.unused_modules_off()  # remove unused module for speedup

            student_out = self.student_model(data)
            teacher_out = self.teacher_model(data, out_feature=False)

            loss = self.calculate_kd_loss(student_out, teacher_out, label)

            if isinstance(student_out, tuple):
                student_out = student_out[0]

            pred = student_out.argmax(dim=1, keepdim=True)
            correct = pred.eq(label.view_as(pred)).sum().item()

            self.optimizer_student.zero_grad()
            loss.backward()
            self.optimizer_student.step()
            if isinstance(student_model, nn.DataParallel):
                student_model.module.unused_modules_back()
            else:
                student_model.unused_modules_back()

            epoch_loss = loss.item()

            '''update arch params'''
            if (ep > 0):
                MixedEdge.MODE = 'full_v2'
                student_model.reset_binary_gates()  # random sample binary gates
                student_model.unused_modules_off()  # remove unused module for speedup

                student_out = self.student_model(data)
                teacher_out = self.teacher_model(data, out_feature=False)
                loss_arch = self.calculate_kd_loss(student_out, teacher_out, label)
                self.arch_optimizer.zero_grad()
                loss_arch.backward()

                student_model.set_arch_param_grad()
                self.arch_optimizer.step()
                student_model.unused_modules_back()
                MixedEdge.MODE = None

            return [correct, epoch_loss]
        else:
            return super(StandardKD, self).kd_step(data, label, ep)

    def calculate_kd_loss(self, y_pred_student, y_pred_teacher, y_true):
        """
        Function used for calculating the KD loss during distillation
        :param y_pred_student (torch.FloatTensor): Prediction made by the student model
        :param y_pred_teacher (torch.FloatTensor): Prediction made by the teacher model
        :param y_true (torch.FloatTensor): Original label
        """
        ''''''
        return (self.criterion(y_pred_student, y_true) + self.kd_criterion(y_pred_student, y_pred_teacher)) / 2

    def calculate_teacher_loss(self, y_pred_teacher, y_true):
        if isinstance(y_pred_teacher, tuple) or isinstance(y_pred_teacher, list):
            y_pred_teacher = y_pred_teacher[0]
        return self.criterion(y_pred_teacher, y_true)
