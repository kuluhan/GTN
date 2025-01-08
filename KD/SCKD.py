import json
import torch.nn as nn
import torch.nn.functional as F

from KD.base_class import BaseClass
from supernet_modules.mix_op import *
from supernet_modules.projector import *


def dkd_loss(logits_student, logits_teacher, target, alpha, beta, temperature):
    gt_mask = _get_gt_mask(logits_student, target)
    other_mask = _get_other_mask(logits_student, target)
    pred_student = F.softmax(logits_student / temperature, dim=1)
    pred_teacher = F.softmax(logits_teacher / temperature, dim=1)
    pred_student = cat_mask(pred_student, gt_mask, other_mask)
    pred_teacher = cat_mask(pred_teacher, gt_mask, other_mask)
    log_pred_student = torch.log(pred_student)
    tckd_loss = (
        F.kl_div(log_pred_student, pred_teacher, size_average=False)
        * (temperature**2)
        / target.shape[0]
    )
    pred_teacher_part2 = F.softmax(
        logits_teacher / temperature - 1000.0 * gt_mask, dim=1
    )
    log_pred_student_part2 = F.log_softmax(
        logits_student / temperature - 1000.0 * gt_mask, dim=1
    )
    nckd_loss = (
        F.kl_div(log_pred_student_part2, pred_teacher_part2, size_average=False)
        * (temperature**2)
        / target.shape[0]
    )
    return alpha * tckd_loss + beta * nckd_loss


def _get_gt_mask(logits, target):
    target = target.reshape(-1)
    mask = torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1).bool()
    return mask


def _get_other_mask(logits, target):
    target = target.reshape(-1)
    mask = torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0).bool()
    return mask


def cat_mask(t, mask1, mask2):
    t1 = (t * mask1).sum(dim=1, keepdims=True)
    t2 = (t * mask2).sum(1, keepdims=True)
    rt = torch.cat([t1, t2], dim=1)
    return rt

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

class SCKD(BaseClass):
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
        t_shapes=None,
        s_shapes=None
    ):
        super(SCKD, self).__init__(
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
        self.kd_criterion = KLDiv(T=4)
        self.phi = 1

        self.ce_loss_weight = 1.0
        self.alpha = 1.0
        self.beta = 8.0
        self.temperature = 4.0
        self.warmup = 20

    def kd_step(self, data, label, ep):
        '''update operation params'''
        self.optimizer_student.zero_grad()
        data = data.cuda(non_blocking=True)
        label = label.cuda(non_blocking=True)
        student_out = self.student_model(data)
        teacher_out = self.teacher_model(data).detach()

        losses_dict = self.calculate_kd_loss(student_out, teacher_out, label, ep)
        loss = sum([l.mean() for l in losses_dict.values()])
        if isinstance(student_out, tuple):
            student_out = student_out[0]

        pred = student_out.argmax(dim=1, keepdim=True)
        correct = pred.eq(label.view_as(pred)).sum().item()

        try:
            loss.backward()
        except:
            epoch_loss = loss.item()
            return [correct, epoch_loss]
        
        self.optimizer_student.step()
        
        epoch_loss = loss.item()

        return [correct, epoch_loss]
    
    def calculate_kd_loss(self, y_pred_student, y_pred_teacher, y_true, ep):
        """
        Function used for calculating the KD loss during distillation
        :param y_pred_student (torch.FloatTensor): Prediction made by the student model
        :param y_pred_teacher (torch.FloatTensor): Prediction made by the teacher model
        :param y_true (torch.FloatTensor): Original label
        """
        loss_ce = self.ce_loss_weight * F.cross_entropy(y_pred_student, y_true)
        loss_dkd = min(ep / self.warmup, 1.0) * dkd_loss(
            y_pred_student,
            y_pred_teacher,
            y_true,
            self.alpha,
            self.beta,
            self.temperature,
        )
      
        losses_dict = {
            "loss_ce": loss_ce,
            "loss_kd": loss_dkd,
        }

    
        gw_GT = torch.autograd.grad(loss_ce, list(self.student_model.parameters()), create_graph=True)[-1]#torch.cat([x.view(1,-1) for x in torch.autograd.grad(loss_GT, list(self.student_model.parameters()), create_graph=True)],dim=1)
        gw_KD = torch.autograd.grad(loss_dkd, list(self.student_model.parameters()), create_graph=True)[-1]#torch.cat([x.view(1,-1) for x in torch.autograd.grad(loss_KD, list(self.student_model.parameters()), create_graph=True)],dim=1)
        
        if F.cosine_similarity(gw_GT.view(1, -1), gw_KD.view(1, -1), dim=1).item() < self.phi:
            return losses_dict

        del losses_dict['loss_kd']
        return losses_dict