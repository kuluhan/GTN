import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from KD.base_class import BaseClass
from supernet_modules.mix_op import *
from utils.diffaug import DiffAugment

def kldiv( logits, targets, T=1.0, reduction='batchmean'):
    q = F.log_softmax(logits/T, dim=1)
    #print(torch.unique(torch.isnan(q)))
    p = F.softmax(targets/T, dim=1 )
    return F.kl_div( q, p, reduction=reduction ) * (T*T)
    
class KLDiv(nn.Module):
    def __init__(self, T=1.0, reduction='batchmean'):
        super().__init__()
        self.T = T
        self.reduction = reduction

    def forward(self, logits, targets):
        return kldiv(logits, targets, T=self.T, reduction=self.reduction)

class SftnKD(BaseClass):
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
        teacher_sched,
        student_sched=None,
        is_supernet_kd=False,
        temp=20.0,
        distil_weight=0.5,
        device="cpu",
        log=False,
        args=None,
        logdir="./Experiments",
    ):
        super(SftnKD, self).__init__(
            teacher_model,
            student_model,
            train_loader,
            val_loader,
            optimizer_teacher,
            optimizer_student,
            teacher_sched,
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
        self.kd_criterion = KLDiv(T=1)
        self.sftn_stu_arch_opt = self.get_sftn_arch_optim()
        self.aug = DiffAugment()
        self.changed = False

    def get_sftn_arch_optim(self):
        if self.is_supernet_kd:
            teacher_model = self.teacher_model.module if isinstance(self.teacher_model, nn.DataParallel) else self.teacher_model
            parameter_list = [{'params': teacher_model.student_branch1.architecture_parameters()},
                {'params': teacher_model.student_branch2.architecture_parameters()}]

            if hasattr(teacher_model, 'student_branch3'):
                parameter_list.append({'params': teacher_model.student_branch3.architecture_parameters()})
            optimizer = torch.optim.Adam(parameter_list, lr=1e-3) #1e-4 for mlp #1e-3 for any network except mlp
 
            return optimizer
        else:
            return None

    def teacher_step(self, data, label, ep):
        teacher_model = self.teacher_model.module if isinstance(self.teacher_model, nn.DataParallel) else self.teacher_model
            
        if (teacher_model.teacher_arch == 'efficientnet-b0') and (not self.changed):
            if ep < 60:
                teacher_model.teacher.eval()
            elif ep == 60:
                self.optimizer_teacher = optim.SGD([
                    {'params': teacher_model.teacher.parameters()},
                    {'params': teacher_model.student_branch1.parameters()},
                    {'params': teacher_model.student_branch2.parameters()},
                    {'params': teacher_model.student_branch3.parameters()}
                ], lr=self.optimizer_teacher.param_groups[0]['lr'])
                self.changed = True
        if self.is_supernet_kd:
            teacher_model.binarize(random=False)
            teacher_model.unused_modules_off()

        out = self.teacher_model(data)
        loss = self.calculate_teacher_loss(out, label)

        if isinstance(out, tuple) or isinstance(out, list):
            out = out[0]

        pred = out.argmax(dim=1, keepdim=True)
        correct = pred.eq(label.view_as(pred)).sum().item()
        epoch_loss = loss.item()

        self.optimizer_teacher.zero_grad()
        try:
            loss.backward()
        except:
            if self.is_supernet_kd:
                teacher_model.unused_modules_back()
            return [correct, epoch_loss]

        self.optimizer_teacher.step()

        if self.is_supernet_kd:
            teacher_model.unused_modules_back()
        
        '''update arch params'''
        if self.is_supernet_kd and (ep > 0):
            MixedEdge.MODE = 'full_v2'
            teacher_model.binarize(random=False)
            teacher_model.unused_modules_off()
            
            out = self.teacher_model(data)
            loss_arch = self.calculate_arch_loss(out, label)

            self.sftn_stu_arch_opt.zero_grad()
            try:
                loss_arch.backward()
            except:
                teacher_model.unused_modules_back()
                MixedEdge.MODE = None
                return [correct, epoch_loss]

            teacher_model.set_arch_param_grad()
            self.sftn_stu_arch_opt.step()

            teacher_model.unused_modules_back()

            MixedEdge.MODE = None
        
        return [correct, epoch_loss]

    def evaluate(self, teacher=False):
        if teacher:
            accuracy = self._evaluate_teacher(self.teacher_model)
        else:
            accuracy = self._evaluate_model(self.student_model)

        return accuracy

    def _evaluate_teacher(self, model, verbose=True):
        """
        Evaluate the given model's accuaracy over val set.
        For internal use only.
        :param model (nn.Module): Model to be used for evaluation
        :param verbose (bool): Display Accuracy
        """
        model.eval()
        length_of_dataset = len(self.val_loader.dataset)
        correct = None

        with torch.no_grad():
            for data, target in self.val_loader:
                data = data.to(self.device)
                target = target.to(self.device)
                outputs = model(data, out_feature=True)

                if correct is None:
                    correct = [0 for output in outputs]

                for idx, output in enumerate(outputs):
                    pred = output.argmax(dim=1, keepdim=True)
                    if idx >= len(correct):
                        correct.append(0)
                    correct[idx] += pred.eq(target.view_as(pred)).sum().item()

        accuracy = correct[0] / length_of_dataset
        
        stu_acc = []
        if verbose:
            print("-" * 80)
            print("Teacher Validation Accuracy: {}".format(accuracy))

            for idx, corr in enumerate(correct[1:]):
                acc = corr / length_of_dataset
                stu_acc.append(acc)
                print(("Student %d Validation Accuracy: {}"%(idx)).format(acc))

        return accuracy, stu_acc

    def calculate_kd_loss(self, y_pred_student, y_pred_teacher, y_true):
        """
        Function used for calculating the KD loss during distillation
        :param y_pred_student (torch.FloatTensor): Prediction made by the student model
        :param y_pred_teacher (torch.FloatTensor): Prediction made by the teacher model
        :param y_true (torch.FloatTensor): Original label
        """
        self.kd_criterion = KLDiv(T=4)
        return (self.criterion(y_pred_student, y_true) + self.kd_criterion(y_pred_student, y_pred_teacher)) / 2

    def calculate_teacher_loss(self, y_pred_teacher, y_true):
        if isinstance(y_pred_teacher, tuple) or isinstance(y_pred_teacher, list):
            teacher_loss = self.criterion(y_pred_teacher[0], y_true)
        else:
            teacher_loss = self.criterion(y_pred_teacher, y_true)

        num_student_branches = len(y_pred_teacher) - 1
        student_loss = 0.0
        kl_loss = 0.0
        for i in range(1, len(y_pred_teacher)):
            student_loss += self.criterion(y_pred_teacher[i], y_true)
            kl_loss += self.kd_criterion(y_pred_teacher[i], y_pred_teacher[0])
 
        loss = teacher_loss + (student_loss + 3 * kl_loss) / num_student_branches
        
        return loss
    
    def calculate_arch_loss(self, y_pred_teacher, y_true):
        num_student_branches = len(y_pred_teacher) - 1
        student_loss = 0.0
        kl_loss = 0.0
        for i in range(1, len(y_pred_teacher)):
            student_loss += self.criterion(y_pred_teacher[i], y_true)
            kl_loss += self.kd_criterion(y_pred_teacher[i], y_pred_teacher[0])
 
        loss =  (student_loss - 3 * kl_loss) / num_student_branches # adversarial loss
        
        return loss