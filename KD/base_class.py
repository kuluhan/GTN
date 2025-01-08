import os
import wandb
import time
import json
import sys
from copy import deepcopy

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim 
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from models import sftn
from supernet_modules.mix_op import *

class BaseClass:
    """
    Basic implementation of a general Knowledge Distillation framework
    :param teacher_model (torch.nn.Module): Teacher model
    :param student_model (torch.nn.Module): Student model
    :param train_loader (torch.utils.data.DataLoader): Dataloader for training
    :param val_loader (torch.utils.data.DataLoader): Dataloader for validation/testing
    :param optimizer_student (torch.optim.*): Optimizer used for training student
    :param loss_fn (torch.nn.Module): Loss Function used for distillation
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
        teacher_sched=None,
        student_sched=None,
        is_supernet_kd=False,
        temp=20.0,
        distil_weight=0.5,
        device="cuda",
        log=False,
        args=None,
        logdir="./Experiments",
    ):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer_teacher = optimizer_teacher
        self.optimizer_student = optimizer_student
        self.teacher_sched = teacher_sched
        self.student_sched = student_sched
        self.temp = temp
        self.distil_weight = distil_weight
        self.log = log
        self.logdir = logdir
        self.is_supernet_kd = is_supernet_kd
        self.args = args

        if self.log:
            self.writer = SummaryWriter(logdir)

        if device == "cpu":
            self.device = torch.device("cpu")
        else:
            if torch.cuda.is_available():
                if isinstance(teacher_model, nn.DataParallel):
                    self.device = torch.device("cuda")
                else:
                    self.device = teacher_model.device
            else:
                print(
                    "Either an invalid device or CUDA is not available. Defaulting to CPU."
                )
                self.device = torch.device("cpu")

        if teacher_model:
            self.teacher_model = teacher_model#.to(self.device)
        else:
            print("Warning! Teacher is NONE.")

        self.student_model = student_model #.to(self.device)
        
        if self.is_supernet_kd:
            self.arch_optimizer = self.get_stu_arch_optim()
            self.arch_scheduler = optim.lr_scheduler.CosineAnnealingLR(self.arch_optimizer, 240)
        else:
            self.arch_optimizer = None
        self.ce_fn = nn.CrossEntropyLoss()

    def train_teacher(
        self,
        epochs=50,
        plot_losses=True,
        save_model=True,
        save_model_pth="./checkpoints/teacher.pt",
    ):
        """
        Function that will be training the teacher
        :param epochs (int): Number of epochs you want to train the teacher
        :param plot_losses (bool): True if you want to plot the losses
        :param save_model (bool): True if you want to save the teacher model
        :param save_model_pth (str): Path where you want to store the teacher model
        """
        self.teacher_model.train()
        loss_arr = []
        length_of_dataset = len(self.train_loader.dataset)
        best_acc = 0.0
        self.best_teacher_model_weights = deepcopy(self.teacher_model.state_dict())

        save_dir = os.path.dirname(save_model_pth)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        print("Training Teacher... ")
        stu_acc_list = [[0],[0],[0],[0]]
        for ep in range(epochs):
            s_time = time.time()
            self.teacher_model.train()
            epoch_loss = 0.0
            epoch_correct = 0
            for (data, label) in self.train_loader:
                data = data.to(self.device)
                label = label.to(self.device)
                correct, loss = self.teacher_step(data, label, ep)

                epoch_correct += correct
                epoch_loss += loss
                
            self.teacher_sched.step()
            epoch_acc = epoch_correct / length_of_dataset
            epoch_val_acc, stu_acc = self.evaluate(teacher=True)

            if (self.teacher_model.module.teacher_arch == 'efficientnet-b0') and (ep <= 65):
                best_acc = 0

            if epoch_val_acc > best_acc:
                best_acc = epoch_val_acc
                
                if isinstance(self.teacher_model, sftn.sftn_teacher):
                    torch.save(self.teacher_model.teacher.state_dict(), save_model_pth)
                elif isinstance(self.teacher_model, nn.DataParallel) and isinstance(self.teacher_model.module, sftn.sftn_teacher):
                    torch.save(self.teacher_model.module.teacher.state_dict(), save_model_pth)
                elif isinstance(self.teacher_model, nn.DataParallel):
                    torch.save(self.teacher_model.module.state_dict(), save_model_pth)
                else:
                    torch.save(self.teacher_model.state_dict(), save_model_pth)
                
            e_time = time.time() - s_time
            if self.log:
                self.writer.add_scalar("Training loss/Teacher", epoch_loss, epochs)
                self.writer.add_scalar("Training accuracy/Teacher", epoch_acc, epochs)
                self.writer.add_scalar(
                    "Validation accuracy/Teacher", epoch_val_acc, epochs
                )

            loss_arr.append(epoch_loss)
            print(
                "Epoch: {}, Loss: {}, Accuracy: {}, time: {} sec".format(
                    ep + 1, epoch_loss, epoch_acc, e_time
                )
            )

            if self.args.wandb:
                wandb.log({self.args.wandb_log_name+'/teacher_accuracy':epoch_val_acc})
                stu_acc_list[0].append(epoch_val_acc)
                for i in range(1,len(stu_acc_list)):
                    stu_acc_list[i].append(stu_acc[i-1])
                
            self.post_epoch_call(ep)

        
        if plot_losses:
                plt.plot(loss_arr)
    
    def _train_student(self, epochs=10, plot_losses=True, save_model=True, save_model_pth="./checkpoints/test.pt"):
        """
        Function to train student model - for internal use only.
        :param epochs (int): Number of epochs to train student
        :param plot_losses (bool)
        :param save_model (bool)
        :param save_model_pth (str): Path to save the student model
        """
        self.teacher_model.eval()
        self.student_model.train()
        loss_arr = []
        length_of_dataset = len(self.train_loader.dataset)
        best_acc = 0.0

        save_dir = os.path.dirname(save_model_pth)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        print("Training Student...")
        for ep in range(epochs):
            s_time = time.time()
            epoch_loss = 0.0
            epoch_correct = 0
            self.student_model.train()

            for (data, label) in self.train_loader:
                data = data.to(self.device)
                label = label.to(self.device)

                correct, loss = self.kd_step(data, label, ep)

                epoch_correct += correct
                epoch_loss += loss
                
            if self.student_sched is not None:
                self.student_sched.step()
            
            epoch_acc = epoch_correct / length_of_dataset
            epoch_val_acc = self._evaluate_model(self.student_model, verbose=True)
            
            if epoch_val_acc > best_acc:
                best_acc = epoch_val_acc
                torch.save(self.student_model.state_dict(), save_model_pth)
             
            e_time = time.time() - s_time
            if self.log:
                self.writer.add_scalar("Training loss/Student", epoch_loss, epochs)
                self.writer.add_scalar("Training accuracy/Student", epoch_acc, epochs)
                self.writer.add_scalar(
                    "Validation accuracy/Student", epoch_val_acc, epochs
                )

            loss_arr.append(epoch_loss)
            print(
                "Epoch: {}, Loss: {}, Accuracy: {}, time: {} sec".format(
                    ep + 1, epoch_loss, epoch_acc, e_time
                )
            )
            if self.args.wandb:
                wandb.log({self.args.wandb_log_name+'/student_accuracy':epoch_val_acc})

    
    def kd_step(self, data, label, ep):
        '''update operation params'''
        student_out = self.student_model(data)
        teacher_out = self.teacher_model(data, out_feature=False)

        loss = self.calculate_kd_loss(student_out, teacher_out, label)

        if isinstance(student_out, tuple):
            student_out = student_out[0]

        pred = student_out.argmax(dim=1, keepdim=True)
        correct = pred.eq(label.view_as(pred)).sum().item()

        self.optimizer_student.zero_grad()
        try:
            loss.backward()
        except:
            epoch_loss = loss.item()
            return [correct, epoch_loss]
        
        self.optimizer_student.step()
        
        epoch_loss = loss.item()

        return [correct, epoch_loss]
    
    def train_student(self, epochs=10, plot_losses=True, save_model=True, save_model_pth="./checkpoints/test.pt"):
        """
        Function that will be training the student
        :param epochs (int): Number of epochs you want to train student
        :param plot_losses (bool)
        :param save_model (bool)
        :param save_model_pth (str): Path to save the student model
        """
        self._train_student(epochs, plot_losses, save_model, save_model_pth)

    def calculate_kd_loss(self, y_pred_student, y_pred_teacher, y_true):
        """
        Custom loss function to calculate the KD loss for various implementations
        :param y_pred_student (Tensor): Predicted outputs from the student network
        :param y_pred_teacher (Tensor): Predicted outputs from the teacher network
        :param y_true (Tensor): True labels
        """

        raise NotImplementedError
    
    def calculate_sftn_loss(self, y_pred_teacher, y_true):
        """
        Custom loss function to calculate sftn loss
        :param y_pred_teacher (Tensor): Predicted outputs from the teacher network
        :param y_true (Tensor): True labels
        """
        raise NotImplementedError

    def _evaluate_model(self, model, verbose=True):
        """
        Evaluate the given model's accuaracy over val set.
        For internal use only.
        :param model (nn.Module): Model to be used for evaluation
        :param verbose (bool): Display Accuracy
        """
        model.eval()
        length_of_dataset = len(self.val_loader.dataset)
        correct = 0

        with torch.no_grad():
            for data, target in self.val_loader:
                data = data.to(self.device)
                target = target.to(self.device)
                output = model(data)

                if isinstance(output, tuple) or isinstance(output, list):
                    output = output[0]

                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        accuracy = correct / length_of_dataset

        if verbose:
            print("-" * 80)
            print("Validation Accuracy: {}".format(accuracy))
        return accuracy

    def evaluate(self, teacher=False):
        """
        Evaluate method for printing accuracies of the trained network
        :param teacher (bool): True if you want accuracy of the teacher network
        """
        if teacher:
            accuracy = self._evaluate_model(self.teacher_model)
        else:
            accuracy = self._evaluate_model(self.student_model)

        return accuracy

    def get_parameters(self):
        """
        Get the number of parameters for the teacher and the student network
        """
        teacher_params = sum(p.numel() for p in self.teacher_model.parameters())
        student_params = sum(p.numel() for p in self.student_model.parameters())

        print("-" * 80)
        print("Total parameters for the teacher network are: {}".format(teacher_params))
        print("Total parameters for the student network are: {}".format(student_params))

    def post_epoch_call(self, epoch):
        """
        Any changes to be made after an epoch is completed.
        :param epoch (int) : current epoch number
        :return            : nothing (void)
        """
        pass

    def teacher_step(self, *args):
        raise NotImplementedError
    
    def get_stu_arch_optim(self):
        student_model = self.student_model.module if isinstance(self.student_model, nn.DataParallel) else self.student_model

        arch_params = student_model.architecture_parameters()
        optimizer = torch.optim.Adam(arch_params, 1e-3, weight_decay=0) #1e-3 for proxyless, 6e-3 for pyramidnet
        return optimizer
