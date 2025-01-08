import torch
import sys
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import MNIST, SVHN, CIFAR10, CIFAR100, ImageNet, FashionMNIST, ImageFolder

def custom_collate(batch):
    for idx, item in enumerate(batch):
        batch[idx] = batch[idx][0], torch.argmax(item[1])
    
    return torch.stack([item[0] for item in batch], dim=0), torch.stack([item[1] for item in batch],dim=0)

def load_test_dataset(opt, batch_size):
    collate_fn = None
    if opt.dataset in NORMALIZER_DICT:
        transform_test = get_aug(opt, train=False)
    if opt.dataset == 'CIFAR100':
        data_test = CIFAR100(opt.data,
                        train=False,
                        transform=transform_test,
                        download=True)
    elif opt.dataset == 'TINY-IMAGENET':
        data_test = ImageFolder(opt.data + 'tiny-imagenet-200/val/',
                        transform=transform_test)

    data_test_loader = DataLoader(data_test,shuffle=True, batch_size=batch_size, num_workers=8, pin_memory=True, collate_fn=collate_fn)

    return data_test, data_test_loader

def load_train_dataset(opt, batch_size):
    collate_fn = None
    if opt.dataset in NORMALIZER_DICT:
        transform_train = get_aug(opt, train=True)
    if opt.dataset == 'CIFAR100':
        data_train = CIFAR100(opt.data,
                        train=True,
                        transform=transform_train,
                        download=True)
    elif opt.dataset == 'TINY-IMAGENET':
        data_train = ImageFolder(opt.data + 'tiny-imagenet-200/train/',
                        transform=transform_train)

    data_train_loader = DataLoader(data_train, shuffle=True, batch_size=batch_size, num_workers=8, pin_memory=True, collate_fn=collate_fn)

    return data_train, data_train_loader

NORMALIZER_DICT = {
    'CIFAR100': transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    'TINY-IMAGENET': transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
}

RESOLUTION_DICT = {
    'CIFAR100': 32,
    'TINY-IMAGENET': 64
}

def get_aug(opt, train=True):
    print(opt)
    if train:
        if opt.dataset == 'TINY-IMAGENET':
            ops_list = [transforms.RandomResizedCrop(RESOLUTION_DICT[opt.dataset], scale=(0.08, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5)]
            # ops_list.append(transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1))
        else:
            ops_list = [transforms.Resize((RESOLUTION_DICT[opt.dataset], RESOLUTION_DICT[opt.dataset])),transforms.RandomCrop(RESOLUTION_DICT[opt.dataset], padding=4),
                transforms.RandomHorizontalFlip()]
                
    else:
        if opt.dataset == 'TINY-IMAGENET':
            ops_list = [transforms.Resize((256, 256)),
                        transforms.CenterCrop(RESOLUTION_DICT[opt.dataset])]
        else:
            ops_list = [transforms.Resize((RESOLUTION_DICT[opt.dataset], RESOLUTION_DICT[opt.dataset]))]
    
    ops_list.append(transforms.ToTensor())
    ops_list.append(NORMALIZER_DICT[opt.dataset])
    transform = transforms.Compose(ops_list)
    return transform


