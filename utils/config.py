import os
from pathlib import Path

curr_file_path = Path(os.path.abspath(__file__))
ROOT_DIR = curr_file_path.parent.parent.parent.absolute()

DATA_ROOT = os.path.join(ROOT_DIR,'cache/data/')
MODEL_ROOT = os.path.join(ROOT_DIR,'cache/models/')

num_classes = {
	'MNIST': 10,
	'CIFAR10': 10,
	'SVHN': 10,
    'FASHION': 10,
    'CIFAR100': 100,
    'TINY-IMAGENET': 200
}

num_channels = {
    'MNIST': 1,
	'CIFAR10': 3,
	'SVHN': 3,
    'FASHION': 1,
    'CIFAR100': 3,
    'TINY-IMAGENET': 3
}
