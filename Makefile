script="DATA_ROOT = \#PATH/TO/DATA/FOLDER\nMODEL_ROOT = \#PATH/TO/MODELS/FOLDER\n\nnum_classes = {\n'MNIST': 10,\n'cifar10': 10,\n'SVHN': 10,\n'FASHION': 10,\n'cifar100': 100,\n'tiny-imagenet': 200\n}\n\nnum_channels = {\n'MNIST': 1,\n'cifar10': 3,\n'SVHN': 3,\n'FASHION': 1,\n'cifar100': 3,\n'tiny-imagenet': 3\n}"

config:
	@touch utils/config.py
	@echo ${script} > utils/config.py