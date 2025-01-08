# GTN 
[![built with Python3.10](https://img.shields.io/badge/python-%203.10-red.svg)](https://www.python.org/)  
[![built with PyTorch1.12](https://img.shields.io/badge/pytorch-%201.12-brightgreen.svg)](https://pytorch.org/)  
[![built with PyTorch-lightning1.7](https://img.shields.io/badge/pytorch--lightning-%201.7-blueviolet.svg)](https://pytorchlightning.ai/)  

Official implementation of the paper Generalizing teacher networks for effective knowledge distillation across student architectures (BMVC'24)

Authors: Kuluhan Binici, Weiming Wu, Tulika Mitra

[[Paper](https://bmva-archive.org.uk/bmvc/2024/papers/Paper_297/paper.pdf)]

---

## Getting Started

### Step 1: Generate `config.py`  
Run the Makefile to generate the `config.py` file:  
```bash
make config
```

### Step 2: Update Paths  
Edit `config.py` to set the correct paths for your data and model folders:  
```python
DATA_ROOT = # PATH/TO/DATA/FOLDER  
MODEL_ROOT = # PATH/TO/MODELS/FOLDER  
```

### Downloading Pre-Trained Teachers  
You can download pre-trained teacher model checkpoints from [this Google Drive link](https://drive.google.com/drive/folders/1-9lxKrKVpMfe9Xowb9hti_ZYUOFP08ld?usp=sharing).

---

## Train Teacher / Student Models from Scratch  
To train any network on any dataset, use the following command:  
```bash
python train-model-no-KD.py --model $NETWORK_NAME --dataset $DATASET_NAME
```

Alternatively, you can use the provided bash script:  
```bash
bash scripts/no-KD.sh
```

Trained models will be saved in the `checkpoints/` directory.

---

## KD-Aware Teacher Training  

KD-aware teacher training can be done by running the `KD-aware-teacher-training.py` script.  

### For GTN Training:  
Use the `--student supernet` argument:  
```bash
python KD-aware-teacher-training.py --student supernet
```

Or simply use the pre-made bash script:  
```bash
bash scripts/gtn.sh
```

### For SFTN Training:  
Use the `--student isolated_normal` argument:  
```bash
python KD-aware-teacher-training.py --student isolated_normal
```

Or run the provided bash script:  
```bash
bash scripts/sftn-teacher.sh
```

The resulting teacher model checkpoints will be saved in the `checkpoints/` directory.

---

## Distilling Student Models Using Pre-Trained Teachers  

To distill student models using pre-trained teacher models, run the `distill-student.py` script with the `--kdtrain $KD_METHOD` argument, where `$KD_METHOD` is the name of the distillation method. Options include:  
- `DKD`  
- `SFTN`  
- `SCKD`  
- `vanilla`  

Example:  
```bash
python distill-student.py --kdtrain DKD
```

Alternatively, you can use the provided bash scripts located in the `scripts/` directory:  
- `scripts/DKD.sh`  
- `scripts/SFTN-kd.sh`  
- `scripts/SCKD.sh`  
- `scripts/vanilla-kd.sh`

The resulting student model checkpoints will be saved in the `checkpoints/` directory.