python distill-student.py \
--kdtrain SCKD \
--teacher resnet32 \
--teacher_path checkpoints/vanilla_teachers/resnet32_CIFAR100.ckpt \
--student isolated_normal \
--student_config_path subnet_configs/s1.json \
--n_epochs_s 240 \
--lr_s 0.05 \
--bs 128 \
--dataset CIFAR100 \
--stu_save_postfix 123

