python distill-student.py \
--kdtrain vanilla \
--teacher resnet32 \
--teacher_path checkpoints/vanilla_teachers/resnet32_CIFAR100.ckpt \
--student isolated_normal \
--student_config_path subnet_configs/s1.json \
--n_epochs_s 240 \
--bs 128 \
--dataset CIFAR100 \
--stu_save_postfix 123

