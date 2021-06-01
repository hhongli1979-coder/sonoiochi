"""
network config setting, will be used in main.py
"""
from easydict import EasyDict as edict

cifar_cfg = edict({
    'name': 'cifar10',
    'pre_trained': False,
    'num_classes': 10,
    'lr_init': 0.1,
    'batch_size': 128,
    'epoch_size': 125,
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'image_height': 224,
    'image_width': 224,
    'data_path': './cifar10',
    'device_target': 'Ascend',
    'device_id': 0,
    'keep_checkpoint_max': 10,
    'checkpoint_path': './train_googlenet_cifar10-125_390.ckpt',
    'onnx_filename': 'googlenet',
    'air_filename': 'googlenet'
})

imagenet_cfg = edict({
    'name': 'imagenet',
    'pre_trained': False,
    'num_classes': 1000,
    'lr_init': 0.02,
    'batch_size': 128,
    # 'batch_size': 256,
    'epoch_size': 160,
    'momentum': 0.9,
    'weight_decay': 1e-4,
    'image_height': 224,
    'image_width': 224,
    'data_path': '/data/ILSVRC2012_train/',
    'val_data_path': '/home/model_user26/program1.1.0/data/ILSVRC2012_val/',
    'device_target': 'Ascend',
    'device_id': 0,
    'keep_checkpoint_max': 40,
    #'checkpoint_path': "/home/model_user26/program1.1.1/resnet50+bam_HeUniform/had_model/train_resnet50+bam_imagenet-160_625.ckpt",
    'checkpoint_path': None,
    'onnx_filename': 'resnet50+bam',
    'air_filename': 'resnet50+bam',

    # optimizer and lr related
    'lr_scheduler': 'cosine_annealing',
    'lr_epochs': [30, 60, 90, 120],
    'lr_gamma': 0.3,
    'eta_min': 0.0,
    'T_max': 150,
    'warmup_epochs': 0,

    # loss related
    'is_dynamic_loss_scale': 0,
    'loss_scale': 1024,
    'label_smooth_factor': 0.1,
    'use_label_smooth': True,
})
