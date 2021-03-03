from easydict import EasyDict as edict

config_gpu = edict({
    'device_num': 8,

    'batch_size': 128,  # 128
    'epoch_size': 250,
    'num_classes': 1000,
    'work_nums': 8,

    'loss_scale': 1024,
    'smooth_factor': 0.1,
    'weight_decay': 0.00004,
    'momentum': 0.9,
    'amp_level': 'O0',
    'decay': 0.9,
    'epsilon': 1.0,

    'keep_checkpoint_max': 10,
    'save_checkpoint_epochs': 10,

    'lr_init': 0.00004,
    'lr_end': 0.000004,
    'lr_max': 0.4,
    'warmup_epochs': 1,
    'start_epoch': 1,
    })