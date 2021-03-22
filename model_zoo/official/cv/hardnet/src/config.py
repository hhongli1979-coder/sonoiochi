from easydict import EasyDict

config = EasyDict({
    "class_num": 1000,
    "batch_size": 256,
    "loss_scale": 1024,
    "momentum": 0.9,
    "weight_decay": 6e-5,
    "epoch_size": 150,
    "pretrain_epoch_size": 0,
    "save_checkpoint": True,
    "save_checkpoint_epochs": 5,
    "keep_checkpoint_max": 10,
    "save_checkpoint_path": "/home/hardnet/result/",
    "warmup_epochs": 5,
    "lr_decay_mode": "cosine",
    "lr_init": 0.05,
    "lr_end": 0.00001,
    "lr_max": 0.1
})
