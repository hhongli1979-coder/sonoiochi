import numpy as np


def get_linear_lr(lr_init, lr_end, lr_max, warmup_epochs, total_epochs, steps_per_epoch):

    total_steps = steps_per_epoch * total_epochs
    warmup_steps = steps_per_epoch * warmup_epochs

    lr_each_step = []
    for i in range(total_steps):
        if i < warmup_steps:
            lr = lr_init + (lr_max - lr_init) * i / warmup_steps
        else:
            lr = lr_max - (lr_max - lr_end) * (i - warmup_steps) / (total_steps - warmup_steps)
        lr_each_step.append(lr)

    lr_each_step = np.array(lr_each_step).astype(np.float32)

    return lr_each_step


def get_step_lr(lr_max, total_epochs, steps_per_epoch):

    total_steps = steps_per_epoch * total_epochs

    lr_each_step = []
    for i in range(int(total_steps)):
        if i < int(0.3 * total_steps):
            lr = lr_max
        elif i < int(0.5 * total_steps):
            lr = lr_max * 0.1
        elif i < int(0.7 * total_steps):
            lr = lr_max * 0.01
        elif i < int(0.9 * total_steps):
            lr = lr_max * 0.001
        else:
            lr = lr_max * 0.0001
        lr_each_step.append(lr)

    lr_each_step = np.array(lr_each_step).astype(np.float32)

    return lr_each_step
