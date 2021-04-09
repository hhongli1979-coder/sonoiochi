import numpy as np

def get_lr(global_step, lr_init,  lr_max, warmup_epochs, total_epochs, steps_per_epoch):

    lr_each_step = []
    total_steps = steps_per_epoch * total_epochs
    warmup_steps = steps_per_epoch * warmup_epochs
    for i in range(total_steps):
        if i < warmup_steps:
            lr = lr_init + (lr_max - lr_init) * i / warmup_steps
        elif i < 100 * steps_per_epoch:
            lr = lr_max
        else:
            lr = lr_max * 0.1
        lr_each_step.append(lr)

    current_step = global_step
    lr_each_step = np.array(lr_each_step).astype(np.float32)
    learning_rate = lr_each_step[current_step:]

    return learning_rate