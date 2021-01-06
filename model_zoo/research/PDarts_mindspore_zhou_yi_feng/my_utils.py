import numpy as np
import math

def print_trainable_params_count(network):
    params=network.trainable_params()
    trainable_params_count=0
    for i in range(len(params)):
        param=params[i]
        shape=param.data.shape
        size=np.prod(shape)
        trainable_params_count+=size
    print("trainable_params_count:"+str(trainable_params_count))

def _generate_cosine_lr(lr_init, lr_end, epochs):
    lr_each_step = []
    for i in range(epochs):
        linear_decay = (epochs - i) / epochs
        cosine_decay = 0.5 * (1 + math.cos(math.pi * 2 * 0.47 * i / epochs))
        decayed = linear_decay * cosine_decay + 0.00001
        lr = lr_init * decayed
        lr_each_step.append(lr)
    return lr_each_step
