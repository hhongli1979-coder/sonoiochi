import mindspore.nn as nn
import numpy as np
import mindspore.context as context
from mindspore import Tensor
from mindspore import dtype as mstype


def dynamic_lr(num_epoch_per_decay, total_epochs, steps_per_epoch):
    """dynamic learning rate generator"""
    lr_each_step = []
    total_steps = steps_per_epoch * total_epochs
    decay_steps = steps_per_epoch * num_epoch_per_decay
    lr=nn.PolynomialDecayLR(1e-4,1e-5,decay_steps,0.5)
    for i in range(total_steps):
        if i < decay_steps:
            i=Tensor(i, mstype.int32)
            lr_each_step.append(lr(i).asnumpy())
        else:
            lr_each_step.append(1e-5)
    return lr_each_step
# context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=4, save_graphs=False, )
# print(Tensor(dynamic_lr(2,4,1),
#                     mstype.float32))
