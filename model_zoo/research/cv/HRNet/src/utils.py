from mindspore.common import initializer

import math


def get_conv_bias(cell):
    weight = initializer.initializer(initializer.HeUniform(negative_slope=math.sqrt(5)),
                                     cell.weight.shape, cell.weight.dtype).to_tensor()
    fan_in, _ = initializer._calculate_fan_in_and_fan_out(weight.shape)
    bound = 1 / math.sqrt(fan_in)
    return initializer.initializer(initializer.Uniform(scale=bound),
                                   cell.bias.shape, cell.bias.dtype)