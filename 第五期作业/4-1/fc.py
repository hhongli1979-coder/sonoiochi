import numpy as np
import mindspore.nn as nn
from mindspore import context, Tensor

context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

num_classes = 10
fc_ms = nn.Dense(3, num_classes)
input_data = Tensor(np.random.randn(2, 3).astype(np.float32))
output = fc_ms(input_data)
print(output.asnumpy(), output.shape)
