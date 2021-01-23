import numpy as np
import mindspore.nn as nn
from mindspore.common.initializer import Normal
from mindspore import Tensor, export, load_checkpoint, load_param_into_net
import resnet_mindspore_model as resnet_model


resnet_hymenoptera_model = resnet_model.resnet50(2)
# load the parameter into net
load_checkpoint("checkpoint_resnet50-5_15.ckpt", net=resnet_hymenoptera_model)
input = np.random.uniform(0.0, 1.0, size=[16, 3, 224, 224]).astype(np.float32)
export(resnet_hymenoptera_model, Tensor(input), file_name='resnet_hymenoptera_MindIR_model-5_15', file_format='MINDIR')
