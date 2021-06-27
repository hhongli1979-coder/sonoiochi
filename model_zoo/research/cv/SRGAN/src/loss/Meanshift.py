import mindspore
import mindspore.common.dtype as mstype
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from src.vgg19.define import *
import numpy as np
import mindspore.dataset.vision.py_transforms as py_vision
import mindspore.dataset.vision.c_transforms as c_vision
from mindspore import context
from src.model.generator import *
from src.model.discriminator import *
import mindspore.common.dtype as mstype
from src.util.util import *
class MeanShift(nn.Cell):
    def __init__(self, rgb_range = 1,norm_mean=(0.485, 0.456, 0.406), norm_std=(0.229, 0.224, 0.225), sign=-1):

        super(MeanShift, self).__init__()
        std = Tensor(norm_std, mstype.float32)
        eye = ops.Eye()
        newe = eye(3,3,mstype.float32).view(3, 3, 1, 1)
        new_std = std.view(3, 1, 1, 1)
        weight = Tensor(newe, mstype.float32) / Tensor(new_std, mstype.float32)
        bias = sign * rgb_range * Tensor(norm_mean,mstype.float32) / std
        self.meanshift=nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1,has_bias=True,weight_init=weight,bias_init=bias)
    def construct(self,x):
        out=self.meanshift(x)
        return out
      

    

if __name__ == '__main__':   
    context.set_context(mode=context.PYNATIVE_MODE, device_id=0)
    # ds=create_traindataset(16)
    # data_loader=ds.create_dict_iterator()
    # generator=get_generator(0.02)
    # conv=MeanShift()
    # # vgg=vgg19()

    # # p=perceptual_loss(vgg)
    # for data in data_loader:
    #     LR=data['LR']
    #     HR=data['HR']
    
    #     x=conv(HR)
    #     print(x)
    x=Tensor(np.ones((16,3,96,96)),mstype.float32)
    conv=MeanShift()
    y=conv(x)
    print(y)
    # y=conv(x)
    # print(y)
    # print(y.shape)
        
        
        # print(data['HR'].shape)
        
    # rgb_range = 1
    # norm_mean=(0.485, 0.456, 0.406)
    # norm_std=(0.229, 0.224, 0.225)
    # sign=-1
    # std = Tensor(norm_std, mstype.float32)
    # eye = ops.Eye()
    # newe = eye(3,3,mstype.float32).view(3, 3, 1, 1)
    # new_std = std.view(3, 1, 1, 1)
    # a=Tensor(newe, mstype.float32) / Tensor(new_std, mstype.float32)
    # b=sign * rgb_range * Tensor(norm_mean,mstype.float32) / std
    # conv1=nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1,has_bias=True,pad_mode='same', padding=0, dilation=1, group=1,weight_init=a,bias_init=b)
    # z=conv1(x)
    # print(z)
