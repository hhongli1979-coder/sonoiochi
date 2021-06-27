import mindspore.nn as nn
import mindspore.ops as ops
import mindspore as ms
from mindspore import context
from mindspore.context import ParallelMode
from mindspore.parallel._auto_parallel_context import auto_parallel_context
from mindspore.communication.management import get_group_size
import mindspore.ops as ops
import math
from mindspore import Tensor
import numpy as np
import mindspore.common.dtype as mstype
from src.util.util import init_weights


class Discriminator(nn.Cell):                                                    
    def __init__(self,image_size):
        super(Discriminator,self).__init__()
        feature_map_size = int(image_size // 16)
        self.features = nn.SequentialCell(
            nn.Conv2d(3, 64, kernel_size=3,stride=1, padding=1,pad_mode='pad'),   # input is (3) x 96 x 96
            nn.LeakyReLU(0.2),
         
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1,pad_mode='pad'),   # state size. (64) x 48 x 48
            nn.LeakyReLU(0.2),
        
            nn.Conv2d(64, 128, kernel_size=3,stride=1, padding=1,pad_mode='pad'),    
            nn.BatchNorm2d(128,eps=1e-05),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1,pad_mode='pad'),      # state size. (128) x 24 x 24
            nn.BatchNorm2d(128,eps=1e-05),
            nn.LeakyReLU(0.2),
       
            nn.Conv2d(128, 256, kernel_size=3, stride=1,padding=1,pad_mode='pad'),      
            nn.BatchNorm2d(256,eps=1e-05),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1,pad_mode='pad'),      # state size. (256) x 12 x 12
            nn.BatchNorm2d(256,eps=1e-05),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 512, kernel_size=3,stride=1, padding=1,pad_mode='pad'),
            nn.BatchNorm2d(512,eps=1e-05),
            nn.LeakyReLU(0.2),

            nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1,pad_mode='pad'),      # state size. (512) x 6 x 6
            nn.BatchNorm2d(512,eps=1e-05),
            nn.LeakyReLU(0.2),
             
        )
        self.flatten = nn.Flatten()
        self.classifier = nn.SequentialCell(
            nn.Dense(512*feature_map_size*feature_map_size,1024),
            nn.LeakyReLU(0.2),
            nn.Dense(1024,1),                                   
            nn.Sigmoid()
        )
    def construct(self, x):
        out=self.features(x)
        out=self.flatten(out)
        out=self.classifier(out)
        return out

def get_discriminator(image_size,init_gain):
    """Return discriminator by args."""
    net =Discriminator(image_size)
    init_weights(net, 'normal', init_gain)
    return net



#network test
context.set_context(mode=context.PYNATIVE_MODE, device_id=6)
if __name__ == '__main__':
    shuru=Tensor(np.ones((16,3,96,96)),mstype.float32)
    D=get_discriminator(96,0.02)
    
    shuchu=D(shuru)
    print(shuchu)
    # grad=ops.GradOperation()
    # grads=grad(G)(shuru)
  

    