import mindspore.nn as nn
import mindspore.ops as ops
import mindspore as ms
from mindspore import context
import mindspore.ops as ops
import math
from mindspore import Tensor
import numpy as np
import mindspore.common.dtype as mstype
from src.util.util import init_weights



       
class ResidualBlock(nn.Cell):                                                                               
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1,padding=1,has_bias=True,pad_mode='pad')
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3,stride=1, padding=1,has_bias=True,pad_mode='pad')
        self.bn2 = nn.BatchNorm2d(channels)

    def construct(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        return out + x

class SubpixelConvolutionLayer(nn.Cell):
    def __init__(self, channels):
        super(SubpixelConvolutionLayer, self).__init__()
        self.conv = nn.Conv2d(channels, channels * 4 , kernel_size=3, stride=1,padding=1,has_bias=True,pad_mode='pad')
        self.pixel_shuffle = ops.DepthToSpace(2)
        self.prelu = nn.PReLU(channels)

    def construct(self, x):
        out = self.conv(x)
        out = self.pixel_shuffle(out)
        out = self.prelu(out)
        return out

class Generator(nn.Cell):
    def __init__(self, upscale_factor):
        
        super(Generator, self).__init__()
        # Calculating the number of subpixel convolution layers.
        num_subpixel_convolution_layers = int(math.log(upscale_factor, 2))
        # First layer.
        self.conv1 = nn.SequentialCell(
           nn.Conv2d(3, 64, kernel_size=9,stride=1, padding=4,has_bias=True,pad_mode='pad'),
           nn.PReLU(channel=64)
        )
        
        #   16 Residual blocks
        trunk=[]
        for _ in range(16):                            
            trunk.append(ResidualBlock(64))
        self.trunk=nn.SequentialCell(*trunk)

        #  Second conv layer post residual blocks.
        self.conv2=nn.SequentialCell(                   
            nn.Conv2d(64, 64, kernel_size=3,stride=1,padding=1,has_bias=True,pad_mode='pad'),
            nn.PReLU(channel=64)     
            #nn.BatchNorm2d(64)        
        )

        # 2 Sub-pixel convolution layers.
        subpixel_conv_layers = []                       
        for _ in range(num_subpixel_convolution_layers):
            subpixel_conv_layers.append(SubpixelConvolutionLayer(64))
        self.subpixel_conv = nn.SequentialCell(*subpixel_conv_layers)

        # Final output layer.
        # self.conv3 = nn.Conv2d(64,3,kernel_size=3,stride=1, padding=1,has_bias=True,pad_mode='pad')    
        self.conv3 = nn.Conv2d(64,3,kernel_size=9,stride=1, padding=4,has_bias=True,pad_mode='pad')       
        self.tanh=nn.Tanh()
    def construct(self, x):
        conv1=self.conv1(x)
        trunk=self.trunk(conv1)
        conv2=self.conv2(trunk)
        out=conv1+conv2
        out=self.subpixel_conv(out)
        out=self.conv3(out)
        out=self.tanh(out)
        return out
def get_generator(upscale_factor,init_gain):
    """Return discriminator by args."""
    net =Generator(upscale_factor)
    init_weights(net, 'normal', init_gain)
    return net 
# network test 
context.set_context(mode=context.PYNATIVE_MODE, device_id=2)
if __name__ == '__main__':
    shuru=Tensor(np.ones((16,3,24,24)),mstype.float32)
    G=get_generator(4,0.02)
   # y=G(shuru)
    print(G)
    
