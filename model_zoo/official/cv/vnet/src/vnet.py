"""VNet."""
import mindspore.nn as nn
import mindspore.ops
from mindspore import Tensor
from mindspore import dtype as mstype
from mindspore import context
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter
import numpy as np
from mindspore.common.initializer import initializer
from src.var_ini import default_recurisive_init

def ELUCons(elu, nchannels):
    if elu:
        return mindspore.ops.Elu()
    else:
        return nn.PReLU(nchannels)


class LUConv(nn.Cell):
    """
    relu, conv, bn
    """
    def __init__(self,
                 nchannels, elu):
        super(LUConv, self).__init__()
        self.relu = ELUCons(elu, nchannels)
        self.conv = nn.Conv3d(nchannels, nchannels, kernel_size=(5, 5, 5), pad_mode='pad', padding=2)
        self.bn = nn.BatchNorm3d(nchannels)

    def construct(self, x):
        out = self.relu(self.bn(self.conv(x)))
        return out


def _make_nConv(nchannels, depth, elu):
    layers = []
    if depth == 1:
        return LUConv(nchannels, elu)
    for _ in range(depth):
        layers.append(LUConv(nchannels, elu))
    return nn.SequentialCell(*layers)

class InputTransition(nn.Cell):
    def __init__(self, out_channels, elu):
        super(InputTransition, self).__init__()
        self.conv = nn.Conv3d(1, 16, kernel_size=(5, 5, 5), pad_mode='pad', padding=2)
        self.bn = nn.BatchNorm3d(16)
        self.relu = ELUCons(elu, 16)
        self.cat = mindspore.ops.Concat(axis=1)
        # self.add = mindspore.ops.Add()

    def construct(self, x):
        out = self.bn(self.conv(x))
        x16 = self.cat((x, x, x, x, x, x, x, x,
                        x, x, x, x, x, x, x, x))
        out = self.relu(mindspore.ops.tensor_add(out, x16))
        return out

class DownTransition(nn.Cell):
    def __init__(self, in_channels, nConvs, elu, dropout=False):
        super(DownTransition, self).__init__()
        out_channels = 2 * in_channels
        self.dropout = dropout
        self.down_conv = nn.Conv3d(in_channels, out_channels, kernel_size=(2, 2, 2), stride=2)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu1 = ELUCons(elu, out_channels)
        self.relu2 = ELUCons(elu, out_channels)
        self.dropout_op = nn.Dropout()
        self.ops = _make_nConv(out_channels, nConvs, elu)
        # self.add = mindspore.ops.Add()

    def construct(self, x):
        down = self.relu1(self.bn(self.down_conv(x)))
        if self.dropout:
            out = self.dropout_op(down)
        else:
            out = down
        out = self.ops(out)
        out = self.relu2(mindspore.ops.tensor_add(out, down))
        return out

class UpTransition(nn.Cell):
    def __init__(self, in_channels, out_channels, nConvs, elu, dropout=False):
        super(UpTransition, self).__init__()
        self.dropout = dropout
        self.up_conv = nn.Conv3dTranspose(in_channels, out_channels // 2, kernel_size=(2, 2, 2), stride=2)
        self.bn = nn.BatchNorm3d(out_channels // 2)
        self.relu1 = ELUCons(elu, out_channels // 2)
        self.relu2 = ELUCons(elu, out_channels)
        self.dropout_op1 = nn.Dropout()
        self.dropout_op2 = nn.Dropout()
        self.ops = _make_nConv(out_channels, nConvs, elu)
        # self.add = mindspore.ops.Add()
        self.cat = mindspore.ops.Concat(axis=1)

    def construct(self, x, skipx):
        if self.dropout:
            out = self.dropout_op1(x)
        else:
            out = x
        skipx_dropout = self.dropout_op2(skipx)
        # skipx_dropout = skipx
        out = self.relu1(self.bn(self.up_conv(out)))
        xcat = self.cat((out, skipx_dropout))
        out = self.ops(xcat)
        out = self.relu2(mindspore.ops.tensor_add(out, xcat))
        return out

class OutputTransition(nn.Cell):
    def __init__(self, in_channels, elu):
        super(OutputTransition, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, 2, kernel_size=(5, 5, 5), pad_mode='pad',padding=2)
        self.bn = nn.BatchNorm3d(2)
        self.conv2 = nn.Conv3d(2, 2, kernel_size=(3, 3, 3), pad_mode='pad',padding=1)
        self.relu = ELUCons(elu, 2)
        self.softmax = nn.Softmax(axis=1)
        self.transpose = mindspore.ops.Transpose()

    def construct(self, x):
        out = self.relu(self.bn(self.conv1(x)))
        out = self.conv2(out)
        B, C, X, Y, Z = out.shape
        # # out = self.transpose(out, (0, 2, 3, 4, 1))
        # # out = out.view(B*C*X*Y*Z // 2, 2)
        # # out = self.softmax(out)

        out = out.view(B, C, -1)
        out = self.softmax(out)
        out = out[:, 0, :].view(B, X, Y, Z)
        return out


class VNet(nn.Cell):
    def __init__(self, elu=True):
        super(VNet, self).__init__()
        self.in_tr = InputTransition(16, elu)
        self.down_tr32 = DownTransition(16, 1, elu)
        self.down_tr64 = DownTransition(32, 2, elu)
        self.down_tr128 = DownTransition(64, 3, elu, dropout=True)
        self.down_tr256 = DownTransition(128, 2, elu, dropout=True)
        self.up_tr256 = UpTransition(256, 256, 2, elu, dropout=True)
        self.up_tr128 = UpTransition(256, 128, 2, elu, dropout=True)
        self.up_tr64 = UpTransition(128, 64, 1, elu)
        self.up_tr32 = UpTransition(64, 32, 1, elu)
        self.out_tr = OutputTransition(32, elu)

        default_recurisive_init(self)

    # The network topology as described in the diagram
    # in the VNet paper
    # def __init__(self):
    #     super(VNet, self).__init__()
    #     self.in_tr =  InputTransition(16)
    #     # the number of convolutions in each layer corresponds
    #     # to what is in the actual prototxt, not the intent
    #     self.down_tr32 = DownTransition(16, 2)
    #     self.down_tr64 = DownTransition(32, 3)
    #     self.down_tr128 = DownTransition(64, 3)
    #     self.down_tr256 = DownTransition(128, 3)
    #     self.up_tr256 = UpTransition(256, 3)
    #     self.up_tr128 = UpTransition(128, 3)
    #     self.up_tr64 = UpTransition(64, 2)
    #     self.up_tr32 = UpTransition(32, 1)
    #     self.out_tr = OutputTransition(16)
    # out32 (4, 32, 64, 64, 32)
    # out64 (4, 64, 32, 32, 16)
    # out128 (4, 128, 16, 16, 8)
    # out256 (4, 256, 8, 8, 4)
    # out1 (4, 256, 16, 16, 8)
    # out2 (4, 128, 32, 32, 16)
    # out3 (4, 64, 64, 64, 32)
    # out4 (4, 32, 128, 128, 64)
    # out: (4, 2, 1048576) Float32


    def construct(self, x):
        out16 = self.in_tr(x)
        # params_dict = dict(self.in_tr.parameters_and_names())
        # for k, params in  params_dict.items():
        #     print(k)
        #     print(params.asnumpy()[0,0,0,...])
        #     break
        out32 = self.down_tr32(out16)
        # print('out32',out32.shape)
        out64 = self.down_tr64(out32)
        # print('out64',out64.shape)
        out128 = self.down_tr128(out64)
        # print('out128',out128.shape)
        out256 = self.down_tr256(out128)
        # print('out256',out256.shape)
        out = self.up_tr256(out256, out128)
        # params_dict1 = dict(self.up_tr256.parameters_and_names())
        # for k, params in  params_dict1.items():
        #     print(k)
        #     print(params.asnumpy()[0,0,0,...])
        #     break
        # print('out1',out.shape)
        out = self.up_tr128(out, out64)
        # print('out2',out.shape)
        out = self.up_tr64(out, out32)
        # print('out3',out.shape)
        out = self.up_tr32(out, out16)
        # print('out4',out.shape)
        out = self.out_tr(out)
        return out

class testnet(nn.Cell):
    def __init__(self, elu=True):
        super(testnet, self).__init__()
        self.in_tr = InputTransition(16, elu)
        self.conv = nn.Conv3d(16, 2, kernel_size=(5, 5, 5), pad_mode='pad', padding=2)

    def construct(self, x):
        out = self.in_tr(x)
        out = self.conv(out)
        return out

class testnet1(nn.Cell):
    def __init__(self, elu=True):
        super(testnet1, self).__init__()
        self.in_tr = InputTransition(16, elu)
        self.conv = nn.Conv3d(16, 1, kernel_size=(5, 5, 5), pad_mode='pad', padding=2)
        self.out_tr = OutputTransition(32, elu)
        self.down_tr32 = DownTransition(16, 1, elu, dropout=True)
        self.up_conv = nn.Conv3dTranspose(32, 32, kernel_size=(2, 2, 2), stride=2)
        

    def construct(self, x):
        out16 = self.in_tr(x)
        params_dict1 = dict(self.in_tr.parameters_and_names())
        for k, params in  params_dict1.items():
            print(k)
            print(params.asnumpy()[0,0,0,...])
            break
        out32 = self.down_tr32(out16)
        out32 = self.up_conv(out32)
        out = self.out_tr(out32)
        # B, C, X, Y, Z = out.shape
        params_dict = dict(self.out_tr.parameters_and_names())
        for k, params in  params_dict.items():
            print(k)
            print(params.asnumpy()[0,0,0,...])
            break
        return out
if __name__ == '__main__':

    input = Tensor(np.ones([4, 1, 64, 64, 32]), mindspore.float32)
    context.set_context(mode=context.PYNATIVE_MODE, enable_auto_mixed_precision=True,
                        device_target='Ascend', save_graphs=False, device_id=5)
    model = VNet()
    # print(model)
    params_dict = dict(model.parameters_and_names())
    # print(model.trainable_params())
    # print(model.untrainable_params())
    # for k, params in params_dict.items():
    #     print(params.asnumpy())
    #     exit()
    
    out = model(input)
    print('out:', out.shape, out.dtype)
