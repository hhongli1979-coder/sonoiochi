# Copyright 2019 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import numpy as np
import math
from collections import OrderedDict
# import mindspore
from mindspore import Tensor, _checkparam
import mindspore.nn as nn
import mindspore.context as context
from mindspore._checkparam import ParamValidator as validator
from mindspore.nn import TrainOneStepCell, WithLossCell
from mindspore.nn.optim import Momentum
from mindspore.nn.optim.optimizer import Optimizer, run_opt, apply_decay, grad_scale
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops.primitive import Primitive, prim_attr_register, PrimitiveWithInfer
from mindspore.ops._grad.grad_base import bprop_getters
from mindspore.common.api import ms_function
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter, ParameterTuple
import mindspore.common.dtype as mstype
from mindspore.communication.management import init
from mindspore.nn.layer import Conv2dBatchNormQuant

context.set_context(mode=context.GRAPH_MODE, save_graphs=False, backend_policy="ms", device_target="GPU")

import torch
import torch.nn.functional
import torch.nn.parameter


class Torch_ConvBn(torch.nn.Module):
    def __init__(self, inp, oup, kernel_size, stride, pad, is_relu, eps, momentum, weight_init=None, bias_init=None,
                 beta_init=None, gamma_init=None, mean_init=None, var_init=None, group=1
                 ):
        super(Torch_ConvBn, self).__init__()
        self.stride = stride
        self.padding = pad
        self.dilation = 1
        self.groups = group
        self.eps = eps
        self.momentum = momentum
        self.weight = torch.nn.parameter.Parameter(torch.from_numpy(weight_init), requires_grad=True)
        self.beta = torch.nn.parameter.Parameter(torch.from_numpy(beta_init), requires_grad=True)
        self.gamma = torch.nn.parameter.Parameter(torch.from_numpy(gamma_init), requires_grad=True)
        self.mean = torch.nn.parameter.Parameter(torch.from_numpy(mean_init), requires_grad=False)
        self.var = torch.nn.parameter.Parameter(torch.from_numpy(var_init), requires_grad=False)

    def forward(self, x, freeze):
        conv_o = torch.nn.functional.conv2d(x, self.weight, None, self.stride,
                                            self.padding, self.dilation, self.groups)
        batch_mean = torch.mean(conv_o, dim=[0, 2, 3])
        batch_var = torch.var(conv_o, dim=[0, 2, 3], unbiased=False)
        batch_std = torch.sqrt(batch_var + self.eps)
        running_mean = self.mean
        running_std = torch.sqrt(self.var + self.eps)
        weight1 = self.weight * batch_std.reshape([-1, 1, 1, 1]) / running_std.reshape([-1, 1, 1, 1])
        weight2 = weight1 * self.gamma.reshape([-1, 1, 1, 1]) / batch_std.reshape([-1, 1, 1, 1])
        conv_2 = torch.nn.functional.conv2d(x, weight2, None, self.stride,
                                            self.padding, self.dilation, self.groups)
        if not freeze:
            out = conv_2 * running_std.reshape(1, -1, 1, 1) / batch_std.reshape(1, -1, 1, 1)
        else:
            out = conv_2 + (self.gamma * (batch_mean / batch_std - running_mean / running_std)).reshape(1, -1, 1, 1)
        out = out + (self.beta - self.gamma * batch_mean / batch_std).reshape(1, -1, 1, 1)
        return out


class nn_Sequential(nn.Cell):
    r"""A sequential container.

        model = nn.Sequential(
                  nn.Conv2d(1,20,5),
                  nn.ReLU(),
                  nn.Conv2d(20,64,5),
                  nn.ReLU()
                )
    """

    def __init__(self, *args):
        super(nn_Sequential, self).__init__()

        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self.insert_child_to_cell(key, module)
        else:
            for idx, module in enumerate(args):
                self.insert_child_to_cell('child' + str(idx), module)

        self.child_num = len(args)
        for i in range(self.child_num):
            self.__dict__['child' + str(i)] = args[i]
        for i in range(self.child_num, 51):
            self.__dict__['child' + str(i)] = None

    def __len__(self):
        return len(self._cells)

    def construct(self, input):
        if self.child_num == 0:
            return input

        out = self.child0(input)
        if self.child_num > 1:
            out = self.child1(out)
        if self.child_num > 2:
            out = self.child2(out)
        if self.child_num > 3:
            out = self.child3(out)
        if self.child_num > 4:
            out = self.child4(out)
        if self.child_num > 5:
            out = self.child5(out)
        if self.child_num > 6:
            out = self.child6(out)
        if self.child_num > 7:
            out = self.child7(out)
        if self.child_num > 8:
            out = self.child8(out)
        if self.child_num > 9:
            out = self.child9(out)
        if self.child_num > 10:
            out = self.child10(out)
        if self.child_num > 11:
            out = self.child11(out)
        if self.child_num > 12:
            out = self.child12(out)
        if self.child_num > 13:
            out = self.child13(out)
        if self.child_num > 14:
            out = self.child14(out)
        if self.child_num > 15:
            out = self.child15(out)
        if self.child_num > 16:
            out = self.child16(out)
        if self.child_num > 17:
            out = self.child17(out)
        if self.child_num > 18:
            out = self.child18(out)
        if self.child_num > 19:
            out = self.child19(out)
        if self.child_num > 20:
            out = self.child20(out)
        if self.child_num > 21:
            out = self.child21(out)
        if self.child_num > 22:
            out = self.child22(out)
        if self.child_num > 23:
            out = self.child23(out)
        if self.child_num > 24:
            out = self.child24(out)
        if self.child_num > 25:
            out = self.child25(out)
        if self.child_num > 26:
            out = self.child26(out)
        if self.child_num > 27:
            out = self.child27(out)
        if self.child_num > 28:
            out = self.child28(out)
        if self.child_num > 29:
            out = self.child29(out)
        if self.child_num > 30:
            out = self.child30(out)
        if self.child_num > 31:
            out = self.child31(out)
        if self.child_num > 32:
            out = self.child32(out)
        if self.child_num > 33:
            out = self.child33(out)
        if self.child_num > 34:
            out = self.child34(out)
        if self.child_num > 35:
            out = self.child35(out)
        if self.child_num > 36:
            out = self.child36(out)
        if self.child_num > 37:
            out = self.child37(out)
        if self.child_num > 38:
            out = self.child38(out)
        if self.child_num > 39:
            out = self.child39(out)
        if self.child_num > 40:
            out = self.child40(out)
        if self.child_num > 41:
            out = self.child41(out)
        if self.child_num > 42:
            out = self.child42(out)
        if self.child_num > 43:
            out = self.child43(out)
        if self.child_num > 44:
            out = self.child44(out)
        if self.child_num > 45:
            out = self.child45(out)
        if self.child_num > 46:
            out = self.child46(out)
        if self.child_num > 47:
            out = self.child47(out)
        if self.child_num > 48:
            out = self.child48(out)
        if self.child_num > 49:
            out = self.child49(out)
        if self.child_num > 50:
            out = self.child50(out)
        return out


def conv_bn(inp, oup, kernel, stride, padding, is_relu, weight_init, bias_init, beta_init, gamma_init,
            mean_init, var_init, eps, momentum):
    if is_relu:
        return nn_Sequential(
            nn.Conv2d(inp, oup, kernel_size=kernel, stride=stride, pad_mode="pad", padding=padding, has_bias=False,
                      weight_init=weight_init, bias_init=bias_init),
            nn.BatchNorm2d(oup, eps=eps, momentum=momentum, beta_init=beta_init, gamma_init=gamma_init,
                           moving_mean_init=mean_init, moving_var_init=var_init),
            nn.ReLU()
        )
    else:
        return nn_Sequential(
            nn.Conv2d(inp, oup, kernel_size=kernel, stride=stride, pad_mode="pad", padding=padding, has_bias=False,
                      weight_init=weight_init, bias_init=bias_init),
            nn.BatchNorm2d(oup, eps=eps, momentum=momentum, beta_init=beta_init, gamma_init=gamma_init,
                           moving_mean_init=mean_init, moving_var_init=var_init)
        )


def conv_net(inp, oup, kernel, stride, padding, is_relu, weight_init, bias_init, beta_init, gamma_init,
             mean_init, var_init, eps, momentum):
    if is_relu:
        return nn_Sequential(
            nn.Conv2d(inp, oup, kernel_size=kernel, stride=stride, pad_mode="pad", padding=padding, has_bias=False,
                      weight_init=weight_init, bias_init=bias_init),
            nn.ReLU()
        )
    else:
        return nn_Sequential(
            nn.Conv2d(inp, oup, kernel_size=kernel, stride=stride, pad_mode="pad", padding=padding, has_bias=False,
                      weight_init=weight_init, bias_init=bias_init),
        )


class Conv_bn(nn.Cell):
    def __init__(self, inp, oup, kernel_size, stride, pad, is_relu, eps, momentum, weight_init=None, bias_init=None,
                 beta_init=None, gamma_init=None, mean_init=None, var_init=None, group=1
                 ):
        super(Conv_bn, self).__init__()
        self.is_relu = is_relu
        self.conv = nn.Conv2d(inp, oup, kernel_size=kernel_size, stride=stride, pad_mode="pad", padding=pad,
                              group=group,
                              has_bias=False,
                              weight_init=weight_init, bias_init=bias_init)
        self.bn = nn.BatchNorm2d(oup, eps=eps, momentum=momentum, beta_init=beta_init, gamma_init=gamma_init,
                                 moving_mean_init=mean_init, moving_var_init=var_init)
        self.relu = P.ReLU()

    def construct(self, x):
        out1 = self.conv(x)
        out = self.bn(out1)
        if self.is_relu:
            out = self.relu(out)
        return out, out1

class ConvBNQuant(nn.Cell):
    def __init__(self, inp, oup, kernel_size, stride, pad, is_relu, weight_init=None, bias_init=None,
                 beta_init=None, gamma_init=None, mean_init=None, var_init=None,
                 ):
        super(ConvBNQuant, self).__init__()
        self.stride = stride
        self.is_relu = is_relu
        self.conv = P.Conv2D(out_channel=oup,
                             kernel_size=kernel_size,
                             mode=1,
                             pad_mode='pad',
                             pad=pad,
                             stride=stride,
                             dilation=1,
                             group=1)

        if weight_init == None:
            self.weight = Parameter(initializer('normal', [oup, inp, *kernel_size]), name='weight')
        else:
            self.weight = Parameter(weight_init, name='weight')
        if gamma_init == None:
            self.gamma = Parameter(initializer('ones', [oup, ]), name='gamma')
        else:
            self.gamma = Parameter(gamma_init, name='gamma')
        if beta_init == None:
            self.beta = Parameter(initializer('zeros', [oup, ]), name='beta')
        else:
            self.beta = Parameter(beta_init, name='beta')
        if mean_init == None:
            self.global_mean = Parameter(initializer('zeros', [oup,]), name='global_mean')
        else:
            self.global_mean = Parameter(mean_init, name='global_mean')
        if var_init == None:
            self.global_var = Parameter(initializer('ones', [oup,]), name='global_var')
        else:
            self.global_var = Parameter(var_init, name='global_var')
        self.step = Parameter(initializer('normal', [1], dtype=mstype.int32), name='step')
        self.batchnorm_fold = P.BatchNormFold(freeze_bn=10)
        self.correct_mul = P.CorrectionMul()
        self.mul_fold = P.MulFold()
        self.fake_quant = P.FakeQuantWithMinMax()
        self.fake_quant1 = P.FakeQuantWithMinMax(update_step=True)
        self.correct_mul1 = P.ConvMul()
        self.correct_add = P.CorrectionAdd()
        self.add_fold = P.AddFold()
        self.relu = P.ReLU()

    def construct(self, x, step):
        beta = self.beta
        gamma = self.gamma
        gmean = self.global_mean
        gvar = self.global_var
        out = self.conv(x, self.weight)
        batch_mean, batch_var, running_mean, running_var = self.batchnorm_fold(out, gmean, gvar, step)
        # batch_mean, batch_var, running_mean, running_var = gmean, gvar, gmean, gvar

        # BN fold1
        weight = self.correct_mul(self.weight, batch_var, running_var)
        weight = self.mul_fold(self.weight, running_var, gamma)
        # weight = self.fake_quant(weight, self.weight_min, self.weight_max, self.step)

        out = self.conv(x, weight)

        # BN fold2
        out = self.correct_mul1(out, batch_var, running_var, self.step)
        out = self.correct_add(out, gamma, batch_var, batch_mean, running_var, running_mean, step)
        out = self.add_fold(out, beta, gamma, batch_var, batch_mean)
        if self.is_relu:
            out = self.relu(out)
        # out = self.fake_quant1(out, self.feature_min, self.feature_max, self.step)
        return out, weight, beta, gamma, batch_mean, batch_var, running_mean, running_var


def conv_quant(*args):
    batch_size = 1
    input_size = 24
    inp, oup, group, kernel_size, stride, pad, is_relu, freeze = args
    eps = 1e-12
    momentum = 0.1
    freeze_bn = 10
    weight_init = np.random.uniform(-1, 1, size=[oup, inp // group, *kernel_size]).astype(
        'float32')  # np.ones([oup, inp, *kernel_size], dtype=np.float32)#
    bias_init = np.zeros([batch_size, inp, input_size, input_size], dtype=np.float32)
    beta_init = np.random.uniform(1, 10, size=[oup]).astype('float32')  # np.zeros([oup], dtype=np.float32)#
    gamma_init = np.random.uniform(-1, 1, size=[oup]).astype('float32')  # np.ones([oup], dtype=np.float32)#
    mean_init = np.random.uniform(-1, 1, size=[oup]).astype('float32')  # np.zeros([oup], dtype=np.float32)#
    var_init = np.random.uniform(1, 10, size=[oup]).astype(
        'float32')  # np.array([2]*oup).astype('float32')#np.ones([oup], dtype=np.float32)#
    if not freeze:
        freeze_bn = 10
    else:
        freeze_bn = 0

    torch_net = Torch_ConvBn(inp, oup, kernel_size, stride, pad, is_relu=is_relu, eps=eps,
                             momentum=momentum, weight_init=weight_init,
                             beta_init=beta_init,
                             gamma_init=gamma_init, mean_init=mean_init,
                             var_init=var_init, group=group)
    torch_net = torch_net.cuda()

    net = Conv2dBatchNormQuant(inp, oup, kernel_size, stride, "pad", pad, eps=eps,
                                         momentum=momentum, freeze_bn=freeze_bn, weight_init=Tensor(weight_init),
                                         beta_init=Tensor(beta_init),
                                         gamma_init=Tensor(gamma_init), mean_init=Tensor(mean_init),
                                         var_init=Tensor(var_init), group=group)

    data_np = np.random.uniform(size=(batch_size, inp, input_size, input_size)).astype(
        np.float32)  # np.ones([batch_size, inp, input_size, input_size], dtype=np.float32)#
    data = Tensor(data_np)
    torch_outs = torch_net(torch.from_numpy(data_np).cuda(), freeze)
    # out = net(data, Tensor(step))
    net.set_train()
    outs = net(data)

    # unfold result
    # net_gnd = conv_bn(inp, oup, kernel_size[0], stride, pad, is_relu, Tensor(weight_init), Tensor(bias_init),
    #                   Tensor(beta_init), Tensor(gamma_init), Tensor(mean_init), Tensor(var_init), eps, momentum)
    net_gnd = Conv_bn(inp, oup, kernel_size, stride, pad, is_relu, eps, momentum, weight_init=Tensor(weight_init),
                      bias_init=Tensor(bias_init), beta_init=Tensor(beta_init), gamma_init=Tensor(gamma_init),
                      mean_init=Tensor(mean_init), var_init=Tensor(var_init), group=group)
    net_gnd.set_train(not freeze)
    out_gnd, out1_gnd = net_gnd(data)
    # net_gnd1 = conv_net(inp, oup, kernel_size[0], stride, is_relu, Tensor(weight_init), Tensor(bias_init),
    #                   Tensor(beta_init), Tensor(gamma_init), Tensor(mean_init), Tensor(var_init))
    # out_gnd1 = net_gnd1(data)

    print(outs.asnumpy().flatten()[0:10], outs.asnumpy().flatten()[-10:-1])
    print(out_gnd.asnumpy().flatten()[0:10], out_gnd.asnumpy().flatten()[-10:-1])
    print(torch_outs.cpu().detach().numpy().flatten()[0:10], torch_outs.cpu().detach().numpy().flatten()[-10:-1])
    assert np.allclose(outs.asnumpy(), out_gnd.asnumpy(), rtol=1.e-6, atol=1.e-6)
    assert np.allclose(torch_outs.cpu().detach().numpy(), out_gnd.asnumpy(), rtol=1.e-6, atol=1.e-6)


def test_conv2d_bnfold1():
    # inp, oup, group, kernel_size, stride, pad, is_relu, freeze
    conv_quant(3, 16, 1, (1, 1), 1, 0, False, False)


def test_conv2d_bnfold2():
    # inp, oup, group, kernel_size, stride, pad, is_relu, freeze
    conv_quant(3, 16, 1, (3, 3), 1, 0, False, False)


def test_conv2d_bnfold3():
    # inp, oup, group, kernel_size, stride, pad, is_relu, freeze
    conv_quant(3, 16, 1, (3, 3), 1, 0, False, True)


def test_conv2d_bnfold4():
    # inp, oup, group, kernel_size, stride, pad, is_relu, freeze
    conv_quant(3, 3, 3, (3, 3), 1, 0, False, False)


def test_conv2d_bnfold5():
    # inp, oup, group, kernel_size, stride, pad, is_relu, freeze
    conv_quant(3, 3, 3, (3, 3), 1, 0, False, True)


test_conv2d_bnfold1()