# Copyright 2020 Huawei Technologies Co., Ltd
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
"""SWAG""" 

import mindspore
import mindspore.nn as nn
from mindspore.common.parameter import ParameterTuple
import mindspore.common.dtype as mstype
from mindspore._checkparam import Validator as validator
from mindspore.common.tensor import Tensor
import mindspore.ops as ops
import math
import numpy as np
from mindspore.nn.probability.zhusuan.utils import check_type

class SWAG(nn.Cell):
    r"""
    Implements Stochastic Weight Averaging-Gaussian (SWAG)

    Check more details in: https://proceedings.neurips.cc/paper/2019/file/118921efba23fc329e6560b27861f0c2-Paper.pdf

    Args:
        base (Cell): The base network for SWAG.
        max_num_models (Int): Max number of models stored by SWAG to estimate covariance matrix.
        cov_mat (Bool): Whether to use covariance matrix.(If False, perform SWAG-Diagnal only)

    Inputs:
        inputs: The data used to forward the base network.

    """

    def __init__(self, base, max_num_models=0, cov_mat=True):
        super(SWAG, self).__init__()

        check_type('max_num_models', max_num_models, int)
        check_type('cov_mat', max_num_models, bool)

        self.base = base
        self.max_num_models = max_num_models
        self.cov_mat = cov_mat
        self.var_clamp = 1e-30
        self.n_models = 0.0
        self.params = ParameterTuple(base.trainable_params())
        
        self.zeros_like = ops.ZerosLike()
        self.ones_like = ops.OnesLike()
        self.sqrt = ops.Sqrt()
        self.zeros = ops.Zeros()
        self.size = ops.Size()
        self.concat_0 = ops.Concat(0)
        self.concat_1 = ops.Concat(1)
        self.matmul = ops.MatMul()
        self.unsqueeze = ops.ExpandDims()
        self.squeeze_1 = ops.Squeeze(1)

        self.mean = [self.zeros(param.shape, param.dtype) for param in self.params]
        self.sq_mean = [self.zeros(param.shape, param.dtype) for param in self.params]
        self.cov_mat_sqrt = [self.zeros((0, self.size(param)), param.dtype) for param in self.params]

    def flatten(self, lst):
        tmp = [i.view(-1, 1) for i in lst]
        return self.concat_0(tmp).view(-1)


    def unflatten_like(self, vector, likeTensorList):
        # Takes a flat Tensor and unflattens it to a list of Tensors shaped like likeTensorList
        outList = []
        i = 0
        for tensor in likeTensorList:
            n = self.size(tensor)
            outList.append(vector[:, i : i + n].view(tensor.shape))
            i += n
        return outList

    def collect_model(self, base_model):
        for mean_param, sq_mean_param, cov_mat_sqrt_param, base_param in zip(self.mean, self.sq_mean, self.cov_mat_sqrt, base_model.trainable_params()):
            mean_param.assign_value(mean_param * self.n_models / (self.n_models + 1.0) + base_param / (self.n_models + 1.0))
            sq_mean_param.assign_value(sq_mean_param * self.n_models / (self.n_models + 1.0) + base_param ** 2 / (self.n_models + 1.0))
            dev = (base_param - mean_param).view(-1, 1)
            cov_mat_sqrt_param.assign_value(self.concat_0((cov_mat_sqrt_param, dev.T)))
            if (self.n_models + 1.0) > self.max_num_models:
                cov_mat_sqrt_param.assign_value(cov_mat_sqrt_param[1:, :])

        self.n_models += 1.0

    # prepare mean, variance, square root of covariance matrix for sampling
    def sample_prepare(self, scale=0.5):
        check_type('scale', scale, float)
        self.scale_sqrt = scale ** 0.5

        mean_list = []
        sq_mean_list = []
        cov_mat_sqrt_list = []

        for mean_param, sq_mean_param, cov_mat_sqrt_param in zip(self.mean, self.sq_mean, self.cov_mat_sqrt):
            mean_list.append(mean_param)
            sq_mean_list.append(sq_mean_param)
            cov_mat_sqrt_list.append(cov_mat_sqrt_param)

        mean = self.flatten(mean_list)
        self.mean_flat = mean
        sq_mean = self.flatten(sq_mean_list)
        var = self.sqrt(mindspore.ops.clip_by_value(sq_mean - mean ** 2, self.var_clamp, math.inf))
        self.var = var
        cov_mat_sqrt = self.concat_1(cov_mat_sqrt_list)
        self.cov_mat_sqrt_flat = cov_mat_sqrt

    def sample_one(self):
        var_sample = self.var * Tensor(np.random.randn(self.var.shape[0]))

        cov_sample = self.squeeze_1(self.matmul(self.cov_mat_sqrt_flat.T,
            Tensor(np.random.randn(self.cov_mat_sqrt_flat.shape[0], 1), mstype.float32))
        )
        cov_sample /= (self.max_num_models - 1) ** 0.5
        
        if self.cov_mat:
            rand_sample = var_sample + cov_sample
        else:
            rand_sample = var_sample

        # update sample with mean and scale
        sample = self.mean_flat + self.scale_sqrt * rand_sample
        sample = self.unsqueeze(sample, 0)
        sample.set_dtype(mstype.float32)

        # unflatten new sample like the mean sample
        samples_list = self.unflatten_like(sample, self.mean)

        # update params with sample
        for param, sample in zip(self.params, samples_list):
            param.set_data(sample)

    def reset_bn(self, module):
        if issubclass(module.__class__, nn.layer.normalization._BatchNorm):
            module.moving_mean = self.zeros_like(module.moving_mean)
            module.moving_variance = self.ones_like(module.moving_variance)

    def _get_momenta(self, module, momenta):
        if issubclass(module.__class__, nn.layer.normalization._BatchNorm):
            momenta[module] = module.momentum


    def _set_momenta(self, module, momenta):
        if issubclass(module.__class__, nn.layer.normalization._BatchNorm):
            module.momentum = momenta[module]

    def bn_update(self, train_iterator):
        """
            BatchNorm buffers update (if any).
            Performs 1 epochs to estimate buffers average using train dataset.

            :param loader: train dataset loader for buffers average estimation.
            :param model: model being update
            :return: None
        """
        self.add_flags_recursive(training=True)
        momenta = {}
        for _, cell in self.base.cells_and_names():
            self.reset_bn(cell)
            self._get_momenta(cell, momenta)
        n = 0

        for input, _ in train_iterator:
            b = input.shape[0]
            momentum = b / (n + b)
            for module in momenta.keys():
                module.momentum = momentum
            self.base(input)
            n += b
        for _, cell in self.base.cells_and_names():
            self._set_momenta(cell, momenta)
        self.add_flags_recursive(training=False)

    def construct(self, input):
        return self.base(input)