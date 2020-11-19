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
"""Occlusion explainer."""

from typing import Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import as_strided

import mindspore as ms
from mindspore import nn
from .ablation import Ablation
from .replacement import Constant
from ..attribution import Attribution
from ...._utils import abs_max

_Array = np.ndarray
_Label = Union[int, ms.Tensor]
_Network = nn.Cell
_Tensor = ms.Tensor


def _view_as_windows(arr_in, window_size, stride):
    if not isinstance(arr_in, np.ndarray):
        raise TypeError("`arr_in` must be a numpy ndarray")

    arr_shape = np.array(arr_in.shape)
    window_size = np.array(window_size, dtype=arr_shape.dtype)

    if ((arr_shape - window_size) < 0).any():
        raise ValueError("`window_size` is too large")

    if ((window_size - 1) < 0).any():
        raise ValueError("`window_size` is too small")

    # -- build rolling window view
    slices = tuple(slice(None, None, st) for st in stride)
    window_strides = np.array(arr_in.strides)

    indexing_strides = arr_in[slices].strides

    win_indices_shape = (((np.array(arr_in.shape) - np.array(window_size))
                          // np.array(stride)) + 1)

    new_shape = tuple(list(win_indices_shape) + list(window_size))
    strides = tuple(list(indexing_strides) + list(window_strides))

    arr_out = as_strided(arr_in, shape=new_shape, strides=strides)
    return arr_out


class Occlusion(Attribution):
    """Occlusion."""

    def __init__(self, network: _Network):
        super().__init__(network)

        self._ablation = Ablation(perturb_mode='Deletion')
        self._aggregation_fn = abs_max
        self._get_replacement = Constant(base_value=0.0)

    def __call__(self, inputs: _Tensor, targets: _Label) -> _Tensor:
        self._verify_data(inputs, targets)

        inputs = inputs.asnumpy()
        targets = targets.asnumpy() if isinstance(targets, ms.Tensor) else np.array([targets] * inputs.shape[0], np.int)

        window_size = tuple([inputs.shape[1]] + [x % 7 if x > 7 else x for x in inputs.shape[2:]])
        strides = tuple([inputs.shape[1]] + [x // 7 if x > 7 else x for x in inputs.shape[2:]])

        original_outputs = self._model(ms.Tensor(inputs, ms.float32)).asnumpy()[np.arange(len(targets)), targets]

        total_attribution = np.zeros_like(inputs)
        weights = np.ones_like(inputs)
        masks = Occlusion._generate_masks(inputs, window_size, strides)
        num_perturbations = masks.shape[1]
        original_outputs_repeat = np.repeat(original_outputs, repeats=num_perturbations, axis=0)

        reference = self._get_replacement(inputs)
        occluded_inputs = self._ablation(inputs, reference, masks)
        targets_repeat = np.repeat(targets, repeats=num_perturbations, axis=0)
        occluded_outputs = self._model(ms.Tensor(occluded_inputs.reshape((-1, *inputs.shape[1:])))).asnumpy()[
            np.arange(len(targets_repeat)), targets_repeat]
        outputs_diff = original_outputs_repeat - occluded_outputs
        outputs_diff = outputs_diff.reshape(inputs.shape[0], -1)

        total_attribution += (
            outputs_diff.reshape(outputs_diff.shape + (1,) * (len(masks.shape) - 2)) * masks).sum(axis=1).clip(1e-6)
        weights += masks.sum(axis=1)

        attribution = self._aggregation_fn(ms.Tensor(total_attribution / weights))
        return attribution

    @staticmethod
    def _generate_masks(inputs: _Tensor, window_size: Tuple[int, ...], strides: Tuple[int, ...]) -> _Array:
        total_dim = np.prod(inputs.shape[1:]).item()
        template = np.arange(total_dim).reshape(inputs.shape[1:])
        indices = _view_as_windows(template, window_size, strides)
        num_perturbations = indices.reshape((-1,) + window_size).shape[0]
        indices = indices.reshape(num_perturbations, -1)

        mask = np.zeros((num_perturbations, total_dim), dtype=np.bool)
        for i in range(num_perturbations):
            mask[i, indices[i]] = True
        mask = mask.reshape((num_perturbations,) + inputs.shape[1:])

        masks = np.tile(mask, reps=(inputs.shape[0],) + (1,) * len(mask.shape))
        return masks
