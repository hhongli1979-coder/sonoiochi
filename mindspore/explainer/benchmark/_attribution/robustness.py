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
"""Robustness."""

from typing import Optional, Union

import numpy as np

import mindspore as ms
from .metric import LabelSensitiveMetric
from ...explanation._attribution.perturbation.replacement import RandomPerturb
from ...explanation._attribution import Attribution

_Explainer = Attribution
_Label = Union[ms.Tensor, int]
_Tensor = ms.Tensor


class Robustness(LabelSensitiveMetric):

    def __init__(self, num_labels: int):
        super().__init__(num_labels)

        self._perturb = RandomPerturb()
        self._norm_ord = 'fro'
        self._num_perturbations = 100  # number of perturbations used in evluation
        self._num_samples_per_eval = 100
        self._threshold = 0.1

    def evaluate(self,
                 explainer: _Explainer,
                 inputs: _Tensor,
                 targets: _Label,
                 saliency: Optional[_Tensor] = None
                 ) -> _Tensor:

        self._check_evaluate_param(explainer, inputs, targets, saliency)

        inputs_np = inputs.asnumpy()
        if saliency is None:
            saliency = explainer(inputs, targets)
        saliency_np = saliency.asnumpy()
        norm = np.sqrt(np.sum(np.square(saliency_np), axis=tuple(range(1, len(saliency_np.shape)))))

        perturbations = []
        for x in inputs_np:
            x = np.expand_dims(x, axis=0)
            perturbations_per_input = []
            for i in range(self._num_perturbations):
                perturb_error = 1
                perturbation = None
                while perturb_error > self._threshold:
                    perturbation = self._perturb(x)
                    original_outputs = explainer.model(ms.Tensor(x, ms.float32)).asnumpy()
                    perturb_outputs = explainer.model(ms.Tensor(perturbation, ms.float32)).asnumpy()
                    perturb_error = np.linalg.norm(original_outputs - perturb_outputs)
                perturbations_per_input.append(perturbation)
            perturbations_per_input = np.vstack(perturbations_per_input)
            perturbations.append(perturbations_per_input)
        perturbations = np.stack(perturbations, axis=0)

        perturbations = np.reshape(perturbations, (-1,) + inputs_np.shape[1:])
        perturbations = ms.Tensor(perturbations, ms.float32)

        repeated_targets = np.repeat(targets.asnumpy(), repeats=self._num_perturbations, axis=0)
        repeated_targets = ms.Tensor(repeated_targets, ms.int32)
        saliency_of_perturbations = explainer(perturbations, repeated_targets)
        perturbations_saliency = saliency_of_perturbations.asnumpy()

        repeated_saliency = np.repeat(saliency_np, repeats=self._num_perturbations, axis=0)

        sensitivities = np.sum((repeated_saliency - perturbations_saliency) ** 2,
                               axis=tuple(range(1, len(repeated_saliency.shape))))
        max_sensitivity = np.max(sensitivities.reshape((norm.shape[0], -1)), axis=1) / norm
        max_sensitivity = ms.Tensor(max_sensitivity, ms.float32)
        return max_sensitivity
