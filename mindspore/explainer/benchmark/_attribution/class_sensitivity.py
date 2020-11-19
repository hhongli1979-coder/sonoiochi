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
"""Class Sensitivity."""

import mindspore as ms
import numpy as np

from .metric import LabelAgnosticMetric
from ... import _operators as ops
from ...explanation._attribution._attribution import Attribution
from ..._utils import calc_correlation

_Array = np.ndarray
_Explainer = Attribution
_Tensor = ms.Tensor


class ClassSensitivity(LabelAgnosticMetric):
    """
    Class sensitivity metric for attribution-based explanation.

    Class sensitivity computes the difference between saliency maps of highest output and lowest output. Reasonable
    explainer should generate different saliency maps for different labels.. For labels of highest confidence and low
    confidence, the saliency maps are expected to have low correlation and similarity. This metric return Pearson
    correlation measuring the relationship between highest-confidence saliency map and lowest-confidence saliency map.
    """

    def evaluate(self, explainer: _Explainer, inputs: _Tensor) -> _Array:
        """
        Evaluate class sensitivity on a single data sample.

        Args:
            explainer (Explanation): The explainer to be evaluated, see `mindspore.explainer.explanation`.
            inputs (Tensor): A data sample, a 4D tensor of shape :math:`(N, C, H, W)`.

        Returns:
            numpy.ndarray, 1D array of shape :math:`(N,)`, result of class sensitivity evaluated on `explainer`.

        Examples:
            >>> # init an explainer, the network should contain the output activation function.
            >>> gradient = Gradient(network)
            >>> x = ms.Tensor(np.random.rand(1, 3, 224, 224), ms.float32)
            >>> targets = 5
            >>> class_sensitivity = ClassSensitivity()
            >>> res = class_sensitivity.evaluate(gradient, x)
        """
        self._check_evaluate_param(explainer, inputs)

        outputs = explainer.model(inputs)

        max_confidence_label = ops.argmax(outputs)
        min_confidence_label = ops.argmin(outputs)

        max_confidence_saliency = explainer(inputs, max_confidence_label).asnumpy()
        min_confidence_saliency = explainer(inputs, min_confidence_label).asnumpy()

        correlation = calc_correlation(max_confidence_saliency[0].reshape(-1), min_confidence_saliency[0].reshape(-1))
        normalized_correlation = (correlation + 1) / 2
        return np.array([normalized_correlation], np.float)
