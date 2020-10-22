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
"""Operations for samplers."""

import numpy as np
from mindspore._checkparam import Rel, Validator as validator
from mindspore.common.tensor import Tensor
from .. import operations as P
from ...common import dtype as mstype


def uniform_candidate_sampler(true_classes, num_true, num_sampled, unique, range_max, seed=0):
    r"""
    This function samples a set of classes(sampled_candidates) from [0, range_max) based on uniform distribution.
    If unique=True, candidates are drawn without replacement, else unique=False with replacement.

    Args:
        true_classes (int): A tensor. The target classes with a tensor shape of (batch_size, num_true).
        num_true (int): The number of target classes in each training example.
        num_sampled (int): The number of classes to randomly sample. The **sampled_candidates** will have a shape
        of num_sampled. If unique=True, num_sampled must be less than or equal to range_max.
        unique (bool): Whether all sampled classes in a batch are unique.
        range_max (int): The number of possible classes.
        seed (int): Random seed, must be non-negative. Default: 0.

    Outputs:
        A tuple of 3 tensors.
        sampled_candidates: (int): The sampled_candidates is independent of the true classes. Shape: (num_sampled, ).
        true_expected_count: (float): The expected counts under the sampling distribution of each of true_classes.
        Shape: (batch_size, num_true).
        sampled_expected_count: (float): The expected counts under the sampling distribution of each of
        sampled_candidates. Shape: (num_sampled, ).

    Examples:
        >>> SampledCandidates, TrueExpectedCount, SampledExpectedCount = uniform_candidate_sampler(Tensor(np.array
        ([[1],[3],[4],[6],[3]], dtype=np.int32)), 1, 3, False, 4)
        [1, 1, 3], [[0.75], [0.75], [0.75], [0.75], [0.75]], [0.75, 0.75, 0.75]
    """
    validator.check_value_type("num_true", num_true, [int], "uniform_candidate_sampler")
    validator.check_value_type("num_sampled", num_sampled, [int], "uniform_candidate_sampler")
    validator.check_value_type("unique", unique, [bool], "uniform_candidate_sampler")
    validator.check_value_type("range_max", range_max, [int], "uniform_candidate_sampler")
    validator.check_value_type("seed", seed, [int], "uniform_candidate_sampler")
    validator.check("value of num_sampled", num_sampled, '', 0, Rel.GT, "uniform_candidate_sampler")
    if unique:
        validator.check('value of num_sampled', num_sampled, "value of range_max",
                        range_max, Rel.LE, "uniform_candidate_sampler")
    validator.check("value of seed", seed, '', 0, Rel.GE, "uniform_candidate_sampler")
    if num_true != true_classes.shape[1]:
        raise ValueError("num_true is not the same as true_classes.shape[1].")

    def _probability(range_max):
        return 1.0 / range_max

    def _helper(p, batch_size, counter):
        if batch_size == counter:
            return p * batch_size
        return -np.expm1(counter * np.log1p(-p))

    batch_size = true_classes.shape[0]
    sampled_candidates = np.zeros(num_sampled, dtype=np.int32)
    true_expected_count = np.zeros((batch_size * num_true), dtype=np.float32)
    sampled_expected_count = np.zeros(num_sampled, dtype=np.float32)
    UniformInt = P.UniformInt(seed=seed)
    counter = 0
    used_values = set()
    picked = 0
    sample = UniformInt((num_sampled,), Tensor(0, mstype.int32), Tensor(range_max, mstype.int32)).asnumpy().tolist()
    if unique:
        while picked < num_sampled:
            counter += 1
            if not sample:
                sample = UniformInt((num_sampled,), Tensor(0, mstype.int32), Tensor(range_max,
                                                                                    mstype.int32)).asnumpy().tolist()
            value = sample.pop()
            if value not in used_values:
                used_values.add(value)
                sampled_candidates[picked] = value
                picked += 1
    else:
        for i in range(num_sampled):
            sampled_candidates[i] = sample[i]
        counter = num_sampled
    true_size = batch_size * num_true
    for i in range(num_sampled):
        sampled_expected_count[i] = _helper(_probability(range_max), num_sampled, counter)
    for i in range(true_size):
        true_expected_count[i] = _helper(_probability(range_max), num_sampled, counter)
    sampled_candidates = Tensor(sampled_candidates, dtype=mstype.int32)
    true_expected_count = Tensor(true_expected_count.reshape(batch_size, num_true), dtype=mstype.float32)
    sampled_expected_count = Tensor(sampled_expected_count, dtype=mstype.float32)
    return (sampled_candidates, true_expected_count, sampled_expected_count)
