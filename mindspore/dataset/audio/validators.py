# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0(the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http:  // www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
"""
Validators for TensorOps.
"""
from functools import wraps

from mindspore.dataset.core.validator_helpers import check_value, FLOAT_MAX_INTEGER, parse_user_args

from numpy import string_


def check_createdct_n_mfcc(n_mfcc):
    """Wrapper method to check the parameters of n_mfcc."""
    if not isinstance(n_mfcc, int):
        raise TypeError("n_mfcc should be a single integer.")


def check_createdct_n_mels(n_mels):
    """Wrapper method to check the parameters of n_mels."""
    if not isinstance(n_mels, int):
        raise TypeError("n_mels should be a single integer.")


def check_createdct_norm(norm):
    """Wrapper method to check the parameters of norm."""
    if not isinstance(norm, str):
        raise TypeError("norm should be a string.")


def check_createdct(n_mfcc, n_mels, norm):
    check_createdct_n_mfcc(n_mfcc)
    check_createdct_n_mels(n_mels)
    check_createdct_norm(norm)
