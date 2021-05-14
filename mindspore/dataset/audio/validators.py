#Copyright 2021 Huawei Technologies Co., Ltd
#
#Licensed under the Apache License, Version 2.0(the "License");
#you may not use this file except in compliance with the License.
#You may obtain a copy of the License at
#
#http:  // www.apache.org/licenses/LICENSE-2.0
#
#Unless required by applicable law or agreed to in writing, software
#distributed under the License is distributed on an "AS IS" BASIS,
#WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#See the License for the specific language governing permissions and
#limitations under the License.
#== == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
"""
Validators for TensorOps.
"""
import numbers
from functools import wraps
import numpy as np
from mindspore._c_dataengine import TensorOp, TensorOperation

from mindspore.dataset.core.validator_helpers import check_value, check_uint8, FLOAT_MAX_INTEGER, check_pos_int32, check_pos_float32, \
    check_float32, check_2tuple, check_range, check_positive, INT32_MAX, parse_user_args, type_check, type_check_list, \
    check_c_tensor_op, UINT8_MAX, check_value_normalize_std, check_value_cutoff, check_value_ratio


def check_allpass_biquad_sample_rate(sample_rate):
    """Wrapper method to check the parameters of sample_rate."""
    if isinstance(sample_rate, int):
        check_value(sample_rate, (1, FLOAT_MAX_INTEGER),"sample_rate")
    else:
        raise TypeError("sample_rate should be a single integer.")


def check_allpass_biquad_central_freq(central_freq):
    """Wrapper method to check the parameters of central_freq."""
    if isinstance(central_freq, int) or isinstance(central_freq, float):
        check_value(central_freq, (1, FLOAT_MAX_INTEGER),"central_freq")
    else:
        raise TypeError("central_freq should be a single integer or float.")


def check_allpass_biquad_Q(Q):
    """Wrapper method to check the parameters of Q."""
    if isinstance(Q, int) or isinstance(Q, float):
        check_value(Q, [0, 1], "Q")
    else:
        raise TypeError("Q should be a single float.")


def check_allpass_biquad(method):
    """Wrapper method to check the parameters of CutMixBatch."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [sample_rate, central_freq, Q], _ = parse_user_args(
            method, *args, **kwargs)
        check_allpass_biquad_sample_rate(sample_rate)
        check_allpass_biquad_central_freq(central_freq)
        check_allpass_biquad_Q(Q)
        return method(self, *args, **kwargs)

    return new_method
