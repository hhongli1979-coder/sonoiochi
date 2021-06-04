# Copyright 2019-2021 Huawei Technologies Co., Ltd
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
# ==============================================================================import numbers
from functools import wraps
import numpy as np
from mindspore._c_dataengine import TensorOp, TensorOperation

from mindspore.dataset.core.validator_helpers import check_value, check_uint8, FLOAT_MAX_INTEGER, check_pos_float32, \
    check_float32, check_2tuple, check_range, check_positive, INT32_MAX, parse_user_args, type_check, type_check_list, \
    check_c_tensor_op, UINT8_MAX, check_value_normalize_std, check_value_cutoff, check_value_ratio

"""Validators for TensorOps.
"""
def check_lowpass_biquad(method):
    """Wrapper method to check the parameters of example operation."""
    @wraps(method)

    def new_method(self, *args, **kwargs):
        [sample_rate, cutoff_freq, Q], _ = parse_user_args(method, *args, **kwargs)
        type_check(sample_rate, (int,), "sample_rate")
        type_check(cutoff_freq, (int, float), "cutoff_freq")
        type_check(Q, (int, float), "Q")
        # check_positive(sample_rate, "sample_rate")
        # check_positive(cutoff_freq, "cutoff_freq")

        return method(self, *args, **kwargs)
        
    return new_method