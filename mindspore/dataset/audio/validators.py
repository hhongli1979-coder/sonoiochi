# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
# ==============================================================================
"""
General Validators.
"""
import inspect
from multiprocessing import cpu_count
import os
import numpy as np

import mindspore._c_dataengine as cde
from functools import wraps
from mindspore.dataset.core.validator_helpers import check_value, check_uint8, FLOAT_MAX_INTEGER, check_pos_float32, \
    check_float32, check_2tuple, check_range, check_positive, INT32_MAX, parse_user_args, type_check, type_check_list, \
    check_c_tensor_op, UINT8_MAX, check_value_normalize_std, check_value_cutoff, check_value_ratio

def check_Spectrogram(method):
    @wraps(method)
    def new_method(self, *args, **kwargs):
        [n_fft,win_length,hop_length,pad,window,power,normalized,wkwargs], _ = parse_user_args(method, *args, **kwargs)
        type_check(n_fft, (int,int), "n_fft")
        type_check(win_length, (int,int), "win_length")
        type_check(hop_length, (int,int), "hop_length")
        type_check(pad, (int,int), "pad")
        type_check(window, (str,str), "window")
        type_check(power, (int,float), "power")
        type_check(normalized, (bool,bool), "normalized")
        return method(self, *args, **kwargs)
    return new_method
