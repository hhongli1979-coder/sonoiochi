# Copyright 2021 Huawei Technologies Co., Ltd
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
validators for audio ops
"""

from functools import wraps
from mindspore.dataset.vision.utils import Border
import mindspore.common.dtype as mstype

import mindspore._c_dataengine as cde
from mindspore._c_expression import typing

from ..core.validator_helpers import parse_user_args, type_check, type_check_list, check_uint32, \
    INT32_MAX, check_value, check_positive, check_pos_int32



def check_compute_deltas(method):
    """Wrapper method to check the parameter of ComputeDeltas."""

    @wraps(method)
    def new_method(self,*args,**kwargs):
        [win_length,pad_mode],_=parse_user_args(method,*args,**kwargs)
        if not isinstance(pad_mode,Border):
            raise TypeError("wrong input type for pad_mode,should be Border")
        type_check(win_length,(int,),"win_length")
        check_value(win_length,(3,INT32_MAX),"win_length")
        return method(self,*args,**kwargs)
    return new_method
