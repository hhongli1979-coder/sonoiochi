# Copyright 2024 Huawei Technologies Co., Ltd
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

"""Op precision interfaces."""

from mindspore._c_expression import OpPrecisionConf

def matmul_allow_tf32(value):
    '''
    todo
    '''
    is_enable = "1" if value else "0"
    OpPrecisionConf.get_instance().matmul_allow_tf32(is_enable)

def conv_allow_tf32():
    '''
    todo
    '''
    is_enable = "1" if value else "0"
    OpPrecisionConf.get_instance().conv_allow_tf32(is_enable)

