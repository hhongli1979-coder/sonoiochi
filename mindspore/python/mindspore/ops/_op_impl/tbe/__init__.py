# Copyright 2020-2022 Huawei Technologies Co., Ltd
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

"""tbe ops"""
from .super_bar_config import _call_super_bar_config
from .unsorted_segment_sum_ds import _unsorted_segment_sum_ds_tbe
from .reduce_mean import _reduce_mean_tbe
from .dynamic_gru_v2 import _dynamic_gru_v2_tbe
from .dynamic_rnn import _dynamic_rnn_tbe
from .space_to_batch import _space_to_batch_tbe
from .batch_to_space import _batch_to_space_tbe
from .resize_bilinear_grad import _resize_bilinear_grad_tbe
from .concat import _concat_tbe
from .scatter_nd import _scatter_nd_tbe
from .scatter_nd_ds import _scatter_nd_ds_tbe
from .bias_add_grad import _bias_add_grad_tbe
