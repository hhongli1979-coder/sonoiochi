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
from .dynamic_gru_v2 import _dynamic_gru_v2_tbe
from .dynamic_rnn import _dynamic_rnn_tbe
from .space_to_batch import _space_to_batch_tbe
from .batch_to_space import _batch_to_space_tbe
from .scatter_nd import _scatter_nd_tbe
from .scatter_nd_ds import _scatter_nd_ds_tbe
from .bias_add_grad import _bias_add_grad_tbe
from .cast import _cast_tbe
from .cast_ds import _cast_ds_tbe
from .scatter_add import _scatter_add_tbe
from .scatter_add_ds import _scatter_add_ds_tbe
from .kl_div_loss import _kl_div_loss_tbe
from .kl_div_loss_ds import _kl_div_loss_ds_tbe
from .kl_div_loss_grad import _kl_div_loss_grad_tbe
from .unsorted_segment_min import _unsorted_segment_min_tbe
from .unsorted_segment_min_ds import _unsorted_segment_min_ds_tbe
from .unsorted_segment_max import _unsorted_segment_max_tbe
from .unsorted_segment_max_ds import _unsorted_segment_max_ds_tbe
