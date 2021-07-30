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
"""
The module audio.transforms is inherited from _c_dataengine.
"""

import mindspore._c_dataengine as cde
from ..transforms.c_transforms import TensorOperation
from .validators import check_compute_deltas
from ..vision.utils import Border


class AudioTensorOperation(TensorOperation):
    """
    Base class of Audio Tensor Ops
    """
    def parse(self):
        raise NotImplementedError(
            "AudioTensorOperation has to implement parse() method")


DE_C_BORDER_TYPE = {
    Border.CONSTANT: cde.BorderType.DE_BORDER_CONSTANT,
    Border.EDGE: cde.BorderType.DE_BORDER_EDGE,
    Border.REFLECT: cde.BorderType.DE_BORDER_REFLECT,
    Border.SYMMETRIC: cde.BorderType.DE_BORDER_SYMMETRIC
}


class ComputeDeltas(AudioTensorOperation):
    @check_compute_deltas
    def __init__(self, win_length: int = 5, pad_mode: Border = Border.EDGE):
        super().__init__()
        self.win_len = win_length
        self.pad_mode = pad_mode

    def parse(self):
        return cde.ComputeDeltasOperation(self.win_len,
                                          DE_C_BORDER_TYPE[self.pad_mode])
