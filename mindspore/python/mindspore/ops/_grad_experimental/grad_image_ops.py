# Copyright 2021-2022 Huawei Technologies Co., Ltd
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

"""image_ops"""

from mindspore import Tensor
from ...common import dtype as mstype
from .._grad.grad_base import bprop_getters
from ..composite.multitype_ops.zeros_like_impl import zeros_like
from ..operations.image_ops import CropAndResize
from ..operations.image_ops import CropAndResizeGradImage


@bprop_getters.register(CropAndResize)
def get_bprop_crop_and_resize(self):
    """Grad definition for `CropAndResize` operation."""
    allowed_types = [mstype.float16, mstype.float32, mstype.float64]

    def bprop(x, boxes, box_index, crop_size, out, dout):
        image_type = x.dtype
        if image_type not in allowed_types:
            T = mstype.float16
        else:
            T = image_type
        gradimage = CropAndResizeGradImage(T, method=self.method)
        image_size = Tensor(x.shape, dtype=mstype.int32)
        dimage = gradimage(dout, boxes, box_index, image_size)

        return (dimage, zeros_like(boxes), zeros_like(box_index), zeros_like(crop_size))

    return bprop
