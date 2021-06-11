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
"""
The module audio.transforms is inherited from _c_dataengine.
and is implemented based on  C++. It's a high performance module to
process audio. Users can apply suitable augmentations on audio data
to improve their training models.
"""
import mindspore._c_dataengine as cde
from ..transforms.c_transforms import TensorOperation
from .validators import check_createdct


def CreateDct(n_mfcc, n_mels, norm):
    """
    Create a DCT transformation matrix with shape (``n_mels``, ``n_mfcc``),
    normalized depending on norm. 

    Args:
        n_mfcc (int): Number of mfc coefficients to retain
        n_mels (int): Number of mel filterbanks
        norm (str or None): Norm to use (either 'ortho' or None)

    Returns:
        Tensor: The transformation matrix, to be right-multiplied to
        row-wise data of size (``n_mels``, ``n_mfcc``).

    Examples:
    >>> import mindspore.dataset.audio.transforms as audio
    >>> import numpy as np
    >>> output = audio.CreateDct(100, 200, "None")
    """
    check_createdct(n_mfcc, n_mels, norm)
    return cde.CreateDct(n_mfcc, n_mels, norm).as_array()
