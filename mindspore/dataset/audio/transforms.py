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
import os
import re
import platform
import numpy as np

import mindspore._c_dataengine as cde

from ..transforms.c_transforms import TensorOperation
from .validators import check_Spectrogram




class Spectrogram(TensorOperation):

    @check_Spectrogram
    def __init__(self,n_fft=400,
                      win_length=0,
                      hop_length=0,
                      pad=0,
                      window="hanning",
                      power=2.0,
                      normalized=False,
                      wkwargs={}):
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.pad = pad
        self.window = window
        self.power = power
        self.normalized = normalized
        self.wkwargs = wkwargs

    def parse(self):
        return cde.SpectrogramOperation(self.n_fft,self.win_length,self.hop_length,self.pad,self.window,self.power,self.normalized,self.wkwargs)
