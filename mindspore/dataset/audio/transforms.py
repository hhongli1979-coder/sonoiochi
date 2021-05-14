#Copyright 2021 Huawei Technologies Co., Ltd
#
#Licensed under the Apache License, Version 2.0(the "License");
#you may not use this file except in compliance with the License.
#You may obtain a copy of the License at
#
#http:  // www.apache.org/licenses/LICENSE-2.0
#
#Unless required by applicable law or agreed to in writing, software
#distributed under the License is distributed on an "AS IS" BASIS,
#WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#See the License for the specific language governing permissions and
#limitations under the License.
"""
The module audio.transforms is inherited from _c_dataengine.
and is implemented based on  C++. It's a high performance module to
process audio. Users can apply suitable augmentations on audio data
to improve their training models.
"""
import mindspore._c_dataengine as cde
from ..transforms.c_transforms import TensorOperation
from .validators import check_allpass_biquad


class AllpassBiquad(TensorOperation):
    """
       Design two-pole all-pass filter for audio waveform of dimension of `(..., time)`

        Args:
            sample_rate (int): sampling rate of the waveform, e.g. 44100 (Hz),
                the value must be in the range (0, FLOAT_MAX_INTEGER) .
            central_freq (float): central frequency (in Hz),
                the value must be in the range (0, FLOAT_MAX_INTEGER) .
            Q(float, optional): https://en.wikipedia.org/wiki/Q_factor 
                Range: [0, 1] (Default=0.707).

        Examples:
            >>> import mindspore.dataset.audio.transforms as audio
            >>> import numpy as np
            >>> waveform = np.array([[2.716064453125e-03, 6.34765625e-03],[9.246826171875e-03, 1.0894775390625e-02]])
            >>> bandpass_biquad_op = audio.BandpassBiquad(44100, 200.0)
            >>> waveform_filtered = bandpass_biquad_op(waveform)

        References:
            https://www.w3.org/2011/audio/audio-eq-cookbook.html#APF
            
        """

    @check_allpass_biquad
    def __init__(self, sample_rate, central_freq, Q=0.707):
        self.sample_rate = sample_rate
        self.central_freq = central_freq
        self.Q = Q

    def parse(self):
        return cde.AllpassBiquadOperation(self.sample_rate, self.central_freq, self.Q)
