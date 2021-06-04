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
The module audio.transforms is inherited from _c_dataengine.
and is implemented based on  C++. It's a high performance module to
process audio. Users can apply suitable augmentations on audio data
to improve their training models.
"""
import mindspore._c_dataengine as cde
from ..transforms.c_transforms import TensorOperation
from .validators import check_detect_pitch_frequency


class DetectPitchFrequency(TensorOperation):
    """
    Detect pitch frequency.
    It is implemented using normalized cross-correlation function and median smoothing.

    Args:
        sample_rate (int): sampling rate of the waveform, e.g. 44100 (Hz).
        frame_time (float): Duration of a frame (Default: 10 ** (-2)),
            the value must be greater than 0.
        win_length (int): The window length for median smoothing (in number of frames),
            the value must be greater than 0,  (Default: 30).
        freq_low(int): Lowest frequency that can be detected (Hz),
            the value must be greater than 0,  (Default: 85).
        freq_high(int): Highest frequency that can be detected (Hz),
            the value must be greater than 0,  (Default: 3400).

    Examples:
        >>> waveform = np.random.rand(2, 10000)
        >>> detect_pitch_frequency_op = audio.DetectPitchFrequency(44100)
        >>> output = detect_pitch_frequency_op(waveform)
    """
    @check_detect_pitch_frequency
    def __init__(self, sample_rate, frame_time=0.01, win_length=30, freq_low=85, freq_high=3400):
        self.sample_rate = sample_rate
        self.frame_time = frame_time
        self.win_length = win_length
        self.freq_low = freq_low
        self.freq_high = freq_high

    def parse(self):
        return cde.DetectPitchFrequencyOperation(self.sample_rate, self.frame_time, self.win_length, self.freq_low, self.freq_high)
