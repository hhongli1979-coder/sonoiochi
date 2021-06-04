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
Validators for TensorOps.
"""
from functools import wraps

from mindspore.dataset.core.validator_helpers import parse_user_args, check_positive


def check_detect_pitch_frequency_sample_rate(sample_rate):
    """Wrapper method to check the parameters of sample_rate."""
    if not isinstance(sample_rate, int):
        raise TypeError("sample_rate should be a single integer.")


def check_detect_pitch_frequency_frame_time(frame_time):
    """Wrapper method to check the parameters of frame_time."""
    if isinstance(frame_time, (float, int)):
        check_positive(frame_time, "frame_time")
    else:
        raise TypeError("frame_time should be a single float.")


def check_detect_pitch_frequency_win_length(win_length):
    """Wrapper method to check the parameters of win_length."""
    if isinstance(win_length, int):
        check_positive(win_length, "win_length")
    else:
        raise TypeError("win_length should be a single integer.")


def check_detect_pitch_frequency_freq_low(freq_low):
    """Wrapper method to check the parameters of freq_low."""
    if isinstance(freq_low, (int, float)):
        check_positive(freq_low, "freq_low")
    else:
        raise TypeError("freq_low should be a single integer.")


def check_detect_pitch_frequency_freq_high(freq_high):
    """Wrapper method to check the parameters of freq_high."""
    if isinstance(freq_high, (int, float)):
        check_positive(freq_high, "freq_high")
    else:
        raise TypeError("freq_high should be a single integer.")


def check_detect_pitch_frequency(method):
    """Wrapper method to check the parameters of DetectPitchFrequency."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [sample_rate, frame_time, win_length, freq_low, freq_high], _ = parse_user_args(
            method, *args, **kwargs)
        check_detect_pitch_frequency_sample_rate(sample_rate)
        check_detect_pitch_frequency_frame_time(frame_time)
        check_detect_pitch_frequency_win_length(win_length)
        check_detect_pitch_frequency_freq_low(freq_low)
        check_detect_pitch_frequency_freq_high(freq_high)
        return method(self, *args, **kwargs)

    return new_method
