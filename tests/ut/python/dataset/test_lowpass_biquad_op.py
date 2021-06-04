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
Testing LowpassBiquad op in DE
"""
import os
import time
import pytest
import librosa
import torch

import torchaudio.functional as F

import mindspore.dataset as ds
import mindspore.dataset.audio.transforms as audio
from mindspore import log as logger
from util import diff_mse

AUDIO_DIR1 = "../data/dataset/audio/waves_yesno"
AUDIO_DIR2 = "../data/dataset/audio/ARCTIC"

class AudioDataset:
    def __init__(self, dir):
        self.files = [os.path.join(dir, file) for file in os.listdir(dir)]

    def __getitem__(self, index):
        data, sample_rate = librosa.load(self.files[index])
        label = index % 2  # generate a label
        return data, sample_rate, label

    def __len__(self):
        return len(self.files)


def test_lowpass_biquad_op_yesno():
    """
    Test LowpassBiquad of audio.transforms
    """
    logger.info("test_lowpass_biquad")
    sample_rate, cutoff_freq, Q = 8000, 4000.0, 0.707
    lowpass_biquad_op = audio.LowpassBiquad(sample_rate, cutoff_freq, Q)
    #generate dataset
    source = AudioDataset(AUDIO_DIR1)
    dataset1 = ds.GeneratorDataset(source, ["audio", "sample_rate", "label"], shuffle=False)
    dataset1 = dataset1.map(operations=lowpass_biquad_op, input_columns=["audio"])
    #Second dataset
    dataset2 = ds.GeneratorDataset(source, ["audio", "sample_rate", "label"], shuffle=False)

    num_iter = 0
    for item1, item2 in zip(dataset1.create_dict_iterator(num_epochs=1, output_numpy=True),
                            dataset2.create_dict_iterator(num_epochs=1, output_numpy=True)):
        actual = item1["audio"]
        expected = F.lowpass_biquad(torch.tensor(item2["audio"]),sample_rate, cutoff_freq, Q).data.numpy()
        mse = diff_mse(actual, expected)
        assert actual.shape == expected.shape
        assert mse <= 0.001
        num_iter += 1
    assert num_iter == len(source)


def test_lowpass_biquad_op_arctic():
    """
    Test LowpassBiquad of audio.transforms
    """
    logger.info("test_lowpass_biquad")
    sample_rate, cutoff_freq, Q = 8000, 4000.0, 0.707
    lowpass_biquad_op = audio.LowpassBiquad(sample_rate, cutoff_freq, Q)
    #generate dataset
    source = AudioDataset(AUDIO_DIR2)
    dataset1 = ds.GeneratorDataset(source, ["audio", "sample_rate", "label"], shuffle=False)
    dataset1 = dataset1.map(operations=lowpass_biquad_op, input_columns=["audio"])
    #Second dataset
    dataset2 = ds.GeneratorDataset(source, ["audio", "sample_rate", "label"], shuffle=False)

    num_iter = 0
    for item1, item2 in zip(dataset1.create_dict_iterator(num_epochs=1, output_numpy=True),
                            dataset2.create_dict_iterator(num_epochs=1, output_numpy=True)):
        actual = item1["audio"]
        expected = F.lowpass_biquad(torch.tensor(item2["audio"]),sample_rate, cutoff_freq, Q).data.numpy()
        mse = diff_mse(actual, expected)
        assert actual.shape == expected.shape
        assert mse <= 0.001
        num_iter += 1
    assert num_iter == len(source)

def test_lowpass_biquad_op_time():
    """
    Test LowpassBiquad of audio.transforms
    """
    logger.info("test_lowpass_biquad_time")
    sample_rate, cutoff_freq, Q = 8000, 4000.0, 0.707
    lowpass_biquad_op = audio.LowpassBiquad(sample_rate, cutoff_freq, Q)
    #generate dataset
    source = AudioDataset(AUDIO_DIR1)
    dataset1 = ds.GeneratorDataset(source, ["audio", "sample_rate", "label"], shuffle=False)
    starttime1 = time.time()
    dataset1 = dataset1.map(operations=lowpass_biquad_op, input_columns=["audio"])
    endtime1 = time.time()
    time_ours = endtime1-starttime1
    #Second dataset
    dataset2 = ds.GeneratorDataset(source, ["audio", "sample_rate", "label"], shuffle=False)
    starttime2 = time.time()
    for item1, item2 in zip(dataset1.create_dict_iterator(num_epochs=1, output_numpy=True),
                            dataset2.create_dict_iterator(num_epochs=1, output_numpy=True)):
        expected = F.lowpass_biquad(torch.tensor(item2["audio"]),sample_rate, cutoff_freq, Q).data.numpy()
    endtime2 = time.time()
    time_expected = endtime2-starttime2
    assert time_ours <= time_expected



def test_lowpass_biquad_invalid_input():
    """
    Test invalid input of LowpassBiquad 
    """
    # sample_rate (int)
    with pytest.raises(TypeError):
        audio.LowpassBiquad(8000.0, 4000)
    with pytest.raises(TypeError):
        audio.LowpassBiquad("s", 4000)
    with pytest.raises(TypeError):
        audio.LowpassBiquad('s', 4000)
    with pytest.raises(TypeError):
        audio.LowpassBiquad(True, 4000)     
    # cutoff_freq (int,float)
    with pytest.raises(TypeError):
        audio.LowpassBiquad(8000, "s")
    with pytest.raises(TypeError):
        audio.LowpassBiquad(8000, 's')
    with pytest.raises(TypeError):
        audio.LowpassBiquad(8000, True) 
    # Q (int,float)
    with pytest.raises(TypeError):
        audio.LowpassBiquad(8000, 4000, "s")
    with pytest.raises(TypeError):
        audio.LowpassBiquad(8000, 4000, 's')
    with pytest.raises(TypeError):
        audio.LowpassBiquad(8000, 4000, True) 


if __name__ == "__main__":
    test_lowpass_biquad_op_yesno()
    test_lowpass_biquad_op_arctic()
    test_lowpass_biquad_op_time()
    test_lowpass_biquad_invalid_input()