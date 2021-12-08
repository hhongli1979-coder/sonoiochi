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
import numpy as np
import pytest

import mindspore.dataset as ds
import mindspore.dataset.audio.transforms as audio

DATA_DIR_VCTK = "../data/dataset/testVCTKData"
NO_TXT_DIR_VCTK = "../data/dataset/testVCTKData/else"


def test_vctk_basic():
    """
    Feature: VCTKDataset
    Description: use different data to test the functions
    Expectation: num_samples
                        set     3
                        get     3
                num_parallel_workers
                        set     5(num_samples=5)
                        get     6
                num repeat
                        set     2(num_samples=5)
                        get     6
    """

    # case1 test num_samples
    data1 = ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", num_samples=3)
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter1 += 1

    assert num_iter1 == 3

    # case2 test num_parallel_workers
    data2 = ds.VCTKDataset(DATA_DIR_VCTK, "mic1", ".flac", num_samples=5, num_parallel_workers=1)
    num_iter2 = 0
    for _ in data2.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter2 += 1

    assert num_iter2 == 5

    # case3 test repeat
    data3 = ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", num_samples=2)
    data3 = data3.repeat(3)
    num_iter3 = 0
    for _ in data3.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter3 += 1

    assert num_iter3 == 6


def test_vctk_content_check():
    """
    Feature: VCTKDataset
    Description: Check content of the first sample
    Expectation: correct content
    """

    data = ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", num_samples=1, shuffle=False)
    num_iter = 0
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        waveform = d["waveform"]
        sample_rate = d["sample_rate"]
        utterance = d["utterance"]
        speaker_id = d["speaker_id"]
        utterance_id = d["utterance_id"]
        assert waveform.dtype == np.float32
        assert waveform.shape == (1, 4800)
        assert sample_rate == 48000
        assert sample_rate.dtype == np.int32
        assert utterance.item().decode("utf8") == "1th sample"
        assert speaker_id.item().decode("utf8") == "p225"
        assert utterance_id.item().decode("utf8") == "001"
        num_iter += 1

    assert num_iter == 1


def test_vctk_sequential_sampler():
    """
    Feature: VCTKDataset
    Description: test vctk sequential sampler
    Expectation: correct data
    """

    num_samples = 3
    sampler = ds.SequentialSampler(num_samples=num_samples)
    data1 = ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", sampler=sampler)
    data2 = ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", shuffle=False, num_samples=num_samples)
    num_iter = 0
    for item1, item2 in zip(data1.create_dict_iterator(num_epochs=1, output_numpy=True),
                            data2.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_equal(item1["waveform"], item2["waveform"])
        num_iter += 1

    assert num_iter == num_samples


def test_vctk_exception():
    """
    Feature: VCTKDataset
    Description: send error when error occur
    Expectation: send error
    """

    error_msg_1 = "sampler and shuffle cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_1):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", shuffle=False, sampler=ds.PKSampler(3))

    error_msg_2 = "sampler and sharding cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_2):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", sampler=ds.PKSampler(3), num_shards=2, shard_id=0)

    error_msg_3 = "num_shards is specified and currently requires shard_id as well"
    with pytest.raises(RuntimeError, match=error_msg_3):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", num_shards=10)

    error_msg_4 = "shard_id is specified but num_shards is not"
    with pytest.raises(RuntimeError, match=error_msg_4):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", shard_id=0)

    error_msg_5 = "Input shard_id is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_5):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", num_shards=2, shard_id=-1)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", num_shards=2, shard_id=5)

    error_msg_6 = "num_parallel_workers exceeds"
    with pytest.raises(ValueError, match=error_msg_6):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", shuffle=False, num_parallel_workers=0)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.VCTKDataset(DATA_DIR_VCTK, "mic2", ".flac", shuffle=False, num_parallel_workers=256)

    error_msg_7 = "Invalid data, no valid data matching the dataset API VCTKDataset"
    with pytest.raises(RuntimeError, match=error_msg_7):
        ds1 = ds.VCTKDataset(NO_TXT_DIR_VCTK, "mic2", ".flac")
        for _ in ds1.__iter__():
            pass


def test_vctk_get_dataset_size_with_sequential_sampler():
    """
    Feature: VCTKDataset
    Description: test TedliumDataset with SequentialSampler and get_dataset_size
    Expectation: num_samples
                    set 5
                    get 5
    """

    sampler = ds.SequentialSampler(start_index=0, num_samples=5)
    data = ds.VCTKDataset(DATA_DIR_VCTK, "mic1", ".flac", sampler=sampler)
    num_iter = 0
    ds_sz = data.get_dataset_size()
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1

    assert ds_sz == num_iter == 5


def test_vctk_micid():
    """
    Feature: VCTKDataset
    Description: test mic_id of vctk
    Expectation: throw error
    """

    def test_config(mic_id):
        try:
            ds.VCTKDataset(DATA_DIR_VCTK, mic_id)
        except (ValueError, TypeError, RuntimeError) as e:
            return str(e)
        return None

    # test the mic_id
    assert "mic_id is not within the valid set of ['mic1', 'mic2']" in test_config("invalid")
    assert "Argument mic_id with value ['list'] is not of type [<class 'str'>]" in test_config(["list"])


def test_vctk_extensions():
    """
    Feature: VCTKDataset
    Description: test extensions of vctk
    Expectation: extensions
                    set     invalid data
                    get     throw error
    """
    try:
        data = ds.VCTKDataset(DATA_DIR_VCTK, "mic2", "invalid")
        for _ in data.create_dict_iterator(output_numpy=True):
            pass
        assert False
    except RuntimeError as e:
        assert "is not supported." in str(e)


def test_vctk_exception_file_path():
    """
    Feature: VCTKDataset
    Description: error test
    Expectation: throw error
    """
    def exception_func(item):
        raise Exception("Error occur!")

    try:
        data = ds.VCTKDataset(DATA_DIR_VCTK)
        data = data.map(operations=exception_func, input_columns=["waveform"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator():
            num_rows += 1
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    try:
        data = ds.VCTKDataset(DATA_DIR_VCTK)
        data = data.map(operations=exception_func, input_columns=["sample_rate"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator():
            num_rows += 1
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    try:
        data = ds.VCTKDataset(DATA_DIR_VCTK)
        data = data.map(operations=exception_func, input_columns=["utterance"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator():
            num_rows += 1
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    try:
        data = ds.VCTKDataset(DATA_DIR_VCTK)
        data = data.map(operations=exception_func, input_columns=["speaker_id"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator():
            num_rows += 1
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    try:
        data = ds.VCTKDataset(DATA_DIR_VCTK)
        data = data.map(operations=exception_func, input_columns=["utterance_id"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator():
            num_rows += 1
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)


def test_vctk_pipeline():
    """
    Feature: VCTKDataset
    Description: Read a sample
    Expectation: The amount of each function are equal
    """
    # Original waveform
    dataset = ds.VCTKDataset(DATA_DIR_VCTK, num_samples=1)
    band_biquad_op = audio.BandBiquad(8000, 200.0)
    # Filtered waveform by bandbiquad
    dataset = dataset.map(input_columns=["waveform"], operations=band_biquad_op, num_parallel_workers=2)
    i = 0
    for _ in dataset.create_dict_iterator(num_epochs=1, output_numpy=True):
        i += 1
    assert i == 1


if __name__ == '__main__':
    test_vctk_basic()
    test_vctk_content_check()
    test_vctk_sequential_sampler()
    test_vctk_exception()
    test_vctk_get_dataset_size_with_sequential_sampler()
    test_vctk_micid()
    test_vctk_extensions()
    test_vctk_exception_file_path()
    test_vctk_pipeline()
