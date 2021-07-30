# Copyright 2020 Huawei Technologies Co., Ltd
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
Testing the ComputeDeltas op in DE
"""
import time
import os
import numpy as np
import pytest
import mindspore.dataset.audio.transforms as audio
import torch
import torchaudio


NUMPY_FILE_PATH = "../data/dataset/test_compute_deltas/numpy_data/"
FILE_LIST = os.listdir(NUMPY_FILE_PATH)
SPEC_OP = torchaudio.transforms.Spectrogram()
INDEX = 1


def specgram_from_data(index: int):
    wave_path = os.path.join(NUMPY_FILE_PATH, FILE_LIST[index])
    waveform = torch.tensor(np.load(wave_path))
    specgram = SPEC_OP(waveform)
    return specgram.numpy()


def specgram_from_data_torch(index: int):
    wave_path = os.path.join(NUMPY_FILE_PATH, FILE_LIST[index])
    waveform = torch.tensor(np.load(wave_path))
    specgram = SPEC_OP(waveform)
    return specgram


def _count_unequal_element(data_expected, data_me, rtol, atol):
    """ 精度验证方法 """
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_expected) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
            format(data_expected[greater], data_me[greater], error[greater])


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    """精度验证公式 """
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_me,
                           data_expected,
                           rtol,
                           atol,
                           equal_nan=equal_nan)
    elif not np.allclose(
            data_me, data_expected, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True


# 2.2.4 精度对比验证用例
def test_perf_compute_deltas_acc_compare():
    """ 精度对比验证用例 """
    out_mindspore = test_acc_compute_deltas_mindspore_001()
    out_pytorch = test_acc_compute_deltas_torch_002()
    allclose_nparray(out_mindspore, out_pytorch, 0.000001, 0.000001)


def test_acc_compute_deltas_mindspore_001():
    """ mindspore eager mode acc testcase: ComputeDeltas op """
    input_spec = specgram_from_data(INDEX)
    compute_deltas_op = audio.ComputeDeltas()
    output = compute_deltas_op(input_spec)
    return output


def test_acc_compute_deltas_torch_002():
    """ torchaudio-transform acc testcase: ComputeDeltas op"""
    input_spec = specgram_from_data(INDEX)
    spec = torch.tensor(input_spec, dtype=torch.float32)
    compute_deltas_op = torchaudio.transforms.ComputeDeltas()
    output = compute_deltas_op(spec)
    return output.numpy()


# 2.3.4 性能对比验证用例 - eager模式
def test_perf_compute_deltas_eager_compare():
    """ 性能对比验证用例 """
    out_mindspore = test_perf_compute_deltas_eager_mindspore_001()
    out_pytorch = test_perf_compute_deltas_eager_torch_002()
    assert out_mindspore <= out_pytorch


def test_perf_compute_deltas_eager_mindspore_001():
    """ mindspore eager mode perf testcase:ComputeDeltas op"""
    total_time = 0
    # 对 YESNO 语音数据集中的60个音频进行压测
    for idx in range(len(FILE_LIST)):
        specgram = specgram_from_data(idx)
        # 设定开始时间戳
        start_time = int(round(time.time() * 1000))
        compute_deltas_op = audio.ComputeDeltas()
        compute_deltas_op(specgram)
        # 设定结束时间戳
        end_time = int(round(time.time() * 1000))
        # 计算diff和
        total_time += end_time - start_time
    # 打印diff均值
    print("******The total_time diff is  {} ******".format(total_time /
                                                           len(FILE_LIST)))
    return total_time / len(FILE_LIST)


def test_perf_compute_deltas_eager_torch_002():
    """ mindspore eager mode perf testcase:ComputeDeltas op"""
    total_time = 0
    # 对 YESNO 语音数据集中的60个音频进行压测
    for idx in range(len(FILE_LIST)):
        specgram = specgram_from_data_torch(idx)
        # 设定开始时间戳
        start_time = int(round(time.time() * 1000))
        # compute_deltas_op = torchaudio.transforms.ComputeDeltas()
        # spec = torch.tensor(specgram)
        # compute_deltas_op(spec)
        torchaudio.functional.compute_deltas(specgram)
        # 设定结束时间戳
        end_time = int(round(time.time() * 1000))
        # 计算diff和
        total_time += end_time - start_time
    # 打印diff均值
    print("******The total_time diff is  {} ******".format(total_time /
                                                           len(FILE_LIST)))
    return total_time / len(FILE_LIST)


# 2.1.3 功能用例
# 2.1.1 Tensor dtype正常验证（001-004）
@pytest.mark.level('level1')
def test_func_compute_deltas_001():
    """
    Test eager
    """
    specgram = specgram_from_data(INDEX).astype(np.float32)
    compute_deltas_op = audio.ComputeDeltas()
    output = compute_deltas_op(specgram)
    assert output.shape == specgram.shape
    assert output.dtype == np.float32


@pytest.mark.level('level1')
def test_func_compute_deltas_002():
    """
    Test eager
    """
    specgram = specgram_from_data(INDEX).astype(np.float64)
    compute_deltas_op = audio.ComputeDeltas()
    output = compute_deltas_op(specgram)
    assert output.shape == specgram.shape
    assert output.dtype == np.float64


@pytest.mark.level('level1')
def test_func_compute_deltas_003():
    """
    Test eager
    """
    specgram = specgram_from_data(1).astype(np.float16)
    compute_deltas_op = audio.ComputeDeltas()
    with pytest.raises(
            RuntimeError,
            match=
            "ComputeDeltas: expected specgram datatype is float32 or float 64"
    ):
        compute_deltas_op(specgram)


@pytest.mark.level('level1')
def test_func_compute_deltas_004():
    """
    Test eager
    """
    specgram = specgram_from_data(1).astype(np.int32)
    compute_deltas_op = audio.ComputeDeltas()
    with pytest.raises(
            RuntimeError,
            match=
            "ComputeDeltas: expected specgram datatype is float32 or float 64"
    ):
        compute_deltas_op(specgram)


# 2.1.1 Tensor shape 验证(005-008)


@pytest.mark.level("level1")
def test_func_compute_deltas_005():
    """
    Test eager
    """
    specgram = np.random.randn(10, 10)
    compute_deltas_op = audio.ComputeDeltas()
    compute_deltas_op(specgram)


@pytest.mark.level("level1")
def test_func_compute_deltas_006():
    """
    Test eager
    """
    specgram = np.random.randn(10, 10, 100)
    compute_deltas_op = audio.ComputeDeltas()
    compute_deltas_op(specgram)


@pytest.mark.level("level1")
def test_func_compute_deltas_007():
    """
    Test eager
    """
    specgram = np.random.randn(10)
    compute_deltas_op = audio.ComputeDeltas()
    with pytest.raises(
            RuntimeError,
            match="ComputeDeltas: expected specgram tensor dim is 2 or 3."):
        compute_deltas_op(specgram)


@pytest.mark.level("level1")
def test_func_compute_deltas_008():
    """
    Test eager
    """
    specgram = np.random.randn(10, 10, 2, 1)
    compute_deltas_op = audio.ComputeDeltas()
    with pytest.raises(
            RuntimeError,
            match="ComputeDeltas: expected specgram tensor dim is 2 or 3."):
        compute_deltas_op(specgram)


# 2.1.1 异常数据验证(009-010)
@pytest.mark.level("level1")
def test_func_compute_deltas_009():
    """
    Test eager
    """
    compute_deltas_op = audio.ComputeDeltas()
    with pytest.raises(
            RuntimeError,
            match=
            "ComputeDeltas: expected specgram datatype is float32 or float 64"
    ):
        compute_deltas_op(1)


@pytest.mark.level("level1")
def test_func_compute_deltas_010():
    """
    Test eager
    """
    specgram = np.array(["a", "b", "c", "d"]).reshape(2, 2)
    compute_deltas_op = audio.ComputeDeltas()
    with pytest.raises(
            RuntimeError,
            match=
            "ComputeDeltas: expected specgram datatype is float32 or float 64"
    ):
        compute_deltas_op(specgram)


# 2.1.2 参数完备性验证
@pytest.mark.level('level2')
def test_func_compute_deltas_011():
    """
    Test eager
    """
    compute_deltas_op = audio.ComputeDeltas()
    with pytest.raises(RuntimeError, match="Input Tensor is not valid"):
        compute_deltas_op()


#  2.1.1 dtype类型异常验证
@pytest.mark.level('level2')
def test_func_compute_deltas_012():
    """
    Test eager
    """
    specgram = specgram_from_data_torch(INDEX)
    with pytest.raises(TypeError) as error:
        compute_deltas_op = audio.ComputeDeltas(win_length="4.4")
        compute_deltas_op(specgram)
    error_message = "Argument win_length with value 4.4 is not of type [<class 'int'>]"
    assert error_message in str(error.value)


if __name__ == '__main__':
    test_perf_compute_deltas_acc_compare()
