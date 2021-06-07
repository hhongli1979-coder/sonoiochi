import numpy as np
import mindspore.dataset as ds
import mindspore.dataset.audio.transforms as audio

import pytest
from mindspore import log as logger
import mindspore as ms
import torch
import torchaudio
import time
import os
import librosa
from scipy.io import wavfile
from torch import Tensor

AUDIO_SET = "../data/dataset/audio/waves_yesno/"


class AudioDataset:
    def __init__(self,dir):
        self.files = [os.path.join(dir,file) for file in os.listdir(dir)]

    def __getitem__(self, index):
        wavaform, sample_rate = librosa.load(self.files[index], dtype="double")
        label = index % 2
        wavaform = wavaform.reshape(-1, 2)
        return wavaform, sample_rate, label

    def __len__(self):
        return len(self.files)


def test_magphase_pipeline():
    sourse = AudioDataset(AUDIO_SET)
    dataset = ds.GeneratorDataset(sourse, ["wavaform", "sample_rate", "label"], shuffle=False, num_samples=2)
    for data in dataset.create_dict_iterator():
<<<<<<< HEAD
=======
        # data["wavaform"] = data["wavaform"].reshape(-1, 2)
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
        print(data["wavaform"])
    magpahse_window = audio.MagphaseOperation(power=1.0)
    dataset = dataset.map(operations=magpahse_window, input_columns=["wavaform"])

    num_iter = 0
    for data in dataset.create_dict_iterator():
<<<<<<< HEAD
        print(data)
        num_iter += 1
    logger.info("test_magphase_op0")
=======
        # wavaform = data["wavaform"]
        print(data)
        num_iter += 1
    # assert num_iter == 10
    # print(num_iter)
    logger.info("test_magphase_pipeline")
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6


def test_magphase_time():
    a = np.array([41, 67, 34, 0, 69, 24, 78, 58]).reshape(4, 2).astype("double")
<<<<<<< HEAD
=======
    # b = np.arange(3, 11).reshape(4, 2).astype("double")
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    start1=time.perf_counter()
    magpahse_window = audio.MagphaseOperation(power=1.0)
    b = magpahse_window(a)
    end1=time.perf_counter()
<<<<<<< HEAD
    print("mind:",end1-start1)
=======
    # print("mag,phase")
    # print(b)
    print("My magphase:", end1-start1)
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6

    result=[
        b[0][0] - 78.5493,
        b[0][1] - 1.02164,
        b[1][0] - 34,
        b[1][1] - 0,
        b[2][0] - 73.0548,
        b[2][1] - 0.334737,
        b[3][0] - 97.2008,
        b[3][1] - 0.639386
    ]

    for i in result:
        if i > 0:
            assert i < 0.001
        else:
            assert -i < 0.001

    start2 = time.perf_counter()
    c = torchaudio.functional.magphase(torch.Tensor(np.array(a).reshape(4,2)))
    print(c)
    end2 = time.perf_counter()
<<<<<<< HEAD
    print("ta:", end2 - start2)
=======
    print("magphase:", end2 - start2)
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6

    logger.info("test_magphase_op1")

def test_magphase_parameter2():
    a = np.array([41, 67, 34, 0, 69, 24, 78, 58]).reshape(4, 2).astype("double")
<<<<<<< HEAD
=======
    # b = np.arange(3, 11).reshape(4, 2).astype("double")
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    magpahse_window = audio.MagphaseOperation(power=2.0)
    b = magpahse_window(a)
    print("mag,phase")
    print(b)

    result=[
        b[0][0] - 6170,
        b[0][1] - 1.02164,
        b[1][0] - 1156,
        b[1][1] - 0,
        b[2][0] - 5337,
        b[2][1] - 0.334737,
        b[3][0] - 9448,
        b[3][1] - 0.639386
    ]

    for i in result:
        if i > 0:
            assert i < 0.00001
        else:
            assert -i < 0.00001

    logger.info("test_magphase_op2")

def test_magphase_parameter_default():
    a = np.array([41, 67, 34, 0, 69, 24, 78, 58]).reshape(4, 2).astype("double")
<<<<<<< HEAD
=======
    # b = np.arange(3, 11).reshape(4, 2).astype("double")
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    magpahse_window = audio.MagphaseOperation()
    b = magpahse_window(a)
    print("mag,phase")
    print(b)

    result=[
        b[0][0] - 78.5493,
        b[0][1] - 1.02164,
        b[1][0] - 34,
        b[1][1] - 0,
        b[2][0] - 73.0548,
        b[2][1] - 0.334737,
        b[3][0] - 97.2008,
        b[3][1] - 0.639386
    ]

    for i in result:
        if i > 0:
            assert i < 0.001
        else:
            assert -i < 0.001

    logger.info("test_magphase_op3")

def test_magphase_parameter4():
    a = np.array([41, 67, 34, 0, 69, 24, 78, 58]).reshape(4, 2).astype("double")
<<<<<<< HEAD
=======
    # b = np.arange(3, 11).reshape(4, 2).astype("double")
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    magpahse_window = audio.MagphaseOperation(power=4.0)
    b = magpahse_window(a)
    print("mag,phase")
    print(b)

    result = [
        b[0][0] - 38068900,
        b[0][1] - 1.02164,
        b[1][0] - 1336336,
        b[1][1] - 0,
        b[2][0] - 28483569,
        b[2][1] - 0.334737,
        b[3][0] - 89264704,
        b[3][1] - 0.639386
    ]

    for i in result:
        if i > 0:
            assert i < 0.001
        else:
            assert -i < 0.001

    logger.info("test_magphase_op_f")

def test_magphase_op_f1():
    a = np.array([41, 67, 34, 0, 69, 24, 78, 58]).reshape(4, 2).astype("double")
<<<<<<< HEAD
=======
    # b = np.arange(3, 11).reshape(4, 2).astype("double")
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    magpahse_window = audio.MagphaseOperation(power=int(1.0))
    b = magpahse_window(a)
    print("mag,phase")
    print(b)

    result = [
        b[0][0] - 78.5493,
        b[0][1] - 1.02164,
        b[1][0] - 34,
        b[1][1] - 0,
        b[2][0] - 73.0548,
        b[2][1] - 0.334737,
        b[3][0] - 97.2008,
        b[3][1] - 0.639386
    ]

    for i in result:
        if i > 0:
            assert i < 0.001
        else:
            assert -i < 0.001

    logger.info("test_magphase_op_f")

def test_magphase_op_f2():
    a = np.array([41, 67, 34, 0, 69, 24, 78, 58]).reshape(4, 2).astype("int")
<<<<<<< HEAD
=======
    # b = np.arange(3, 11).reshape(4, 2).astype("double")
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    magpahse_window = audio.MagphaseOperation(power=float(1.0))
    b = magpahse_window(a)
    print("mag,phase")
    print(b)

    result = [
        b[0][0] - 78.5493,
        b[0][1] - 1.02164,
        b[1][0] - 34,
        b[1][1] - 0,
        b[2][0] - 73.0548,
        b[2][1] - 0.334737,
        b[3][0] - 97.2008,
        b[3][1] - 0.639386
    ]

    for i in result:
        if i > 0:
            assert i < 0.001
        else:
            assert -i < 0.001

    logger.info("test_magphase_op_f")


if __name__ == "__main__":
    test_magphase_pipeline()
    test_magphase_time()
    test_magphase_parameter_default()
    test_magphase_parameter2()
    test_magphase_parameter4()
    test_magphase_op_f1()
    test_magphase_op_f2()