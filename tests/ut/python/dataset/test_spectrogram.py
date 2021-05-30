
import mindspore.dataset as ds
from mindspore import log as logger
import mindspore.dataset.audio.transforms as audios
import numpy as np
import torch
import torchaudio
import os
import math
import pytest
from mindspore import Tensor
import librosa
import time

DATA_DIR = "../data/dataset/test_YESNO_audio/waves_yesno/0_0_0_1_0_1_1_0.wav"
DATA_SET = "../data/dataset/test_YESNO_audio/waves_yesno/"

class AudioDataset:
    def __init__(self,dir):
        self.files = [os.path.join(dir,file) for file in os.listdir(dir)]

    def __getitem__(self, index):
        wavaform,sample_rate = librosa.load(self.files[index],dtype="double")
        label = index % 2
        return wavaform,sample_rate,label

    def __len__(self):
        return  len(self.files)


def test_perf_spectrogram_acc_compare():
    """
    Test Spectrogram op.
    input: [[[-0.0019, -0.0018, -0.0018,  ...,  0.0209,  0.0185,  0.0150],
         [ 0.0493,  0.0471,  0.0431,  ...,  0.0044,  0.0050,  0.0056]]]  shape = (2,67763)
    output:
          [[[1.92660422e-05 3.13699623e-02 5.67316225e-02 ... 1.36336766e-02
           3.40491772e-01 5.34786647e-01]
          [4.77411915e-05 3.18806531e-02 1.67552643e-02 ... 1.43505445e+00
           1.19714360e+00 6.30495877e-01]
          [5.26192921e-06 1.54500583e-02 6.68026742e-03 ... 8.86723485e+00
           2.43957355e+00 9.45983655e-01]
          ...
          [3.61936337e-11 1.86143527e-17 4.82067401e-17 ... 3.75299679e-14
           5.04826612e-07 5.92504654e-05]
          [3.61884680e-11 1.61807990e-18 1.28161180e-17 ... 7.47772303e-15
           5.04814585e-07 5.92406250e-05]
          [3.61743332e-11 2.04587277e-18 5.19832336e-18 ... 1.58496828e-14
           5.04885427e-07 5.92357530e-05]]

         [[8.50531258e+00 1.48542137e+00 3.30582060e-02 ... 6.00651883e-02
           2.01386786e-01 5.87797687e-02]
          [6.90769628e+00 2.52132086e-01 1.08226188e+00 ... 1.04038494e-01
           1.03290862e-01 4.93596192e-02]
          [9.76093478e+00 2.09386247e+00 4.45371456e+00 ... 7.43099177e-02
           2.62512247e-02 3.26214681e-02]
          ...
          [2.53151076e-06 1.40312469e-16 5.93728245e-15 ... 1.03582571e-16
           5.13715267e-08 6.09184304e-06]
          [2.53047604e-06 6.21306785e-16 5.06773666e-15 ... 4.13989748e-16
           5.13554644e-08 6.09076360e-06]
          [2.52994711e-06 8.00545188e-17 3.15538021e-15 ... 1.66747412e-18
           5.13474573e-08 6.09024041e-06]]]

    :return pass:
    """
    logger.info("test_perf_spectrogram_acc_compare")
    wav,sample_rate = librosa.load(DATA_DIR)
    # sample_rate,wav = wavfile.read(DATA_DIR)
    wav = wav.reshape(2,-1)
    # print(wav)
    spectrogram_op = audios.Spectrogram()(np.array(wav,dtype="double"))
    spec = torchaudio.transforms.Spectrogram().forward(torch.Tensor(np.array(wav,dtype="double")))
    print(spectrogram_op)
    print(spec)
    result = np.array(spectrogram_op,dtype="double") - np.array(spec,dtype="double")
    num =0
    spec_n = np.array(spec,dtype="double")
    for l in range(0,spec.shape[0]):
        for i in range(0,spec.shape[1]):
            for k in range(0,spec.shape[2]):
                if abs(result[l][i][k]) > 0.001:
                    num +=1
    print(num)

def test_perf_spectrogram_perf_compare():
    """
    Test Spectrogram op.
    :return:
    """
    logger.info("test_perf_spectrogram_perf_compare")
    wav,sample_rate = librosa.load(DATA_DIR)
    be1 = time.time()
    spectrogram_op = audios.Spectrogram()(np.array(wav,dtype="double"))
    en1 = time.time()
    print(en1-be1)
    be2 = time.time()
    spec = torchaudio.transforms.Spectrogram().forward(torch.Tensor(np.array(wav)))
    en2 = time.time()
    print(en2-be2)


def test_spectrogram_pipeline():
    """
    Test Spectrogram pipeline.
    :return:
    """
    logger.info("test_spectrogram_pipeline")

    sourse = AudioDataset(DATA_SET)
    dataset = ds.GeneratorDataset(sourse,["wavaform","sample_rate","label"],shuffle=False,num_samples=10)
    spec_op = audios.Spectrogram()
    dataset = dataset.map(operations=spec_op,input_columns=["wavaform"])
    num_iter = 0
    for data in dataset.create_dict_iterator():
        wavaform = data["wavaform"]
        num_iter += 1
    assert num_iter == 10

def test_spectrogram_op1():
    """
    Test Spectrogram op.
    input: [  1.   2.   1. ... -61. -74. -45.]  shape = (50800,)
    output:
            [[1.64626952e+06 4.92024694e+05 4.51496228e+04 ... 8.46476733e+05
              2.34127883e+06 6.45004263e+05]
             [1.05023127e+03 2.72287968e+06 4.77040286e+06 ... 1.24758067e+06
              1.41374124e+06 5.81094147e+06]
             [1.27368215e+06 4.29878424e+06 1.83425142e+07 ... 6.40057384e+06
              1.35277164e+06 3.19126831e+06]
             ...
             [8.39092817e+00 9.96973228e+02 2.12087465e+02 ... 4.81592595e+03
              4.88207930e+02 7.52228603e+03]
             [2.64286796e+00 1.41723594e+03 5.64158339e+03 ... 2.90163879e+03
              1.53144975e+03 1.40260728e+04]
             [1.16512004e+01 2.11940595e+03 1.44557585e+04 ... 3.67858603e+03
              4.15293523e+03 2.55943595e+04]]

    :return pass:
    """
    logger.info("test_spectrogram_op1")
    wav,sample_rate = librosa.load(DATA_DIR)
    spectrogram_op = audios.Spectrogram(n_fft=500)(np.array(wav,dtype="double"))
    spec = torchaudio.transforms.Spectrogram(n_fft=500).forward(torch.Tensor(np.array(wav)))
    print(spectrogram_op)
    print(spec)
    result = np.array(spectrogram_op,dtype="double") - np.array(spec,dtype="double")
    num = 0
    for i in range(0,spec.shape[0]):
        for k in range(0,spec.shape[1]):
            if abs(result[i][k]) > 0.001:
                num +=1
    print(num)

def test_spectrogram_f1():
    """
    Test Spectrogram op. use error n_fft
    input: [  1.   2.   1. ... -61. -74. -45.]  shape = (50800,)
    :parameter: n_fft = -1

    :return Syntax error. n_fft is invalidateParams,expected n_fft >= 0:
    """
    logger.info("test_spectrogram_op2")
    wav,sample_rate = librosa.load(DATA_DIR)
    spectrogram_op = audios.Spectrogram(n_fft=-1)(np.array(wav,dtype="double"))

if __name__ == "__main__":
    test_perf_spectrogram_acc_compare()
    test_perf_spectrogram_perf_compare()
    test_spectrogram_pipeline()