import numpy as np
import pytest
import mindspore.dataset as ds
import mindspore.dataset.audio.transforms as audio
from mindspore import log as logger


def test_func_detect_pitch_frequency_pipeline():
    """ mindspore pipeline mode normal testcase:detect_pitch_frequency op"""

    # Original waveform
    waveform = np.random.rand(2, 10000)
    label = np.random.sample((2, 1))
    data = (waveform, label)
    dataset = ds.NumpySlicesDataset(data, ["chanel", "sample"], shuffle=False)
    detect_pitch_frequency_op = audio.DetectPitchFrequency(44100)
    # detect pitch frequence
    dataset = dataset.map(input_columns=[
                          "chanel"], operations=detect_pitch_frequency_op, num_parallel_workers=8)
    i = 0
    for _ in dataset.create_dict_iterator(output_numpy=True):
        i += 1
    print(i)


def test_func_detect_pitch_frequency_eager():
    """ mindspore eager mode normal testcase:detect_pitch_frequency op """
    # Original waveform
    waveform = np.random.rand(2, 10000)
    detect_pitch_frequency_op = audio.DetectPitchFrequency(44100)
    # detect pitch frequence
    output = detect_pitch_frequency_op(waveform)


def test_invalid_input():
    def test_invalid_input(test_name, sample_rate, frame_time, win_length, freq_low, freq_high, error, error_msg):
        logger.info(
            "Test DetectPitchFrequency with bad input parameter: {0}".format(test_name))
        with pytest.raises(error) as error_info:
            audio.DetectPitchFrequency(
                sample_rate, frame_time, win_length, freq_low, freq_high)
        assert error_msg in str(error_info.value)

    test_invalid_input("invalid sample_rate parameter type as a float", 44100.5, 0.01, 30, 85, 3400, TypeError,
                       "sample_rate should be a single integer.")
    test_invalid_input("invalid sample_rate parameter type as a String", "44100",  0.01, 30, 85, 3400, TypeError,
                       "sample_rate should be a single integer.")
    test_invalid_input("invalid frame_time parameter type as a String", 44100, "0.01", 30, 85, 3400, TypeError,
                       "frame_time should be a single float.")
    test_invalid_input("invalid win_length parameter type as a float", 44100, 0.01, 30.1, 85, 3400, TypeError,
                       "win_length should be a single integer.")
    test_invalid_input("invalid win_length parameter type as a String", 44100, 0.01, "30", 85, 3400, TypeError,
                       "win_length should be a single integer.")
    test_invalid_input("invalid freq_low parameter type as a String", 44100, 0.01, 30, "85", 3400, TypeError,
                       "freq_low should be a single integer.")
    test_invalid_input("invalid freq_high parameter type as a String", 44100, 0.01, 30, 85, "3400", TypeError,
                       "freq_high should be a single integer.")
    test_invalid_input("invalid frame_time parameter value",  44100, 0, 30, 85, 3400, ValueError,
                       "Input frame_time must be greater than 0.")
    test_invalid_input("invalid win_length parameter value",  44100, 0.01, 0, 85, 3400, ValueError,
                       "Input win_length must be greater than 0.")
    test_invalid_input("invalid freq_low parameter value",  44100, 0.01, 30, 0, 3400, ValueError,
                       "Input freq_low must be greater than 0.")
    test_invalid_input("invalid freq_high parameter value",  44100, 0.01, 30, 85, 0, ValueError,
                       "Input freq_high must be greater than 0.")
