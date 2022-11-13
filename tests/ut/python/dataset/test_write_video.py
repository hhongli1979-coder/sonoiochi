# Copyright 2023 Huawei Technologies Co., Ltd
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
Testing write_video
"""
import numpy
import pytest

from mindspore.dataset import vision


def invalid_param(filename, visual_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, error, error_msg):
    """
    a function used for checking correct error and message with invalid parameter
    """
    with pytest.raises(error) as error_info:
        vision.write_video(filename, visual_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                           video_options)
        assert error_msg in str(error_info.value)


def test_write_video_exception_filename():
    """
    Feature: Test write_video
    Description: Test write_video op with invalid input filename parameter
    Expectation: Error is caught when the parameter is invalid
    """
    filename_1 = "../data/dataset/video/campus.avi"
    visual_data, audio_data, video_options = vision.read_video(filename_1)
    visual_fps = 25.0
    visual_codec = "dvvideo"
    audio_fps = 44100
    audio_codec = "pcm_s16le"

    # Test filename with an invalid type
    error_message = "Input filename is not of type"
    invalid_param(0, visual_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec, video_options,
                  TypeError, error_message)

    # Test filename with a directory name
    wrong_filename = "../data/dataset/"
    error_message = "Invalid file path, " + wrong_filename + " is not a regular file."
    invalid_param(wrong_filename, visual_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)

    # Test filename with an invalid name
    wrong_filename = "/dev/cdrom/0"
    error_message = "No such file or directory"
    invalid_param(wrong_filename, visual_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)


def test_write_video_exception_visual_data():
    """
    Feature: Test write_video
    Description: Test write_video op with invalid input visual_data parameter
    Expectation: Error is caught when the parameter is invalid
    """
    filename_1 = "../data/dataset/video/campus.avi"
    _, audio_data, video_options = vision.read_video(filename_1)
    visual_fps = 25.0
    visual_codec = "dvvideo"
    audio_fps = 44100
    audio_codec = "pcm_s16le"

    filename_2 = "../data/dataset/video/test_write_video.avi"

    # Test visual_data with an invalid type
    error_message = "Input visual_data is not of type"
    invalid_param(filename_2, 0, visual_fps, visual_codec, audio_data, audio_fps, audio_codec, video_options,
                  TypeError, error_message)

    # Test visual_data with invalid float elements
    invalid_data = numpy.ndarray(shape=(10, 160, 160, 3), dtype=float)
    error_message = "The type of the elements of visual_data should be UINT8"
    invalid_param(filename_2, invalid_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)

    # Test visual_data with invalid one dimension
    invalid_data = numpy.ndarray(shape=(10), dtype=numpy.uint8)
    error_message = "Input visual_data has invalid dimensions"
    invalid_param(filename_2, invalid_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)

    # Test visual_data with invalid five dimensions
    invalid_data = numpy.ndarray(shape=(1, 2, 3, 4, 5), dtype=numpy.uint8)
    error_message = "Input visual_data has invalid dimensions"
    invalid_param(filename_2, invalid_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)

    # Test visual_data with invalid two channels
    invalid_data = numpy.ndarray(shape=(2, 3, 4, 2), dtype=numpy.uint8)
    error_message = "Input visual_data has invalid channels"
    invalid_param(filename_2, invalid_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)


def test_write_video_exception_visual_fps():
    """
    Feature: Test write_video
    Description: Test write_video op with invalid input visual_fps parameter
    Expectation: Error is caught when the parameter is invalid
    """
    filename_1 = "../data/dataset/video/campus.avi"
    visual_data, audio_data, video_options = vision.read_video(filename_1)
    visual_codec = "dvvideo"
    audio_fps = 44100
    audio_codec = "pcm_s16le"

    filename_2 = "../data/dataset/video/test_write_video.avi"

    # Test visual_data with invalid type
    error_message = "Input visual_fps is not of type"
    invalid_param(filename_2, visual_data, "24", visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, TypeError, error_message)

    # Test visual_data with invalid value -1.0
    error_message = "Input visual_fps should not be less than 1.0, but got"
    invalid_param(filename_2, visual_data, -1.0, visual_codec, audio_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)


def test_write_video_exception_audio_data():
    """
    Feature: Test write_video
    Description: Test write_video op with invalid input audio_data parameter
    Expectation: Error is caught when the parameter is invalid
    """
    filename_1 = "../data/dataset/video/campus.avi"
    visual_data, _, video_options = vision.read_video(filename_1)
    visual_fps = 25.0
    visual_codec = "dvvideo"
    audio_fps = 44100
    audio_codec = "pcm_s16le"

    filename_2 = "../data/dataset/video/test_write_video.avi"

    # Test audio_data with an invalid type
    error_message = "Input audio_data is not of type"
    invalid_param(filename_2, visual_data, visual_fps, visual_codec, 0, audio_fps, audio_codec, video_options,
                  TypeError, error_message)

    # Test audio_data with invalid int8 elements
    invalid_data = numpy.ndarray(shape=(2, 160), dtype=numpy.uint8)
    error_message = "The type of the elements of audio_data should be"
    invalid_param(filename_2, visual_data, visual_fps, visual_codec, invalid_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)

    # Test audio_data with three dimensions
    invalid_data = numpy.ndarray(shape=(10, 10, 10), dtype=numpy.int16)
    error_message = "Input audio_data has invalid dimensions"
    invalid_param(filename_2, visual_data, visual_fps, visual_codec, invalid_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)

    # Test audio_data with invalid three channels
    invalid_data = numpy.ndarray(shape=(3, 4), dtype=numpy.int16)
    error_message = "Input audio_data has invalid channels"
    invalid_param(filename_2, visual_data, visual_fps, visual_codec, invalid_data, audio_fps, audio_codec,
                  video_options, RuntimeError, error_message)


def test_write_video_exception_audio_fps():
    """
    Feature: Test write_video
    Description: Test write_video op with invalid input audio_fps parameter
    Expectation: Error is caught when the parameter is invalid
    """
    filename_1 = "../data/dataset/video/campus.avi"
    visual_data, audio_data, video_options = vision.read_video(filename_1)
    visual_fps = 25.0
    visual_codec = "dvvideo"
    audio_codec = "pcm_s16le"

    filename_2 = "../data/dataset/video/test_write_video.avi"

    # Test visual_data with invalid type
    error_message = "Input audio_fps is not of type"
    invalid_param(filename_2, visual_data, visual_fps, visual_codec, audio_data, "48000", audio_codec,
                  video_options, TypeError, error_message)

    # Test visual_data with invalid value -1
    error_message = "Input audio_fps should not be less than 1, but got"
    invalid_param(filename_2, visual_data, visual_fps, visual_codec, audio_data, -1, audio_codec,
                  video_options, RuntimeError, error_message)


if __name__ == "__main__":
    test_write_video_exception_filename()
    test_write_video_exception_visual_data()
    test_write_video_exception_visual_fps()
    test_write_video_exception_audio_data()
    test_write_video_exception_audio_fps()
