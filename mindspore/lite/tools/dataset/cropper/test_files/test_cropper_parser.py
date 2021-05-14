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
""" Testing parser of MD Cropper """

import parser
from mindspore import log as logger

USER_CODE_FILENAME = '../../../../../tests/ut/cpp/dataset/c_api_samplers_test.cc'


def test_cropper_simple_parser():
    """
    Test SimpleParser of cropper
    """
    logger.info('test cropper parser.\n')
    my_parser = parser.SimpleParser()
    assert sorted(my_parser.parse(USER_CODE_FILENAME)) == sorted(
        ['batch', 'shuffle', 'map', 'root', 'repeat', 'dataset',
         'minddata', 'voc', 'random', 'imagefolder', 'pksampler',
         'randomsampler', 'distributedsampler', 'subsetsampler',
         'weightedrandomsampler', 'subsetrandomsampler',
         'sequentialsampler'])


if __name__ == '__main__':
    test_cropper_simple_parser()
