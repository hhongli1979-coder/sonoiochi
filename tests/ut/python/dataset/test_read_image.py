# Copyright 2019-2022 Huawei Technologies Co., Ltd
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
Testing read_image op in cde
"""
import mindspore
import mindspore._c_dataengine as cde

def test_read_image(filename: str, mode: int):
    """
    Reads the contents of a image file.

    Args:
        filename (str): the filename of the file to be read
        mode (int)    : -1 unchanged ; 0 grayscale ; 1 color

    """
    image = cde.read_image(filename, mode)
    return image

if __name__ == "__main__":
    test_read_image("../../data/dataset/apple.jpg", 1)
