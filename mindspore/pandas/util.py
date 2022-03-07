# Copyright 2021-2022 Huawei Technologies Co., Ltd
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
# ============================================================================
import codecs
from io import (
    BufferedIOBase,
    BytesIO,
    RawIOBase,
    StringIO,
    TextIOWrapper,
)
import tempfile
import pandas


def hashable(obj):
    try:
        hash(obj)
    except TypeError:
        return False
    return True


def is_file_like(obj):
    if not (hasattr(obj, "read") or hasattr(obj, "write")):
        return False

    return bool(hasattr(obj, "__iter__"))


def is_binary_mode(handle, mode):
    """Whether the handle is opened in binary mode"""
    # specified by user
    if "t" in mode or "b" in mode:
        return "b" in mode

    # exceptions
    text_classes = (
        # classes that expect string but have 'b' in mode
        codecs.StreamWriter,
        codecs.StreamReader,
        codecs.StreamReaderWriter,
        # cannot be wrapped in TextIOWrapper GH43439
        tempfile.SpooledTemporaryFile,
    )
    if issubclass(type(handle), text_classes):
        return False

    # classes that expect bytes
    binary_classes = (BufferedIOBase, RawIOBase)
    return isinstance(handle, binary_classes) or "b" in getattr(handle, "mode", mode)


def is_boolean(obj):
    return isinstance(obj, bool)


def is_list(obj):
    return isinstance(obj, list)
    # Any other types?
    # return isinstance(obj, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):


def is_boolean_array(obj):
    """
    Check whether the input is a boolean array.

    Args:
        obj: The input to check.

    Returns:
        Boolean, whether the input is a boolean array or not.
    """
    return is_list(obj) and all(map(is_boolean, obj))


NaT = pandas.NaT