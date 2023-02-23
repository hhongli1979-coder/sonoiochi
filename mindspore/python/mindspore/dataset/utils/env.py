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
"""Set the default env for dataset load and transform performance
1. cv2.setNumThreads(2) for third-party python cv2
2. export OPENBLAS_NUM_THREADS=1 for third-party numpy
3. numba.set_num_threads(1) for third-party numba
"""
from importlib import import_module
import os


def _set_default_env():
    """Set the default env for dataset module"""
    # python cv2
    try:
        cv2_import = import_module("cv2")
    except ModuleNotFoundError:
        cv2_import = None

    if cv2_import is not None:
        cv2_import.setNumThreads(2)

    # numpy
    try:
        numpy_import = import_module("numpy")
    except ModuleNotFoundError:
        numpy_import = None

    if numpy_import is not None:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"

    # numba
    try:
        numba_import = import_module("numba")
    except ModuleNotFoundError:
        numba_import = None

    if numba_import is not None:
        numba_import.set_num_threads(1)
