# Copyright 2024 Huawei Technologies Co., Ltd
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
"""
@File   : conftest.py
@Desc   : common fixtures for pytest
"""

import os
import pytest

@pytest.fixture
def env_manager():
    reserved_env_dict = {
        "MS_DEV_SAVE_GRAPHS": os.getenv("MS_DEV_SAVE_GRAPHS"),
        "MS_DEV_SAVE_GRAPHS_PATH": os.getenv("MS_DEV_SAVE_GRAPHS_PATH"),
    }

    try:
        yield
    finally:
        for env in reserved_env_dict:
            if env is not None:
                os.environ[env] = reserved_env_dict[env]
            else:
                os.unsetenv(env)
