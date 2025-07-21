# Copyright 2023-2025 Huawei Technologies Co., Ltd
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
Utils of auto generate custom ops
"""
import os
import sys

# cur_dir = os.path.dirname(os.path.abspath(__file__))
# sys.path.insert(0, cur_dir)

def get_config():
    """get config from user"""
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--module_name", type=str, required=True)
    parser.add_argument("-i", "--yaml_dir_path", type=str, required=True)
    parser.add_argument("-o", "--output_path", type=str, required=True)
    return parser.parse_args()

__all__ = []
