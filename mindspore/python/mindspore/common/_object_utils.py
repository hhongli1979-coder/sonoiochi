# This is the Python adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
#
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
"""utils for store and get python object"""
_object_map = {}


def _get_object_from_object_map(key):
    """Get python object from _object_map"""
    return _object_map.get(key)


def _add_object_to_object_map(key, object):
    """Add object to _object_map"""
    _object_map[key] = object


def _object_map_has_key(key):
    """Check whether key in _object_map"""
    return key in _object_map
