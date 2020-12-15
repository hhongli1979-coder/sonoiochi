# Copyright 2020 Huawei Technologies Co., Ltd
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
"""Providing decorators."""
def deprecated(version, solution):
    """deprecated warnning

    Args:
        version ([str]): version code that the functionaility will be deprecated
        solution ([str]): solution to the deprecated function.
    """

    def decorate(func):
        def warpper(*args, **kwargs):
            cls = getattr(args[0], "__class__", None) if args else None
            name = cls.__name__ if cls else func.__name__
            print("WARNING: %s will be deprecated from version %s, %s" %
                  (name, version, solution))
            ret = func(*args, **kwargs)
            return ret

        return warpper
    return decorate
