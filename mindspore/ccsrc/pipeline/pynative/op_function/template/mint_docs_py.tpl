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
"""Add docstrings to mint functional APIs"""
from mindspore._c_expression import _add_docstr as add_docstr
${import_functional_list}


def attach_docstr(method, docstr):
    try:
        add_docstr(method, docstr)
    except Exception as e:
        print(f"Error attaching docstring to mint.{method}: {e}")
        raise AttributeError(
            f"Failed to attach docstring to mint.{method}.\n"
            f"Please check if there is a duplicate mint.{method} in mint/__init__.py."
        )


${add_doc_statements}
