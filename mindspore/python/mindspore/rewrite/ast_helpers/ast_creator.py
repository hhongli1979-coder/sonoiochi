# Copyright 2022 Huawei Technologies Co., Ltd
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
"""Create ast node in specific scope."""
import ast

def ast_name_creator(id):
    return ast.Name(id=id, ctx=ast.Store, lineno=0, col_offset=0)

def ast_num_creator(num):
    return ast.Num(n=num, lineno=0, col_offset=0)

def ast_assign_creator(targets: ast.AST, value: ast.AST):
    return ast.Assign(targets=targets, value = value, lineno=0, col_offset=0)

def ast_subscript_creator(value: ast.AST, index):
    slice = ast_index_creator(index)
    return ast.Subscript(value=value, slice=slice, lineno=0, col_offset=0, ctx=ast.Load)

def ast_index_creator(index: ast.Num):
    index = ast_num_creator(index)
    return ast.Index(value=index, lineno=0, col_offset=0)