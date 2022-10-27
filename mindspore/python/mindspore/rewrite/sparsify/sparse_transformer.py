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
"""sparsify transformer"""
import ast
from collections import deque

from mindspore import ops
from mindspore.rewrite.parsers.assign_parser import AssignParser
from mindspore.rewrite.namespace import get_functional
from mindspore.rewrite.sparsify.utils import ArgType, SparseFunc, sparse_rules, get_sparse_func, builtin_ops


class SparseTransformer(ast.NodeTransformer):
    def __init__(self, type_map):
        super().__init__
        self.type_map = type_map
        self.return_types = None
        self._frames = deque()
        self._changed = False
        self.get_sparse_rules()

    def get_sparse_rules(self):
        self.sparse_rules = {}
        for func, rules in sparse_rules.items():
            self.sparse_rules[func] = {}
            for rule in rules:
                sparse_func = get_sparse_func(rule)
                self.sparse_rules[func][sparse_func.inputs] = sparse_func

    def transform(self, node):
        self.clear_frame()
        self._changed = False
        self.add_frame()
        stmt = self._visit(node)
        self.pop_frame()
        return stmt

    def update_targets(self, old_targets, new_targets):
        if len(old_targets) != len(new_targets):
            raise ValueError(f"new_targets should have the same size as old_targets, but {len(new_targets)} "
                             f"!= {len(old_targets)}")
        for t1, t2 in zip(old_targets, new_targets):
            tensor_type = self.type_map.pop(t1)
            self.type_map[t2] = tensor_type

    def has_changed(self):
        return self._changed

    def add_frame(self):
        self._frames.append([])

    def pop_frame(self):
        return tuple(self._frames.pop())

    def push_onto_frame(self, t):
        if not self._frames:
            raise ValueError(f"frame not initialized for {var}")
        self._frames[-1].append(t)

    def clear_frame(self):
        self._frames.clear()

    def get_generic_output_type(self, args, op_name):
        if any(t in (ArgType.CSR, ArgType.COO) for t in args) and op_name not in builtin_ops:
            raise ValueError(f"sparse rule not registered for `{op_name}` with arg types {args}")
        if any(t == ArgType.DENSE for t in args):
            return ArgType.DENSE
        return ArgType.CONSTANT

    def get_sparse_func(self, func_name, node_type, input_types):
        rules = {}
        prefix = ""
        if node_type == ast.Call:
            rules = self.sparse_rules.get(func_name, {})

        if ArgType.ANY in rules:
            sparse_func = rules[ArgType.ANY]
        elif input_types in rules:
            sparse_func = rules[input_types]
        else:
            output_type = self.get_generic_output_type(input_types, func_name)
            sparse_func = SparseFunc(func_name, input_types, output_type)

        if sparse_func.name != func_name:
            self._changed = True
        return sparse_func

    def _visit(self, node):
        if isinstance(node, (ast.Call, ast.Assign, ast.Name, ast.Num, ast.Return)):
            return self.visit(node)
        raise ValueError(f"{type(node)} is not supported for SparseTransformer")

    def visit_Call(self, node):
        self.add_frame()
        args = []
        for arg in node.args:
            args.append(self._visit(arg))
        arg_types = self.pop_frame()

        func_name = AssignParser._get_func_name(node)
        if func_name is None or func_name == "":
            raise RuntimeError("function name not exist")
        func_scope = AssignParser._get_func_scope(node)
        if func_name in builtin_ops:
            self.push_onto_frame(ArgType.CONSTANT)
            return node
        func = get_functional(func_name)
        sparse_func = self.get_sparse_func(func, type(node), arg_types)
        if self._changed:
            func_node = ast.Name(sparse_func.name, ast.Load())
            if func_scope:
                func_node = ast.Name(func_scope, ast.Load())
                func_node = ast.Attribute(func_node, sparse_func.name, ast.Load())
            else:
                func_node = ast.Name(sparse_func.name, ast.Load())
            node = ast.Call(func_node, args, node.keywords)
        self.push_onto_frame(sparse_func.output)
        return node

    def visit_Assign(self, node):
        self.add_frame()
        value = self.visit(node.value)
        value_types = self.pop_frame()
        if len(node.targets) != len(value_types):
            raise ValueError(f"targets size and value size not match for with Assign with {len(node.targets)} != "
                             f"{len(value_types)}")
        target_vars = []
        for target in node.targets:
            if not isinstance(target, ast.Name):
                raise ValueError("targets for Assign should be type Name")
            target_vars.append(target.id)
        for var, t in zip(target_vars, value_types):
            self.type_map[var] = t
        node = ast.Assign(node.targets, value)
        return node

    def visit_Name(self, node):
        tensor_type = self.type_map.get(node.id, ArgType.CONSTANT)
        self.push_onto_frame(tensor_type)
        return node

    def visit_Num(self, node):
        self.push_onto_frame(ArgType.CONSTANT)
        return node

    def visit_Return(self, node):
        self.add_frame()
        value = self._visit(node.value)
        self.return_types = self.pop_frame()
        return ast.Return(value)
