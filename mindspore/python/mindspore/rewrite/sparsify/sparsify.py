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
"""sparsify implementation"""
import ast

from mindspore import ops
from mindspore.rewrite import SymbolTree
from mindspore.rewrite.parsers.assign_parser import AssignParser
from mindspore.rewrite.namespace import  get_functional
from mindspore.rewrite.sparsify.sparse_transformer import SparseTransformer, op_funcs


class SpSymbolTree(SymbolTree):
    def get_sp_node(self, sp_ast, orig_node):
        orig_ast = orig_node.get_ast()
        if (not isinstance(orig_ast, ast.Assign) or not isinstance(orig_ast.value, ast.Call) or
                not isinstance(sp_ast, ast.Assign) or not isinstance(sp_ast.value, ast.Call)):
            raise ValueError(f"only Assign node with call value should be modified, but modified {ast.dump(orig_ast)}")
        sp_call_ast = sp_ast.value
        func_name = AssignParser._get_func_name(sp_call_ast)
        if func_name is None or func_name == "":
            raise RuntimeError(f"function name not exist for sp_ast {ast.dump(sp_ast)}")
        func_scope = AssignParser._get_func_scope(sp_call_ast)
        func = op_funcs[func_name]
        handler = self.get_handler()
        return handler.create_call_function(sp_ast, func_name, func, orig_node.get_targets(),
                                            orig_node.get_args(), orig_node.get_kwargs())

    def sparsify(self, arg_types):
        type_map = {}
        handler = self.get_handler()
        cur_node = handler.get_head_node()
        arg_idx = 0
        while isinstance(cur_node.get_ast(), ast.arg):
            if arg_idx >= len(arg_types):
                raise ValueError(f"`arg_types` should have the same length as function paramenters, but "
                                 f"{len(arg_types)} > {arg_idx + 1}")
            type_map[cur_node.get_ast().arg] = arg_types[arg_idx]
            cur_node = cur_node.get_next()
            arg_idx += 1
        if arg_idx < len(arg_types):
            raise ValueError(f"`arg_types` should have the same length as function paramenters, but "
                             f"{len(arg_types)} < {arg_idx}")
        sparse_transformer = SparseTransformer(type_map)
        while cur_node:
            cur_ast = cur_node.get_ast()
            sp_ast = sparse_transformer.transform(cur_ast)
            if sparse_transformer.has_changed():
                old_targets = [i.value for i in cur_node.get_targets()]
                sp_node = self.get_sp_node(sp_ast, cur_node)
                new_node = handler.replace(cur_node, [sp_node])
                new_targets = [i.value for i in new_node.get_targets()]
                sparse_transformer.update_targets(old_targets, new_targets)
                cur_node = new_node.get_next()
            else:
                cur_node = cur_node.get_next()


def sparsify(f, arg_types):
    tree = SpSymbolTree.create(f)
    print(tree.get_code())
    tree.sparsify(arg_types)
    print(tree.get_code())
    return tree.get_network()
