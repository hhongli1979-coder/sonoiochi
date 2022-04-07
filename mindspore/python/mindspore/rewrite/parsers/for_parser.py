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
""" Parse ast.For node """
import ast
import astunparse
from ..symbol_tree import SymbolTree
from ..parser import Parser
from ..parser_register import ParserRegister, reg_parser


class ForParser(Parser):
    """ Class that implements parsing ast.For nodes """
    def target(self):
        return ast.For

    def process(self, stree: SymbolTree, node: ast.For):
        """ Parse ast.For node """
        if isinstance(node.target, ast.Name):
            targets = node.target.id
        iter_code = astunparse.unparse(node.iter)
        iter_code = iter_code.replace("self", "stree.get_origin_network()")
        iter_obj = eval(iter_code)

        if isinstance(iter_obj, list):
            for i in iter_obj:
                for body in node.body:
                    setattr(stree.get_origin_network(), targets, i)
                    parser: Parser = ParserRegister.instance().get_parser(type(body))
                    parser.process(stree, body)
                    delattr(stree.get_origin_network(), targets)
        elif isinstance(iter_obj, range):
            raise NotImplementedError("range not support")
        elif isinstance(iter_obj, zip):
            raise NotImplementedError("zip not support")
        elif isinstance(iter_obj, enumerate):
            raise NotImplementedError("enumerate not support")
        else:
            raise ValueError("not supported type: ", iter_obj)

g_for_parser = reg_parser(ForParser())
