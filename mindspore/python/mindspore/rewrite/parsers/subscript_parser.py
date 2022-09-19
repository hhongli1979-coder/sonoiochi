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
"""Parse ast.Slice node in construct function to node of SymbolTree."""
from __future__ import absolute_import
import ast

from mindspore.rewrite.parser import Parser
from mindspore.rewrite.symbol_tree import SymbolTree
from mindspore.rewrite.parser_register import ParserRegister
from mindspore.rewrite.parser_register import reg_parser


class SubscriptParser(Parser):
    """Parse ast.Subscript in construct function to node of SymbolTree."""

    def target(self):
        """Parse target type."""
        return ast.Subscript

    def process(self, stree: SymbolTree, ast_node: ast.Subscript):
        """
        Parse ast.Subscript node.

        Args:
            stree ([SymbolTree]): Symbol Tree under parsing.
            node ([ast.Subscript]): An ast.Subscript node.

        Returns:
            The value of node.

        Raises:
            TypeError: Subscript parser only supports parsing ast.Subscript type nodes.
        """
        if not isinstance(ast_node, ast.Subscript):
            raise TypeError("Subscript parser only supports parsing ast.Subscript type nodes.")
        parser = ParserRegister.instance().get_parser(type(ast_node.value))
        value = parser.process(stree, ast_node.value)

        parser = ParserRegister.instance().get_parser(type(ast_node.slice))
        s = parser.process(stree, ast_node.slice)
        return value, s


class IndexParser(Parser):
    """Parse ast.Index in construct function to node of SymbolTree."""

    def target(self):
        """Parse target type."""
        return ast.Index

    def process(self, stree: SymbolTree, ast_node: ast.Index):
        """
        Parse ast.Index node.

        Args:
            stree ([SymbolTree]): Symbol Tree under parsing.
            node ([ast.Index]): An ast.Index node.

        Returns:
            The value of node.

        Raises:
            TypeError: Index parser only supports parsing ast.Index type nodes.
        """
        if not isinstance(ast_node, ast.Index):
            raise TypeError("Index parser only supports parsing ast.Index type nodes.")
        parser = ParserRegister.instance().get_parser(type(ast_node.value))
        value = parser.process(stree, ast_node.value)

        return [value]


class SliceParser(Parser):
    """Parse ast.Slice in construct function to node of SymbolTree."""

    def target(self):
        """Parse target type."""
        return ast.Slice

    def process(self, stree: SymbolTree, ast_node: ast.Slice):
        """
        Parse ast.Slice node.

        Args:
            stree ([SymbolTree]): Symbol Tree under parsing.
            node ([ast.Slice]): An ast.Slice node.

        Returns:
            The value of node.

        Raises:
            TypeError: Slice parser only supports parsing ast.Slice type nodes.
        """
        if not isinstance(ast_node, ast.Slice):
            raise TypeError("Slice parser only supports parsing ast.Slice type nodes.")
        lower, upper, step = None, None, None
        
        if ast_node.lower is not None:
            parser = ParserRegister.instance().get_parser(type(ast_node.lower))
            lower = parser.process(stree, ast_node.lower)

        if ast_node.upper is not None:
            parser = ParserRegister.instance().get_parser(type(ast_node.upper))
            upper = parser.process(stree, ast_node.upper)

        if ast_node.step is not None:
            parser = ParserRegister.instance().get_parser(type(ast_node.step))
            step = parser.process(stree, ast_node.step)

        return [lower, upper, step]


g_index_parser = reg_parser(IndexParser())
g_slice_parser = reg_parser(SliceParser())
g_subscript_parser = reg_parser(SubscriptParser())
