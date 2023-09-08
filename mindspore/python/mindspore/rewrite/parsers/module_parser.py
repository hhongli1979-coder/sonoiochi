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
"""Parse ast.Module to SymbolTrees."""
from typing import Any
import os
import ast
import copy
import inspect
import astunparse
import sys

from mindspore import log as logger
from ..symbol_tree import SymbolTree
from ..parser import Parser
from ..parser_register import ParserRegister, reg_parser
from ..ast_helpers import AstFinder
from ..common import error_str


class ModuleParser(Parser):
    """Parse ast.Module to SymbolTrees."""

    @staticmethod
    def _find_class(ast_node: ast.Module) -> ast.ClassDef:
        """Find all ast.ClassDef in ast.Module, only support one ast.ClassDef in ast.Module now."""
        visitor = AstFinder(ast_node)
        classes = visitor.find_all(ast.ClassDef)
        if not classes:
            raise RuntimeError(error_str("no class in module.", father_node=ast_node))
        if len(classes) > 1:
            raise RuntimeError(error_str("multi-class in module is not supported now", father_node=ast_node))
        return classes[0]

    # zz
    @staticmethod
    def _get_import_node(ast_root):
        """Iterate over ast_root and return all ast.Import nodes or ast.ImportFrom nodes in ast_root."""
        import_nodes = []
        try_nodes = []
        imports_str = []

        class GetImportNode(ast.NodeVisitor):
            """Find all import nodes from input ast node."""

            def visit_Try(self, node: ast.Try) -> Any:
                if isinstance(node.body[0], (ast.Import, ast.ImportFrom)):
                    try_nodes.append(copy.deepcopy(node))
                    return node

            def visit_Import(self, node: ast.Import) -> Any:
                """Iterate over all nodes and save ast.Import nodes."""
                import_nodes.append(copy.deepcopy(node))
                imports_str.append(astunparse.unparse(node))
                return node

            def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
                """Iterate over all nodes and save ast.ImportFrom nodes."""
                import_nodes.append(copy.deepcopy(node))
                imports_str.append(astunparse.unparse(node))
                return node

            def get_node(self, input_ast):
                """Interface of GetImportNode."""
                self.generic_visit(input_ast)
                return True

        def _remove_duplicated_import_in_try(node: [ast.Import, ast.ImportFrom]):
            import_str = astunparse.unparse(node)
            if import_str in imports_str:
                import_nodes.remove(import_nodes[imports_str.index(import_str)])

        get_node_handler = GetImportNode()
        get_node_handler.get_node(ast_root)
        for Try in try_nodes:
            for body in Try.body:
                _remove_duplicated_import_in_try(body)
            for handler in Try.handlers:
                for body in handler.body:
                    _remove_duplicated_import_in_try(body)
        import_nodes.extend(try_nodes)
        return import_nodes

    @staticmethod
    def _add_import_to_module(module: ast.Module, origin_net):
        """Insert two groups of import nodes to ast.Module, common ones and those from class definition file."""
        module.body.insert(0, ast.Import([ast.alias(name='mindspore', asname=None)]))
        module.body.insert(1, ast.ImportFrom(module='mindspore', names=[ast.alias(name='nn', asname=None)], level=0))
        module.body.insert(2, ast.ImportFrom(module='mindspore.nn', names=[ast.alias(name='Cell', asname=None)],
                                             level=0))
        module.body.insert(3, ast.ImportFrom(module='mindspore.ops', names=[ast.alias(name='functional', asname='F')],
                                             level=0))
        origin_net_source_code_file = inspect.getfile(type(origin_net))
        if not os.path.exists(origin_net_source_code_file):
            raise RuntimeError("For MindSpore Rewrite, in module parser, File ", origin_net_source_code_file,
                               " not exist")
        try:
            with open(origin_net_source_code_file, "r", encoding="utf-8") as f:
                source_code = f.read()
                import_nodes = ModuleParser._get_import_node(ast.parse(source_code))
        except RuntimeError:
            raise RuntimeError("For MindSpore Rewrite, in module parser, get import nodes error")
        if import_nodes:
            for import_index, import_node in enumerate(import_nodes):
                module.body.insert(import_index + 4, import_node)
        ast.fix_missing_locations(module)

    # zz create
    @staticmethod
    def _process_relative_import(stree: SymbolTree, module: ast.Module, origin_net_type):
        origin_net_file = inspect.getfile(origin_net_type)
        if not os.path.exists(origin_net_file):
            raise RuntimeError("For MindSpore Rewrite, in module parser, File ", origin_net_file,
                               " not exist")
        file_full_path = os.path.abspath(origin_net_file)
        file_path, _ = os.path.split(file_full_path)
        stree.append_net_file_path(file_path)

        def _find_missing_path(path: str):
            maxprefix = 0
            missing_path = []
            for prefix in sys.path:
                if path.startswith(prefix):
                    if len(prefix) < maxprefix:
                        continue
                    maxprefix = len(prefix)
                    missing_path = path[len(prefix) + 1:]
                    missing_path = missing_path.split('/')
            return missing_path

        class TransImportFromNode(ast.NodeTransformer):
            def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
                relative_module: str = node.module
                level: int = node.level
                relative_module.strip()
                module = relative_module
                if level == 2:
                    current_directory_path = os.path.dirname(origin_net_file)
                    missing_path = _find_missing_path(current_directory_path)
                    module = '.'.join(missing_path[:1 - level]) + '.' + relative_module
                    parent_dir = os.path.dirname(file_path)
                    stree.append_net_file_path(parent_dir)
                elif level == 1:
                    current_directory_path = os.path.dirname(origin_net_file)
                    missing_path = _find_missing_path(current_directory_path)
                    module = '.'.join(missing_path) + '.' + relative_module

                module_name_list = [alias.name.strip() for alias in node.names]
                stree.extend_import_module(module,module_name_list)
                return ast.ImportFrom(module=module, names=node.names, level=0)

            def visit_Import(self, node: ast.Import) -> Any:
                for alias in node.names:
                    name = alias.name
                    stree.extend_import_module(name.strip(),[])
                return node

        trans_node_handler = TransImportFromNode()
        trans_node_handler.generic_visit(module)

    @staticmethod
    def _save_net_file_path(stree: SymbolTree):
        origin_net_file = inspect.getfile(type(stree.get_origin_network()))
        file_full_path = os.path.abspath(origin_net_file)
        file_path, _ = os.path.split(file_full_path)
        stree.append_net_file_path(file_path)

    # zz create
    @staticmethod
    def _add_decorator_to_class(class_ast: ast.ClassDef, origin_net):
        origin_net_source_code_file = inspect.getfile(type(origin_net))
        if not os.path.exists(origin_net_source_code_file):
            raise RuntimeError("For MindSpore Rewrite, in module parser, File ", origin_net_source_code_file,
                               " not exist")
        try:
            with open(origin_net_source_code_file, "r", encoding="utf-8") as f:
                source_code = f.read()
                decorators = ModuleParser._get_decorator(ast.parse(source_code), origin_net)
        except RuntimeError:
            raise RuntimeError("For MindSpore Rewrite, in module parser, get decorators error")
        if decorators:
            for decorator_index, decorator_node in enumerate(decorators):
                class_ast.decorator_list.insert(decorator_index, decorator_node)
        ast.fix_missing_locations(class_ast)

    # zz create
    @staticmethod
    def _get_decorator(ast_root, origin_net):
        net_name = type(origin_net).__name__
        decorators = []

        class GetClassNode(ast.NodeVisitor):
            """Find the class node from input ast node."""

            def visit_ClassDef(self, node: ast.ClassDef) -> Any:
                if node.name == net_name:
                    for decorator in node.decorator_list:
                        decorators.append(decorator)
                return node

            def get_node(self, input_ast):
                """Interface of GetClassNode."""
                self.generic_visit(input_ast)
                return True

        get_node_handler = GetClassNode()
        get_node_handler.get_node(ast_root)
        return decorators

    def target(self):
        """Parse target type"""
        return ast.Module

    def process(self, stree: SymbolTree, node: ast.Module):
        """Process ast.ClassDef nodes in ast.Module."""
        ModuleParser._add_import_to_module(node, stree.get_origin_network())
        ModuleParser._process_relative_import(stree, node, type(stree.get_origin_network()))
        class_ast = ModuleParser._find_class(node)
        ModuleParser._add_decorator_to_class(class_ast, stree.get_origin_network())
        stree.set_class_ast(class_ast)
        ModuleParser._save_net_file_path(stree)
        for body in node.body:
            if isinstance(body, ast.ClassDef):
                parser: Parser = ParserRegister.instance().get_parser(ast.ClassDef)
                parser.process(stree, body)
            else:
                logger.info(f"For MindSpore Rewrite, in module parser, Ignoring unsupported "
                            f"node({astunparse.unparse(body)}) in ast.Module.")


g_module_parser = reg_parser(ModuleParser())
