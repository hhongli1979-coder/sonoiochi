import ast
import builtins
import types
from collections import deque, namedtuple
from enum import Enum, auto

from mindspore import ops, CSRTensor, COOTensor
from mindspore.rewrite.parsers.assign_parser import AssignParser
from mindspore.rewrite.namespace import get_functional


class ArgType(Enum):
    DENSE = auto()
    CSR = auto()
    COO = auto()
    NONTENSOR = auto()
    ANY = auto()

FuncDesc = namedtuple("FuncDesc", ["output", "name"], defaults=[""])
sparse_functional_rules = {
    ops.reduce_sum: {(ArgType.CSR, ArgType.NONTENSOR): FuncDesc(ArgType.DENSE, "csr_reduce_sum")},
    ops.mul: {(ArgType.CSR, ArgType.DENSE): FuncDesc(ArgType.DENSE, "csr_mul")},
    ops.add: {(ArgType.CSR, ArgType.DENSE): FuncDesc(ArgType.DENSE, "add")}}
sparse_binop_rules = {"Add": {(ArgType.CSR, ArgType.DENSE): FuncDesc(ArgType.DENSE),
                              (ArgType.COO, ArgType.DENSE): FuncDesc(ArgType.DENSE),
                              (ArgType.CSR, ArgType.CSR): FuncDesc(ArgType.CSR),
                              (ArgType.COO, ArgType.COO): FuncDesc(ArgType.COO)}}
sparse_method_rules = {"shape": {ArgType.CSR: FuncDesc(ArgType.NONTENSOR)}}
builtin_ops = [i for i, v in vars(builtins).items() if isinstance(v, types.BuiltinFunctionType)]
unary_ops = {"abs", "acos", "asin", "cos", "exp", "expm1", "ceil", "log", "sin", "square", "sqrt", "tan"}


def sparse_csr(f):
    def wrapped(arg):
        return CSRTensor(arg.indptr, arg.indices, f(arg.values), arg.shape)
    return wrapped


def sparse_coo(f):
    def wrapped(arg):
        return COOTensor(arg.indices, f(arg.values), arg.shape)
    return wrapped


for prim in unary_ops:
    prim_op = getattr(ops, prim)
    setattr(ops, "csr_" + prim, sparse_csr(prim_op))
    setattr(ops, "coo_" + prim, sparse_coo(prim_op))
    sparse_functional_rules[prim_op] = {(ArgType.CSR,): FuncDesc(ArgType.CSR, "csr_" + prim),
                                     (ArgType.COO,): FuncDesc(ArgType.COO, "coo_" + prim)}


op_funcs = {desc.name: getattr(ops, desc.name) for rule in sparse_functional_rules.values() for desc in rule.values()}


class SparseTransformer(ast.NodeTransformer):
    def __init__(self, type_map):
        super().__init__
        self.type_map = type_map
        self._frames = deque()
        self._changed = False

    def transform(self, node):
        self.clear_frame()
        self._changed = False
        self.add_frame()
        stmt = self.visit(node)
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
        return ArgType.NONTENSOR

    def get_func_desc(self, func_name, node_type, arg_types):
        rules = {}
        prefix = ""
        if node_type == ast.Call:
            rules = sparse_functional_rules.get(func_name, {})
        elif node_type == ast.BinOp:
            rules = sparse_binop_rules.get(func_name, {})
        elif node_type == ast.Attribute:
            rules = sparse_method_rules.get(func_name, {})

        if ArgType.ANY in rules:
            func_desc = rules[ArgType.ANY]
        elif arg_types in rules:
            func_desc = rules[arg_types]
        else:
            output_type = self.get_generic_output_type(arg_types, func_name)
            func_desc = FuncDesc(output_type, func_name)

        if not func_desc.name:
            func_desc = FuncDesc(func_desc.output, func_name)
        if func_desc.name != func_name:
            self._changed = True
        return func_desc

    def visit_Call(self, node):
        # TODO distinguish user defined op
        self.add_frame()
        args = []
        for arg in node.args:
            args.append(self.visit(arg))
        arg_types = self.pop_frame()

        func_name = AssignParser._get_func_name(node)
        if func_name is None or func_name == "":
            raise RuntimeError("function name not exist")
        func_scope = AssignParser._get_func_scope(node)
        if func_name in builtin_ops:
            self.push_onto_frame(ArgType.NONTENSOR)
            return node
        func = get_functional(func_name)
        func_desc = self.get_func_desc(func, type(node), arg_types)
        if self._changed:
            func_node = ast.Name(func_desc.name, ast.Load())
            if func_scope:
                func_node = ast.Name(func_scope, ast.Load())
                func_node = ast.Attribute(func_node, func_desc.name, ast.Load())
            else:
                func_node = ast.Name(func_desc.name, ast.Load())
            node = ast.Call(func_node, args, node.keywords)
        self.push_onto_frame(func_desc.output)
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

    def visit_BinOp(self, node):
        self.add_frame()
        left = self.visit(node.left)
        right = self.visit(node.right)
        arg_types = self.pop_frame()
        op_name = node.op.__class__.__name__
        func_desc = self.get_func_desc(op_name, type(node), arg_types)
        self.push_onto_frame(func_desc.output)
        return ast.BinOp(left, node.op, right)

    def visit_Compare(self, node):
        self.push_onto_frame(ArgType.NONTENSOR)
        return node

    def visit_Name(self, node):
        tensor_type = self.type_map.get(node.id, ArgType.NONTENSOR)
        self.push_onto_frame(tensor_type)
        return node

    def visit_Num(self, node):
        self.push_onto_frame(ArgType.NONTENSOR)
        return node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in self.type_map:
            func_desc = self.get_func_desc(node.attr, type(node), self.type_map.get(node.value.id, ArgType.NONTENSOR))
            self.push_onto_frame(func_desc.output)
            return ast.Attribute(node.value, func_desc.name)
        return self.generic_visit(node)

    def visit_Subscript(self, node):
        value = self.visit(node.value)
        return ast.Subscript(value, node.slice)
