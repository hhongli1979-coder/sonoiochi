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
from mindspore import ms_function
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.rewrite import SymbolTree, Node, ScopedValue


@ms_function
def network(x):
    x = F.add(x, 2)
    x = F.sub(x, 1)
    return x


def add_mul_after_add(stree: SymbolTree):
    for node in stree.nodes():
        if node.get_instance_type() != P.Add:
            continue
        position = stree.after(node)
        new_mul_node = Node.create_call_op(P.Mul(), targets=['x'], name='new_mul',
                                           args=[ScopedValue.create_naming_value('x'),
                                                 ScopedValue.create_variable_value(3)])
        stree.insert(position, new_mul_node)


def erase_add(stree: SymbolTree):
    for node in stree.nodes():
        if node.get_instance_type() != P.Add:
            continue
        input_node = node.get_inputs()[0]
        output_node = node.get_users()[0]
        output_node.set_arg_by_node(0, input_node)
        stree.erase_node(node)


def replace_sub_to_add(stree: SymbolTree):
    for node in stree.nodes():
        if node.get_instance_type() != P.Sub:
            continue
        new_add_node = Node.create_call_op(P.Add(), targets=node.get_targets(), name='new_add',
                                           args=node.get_args(), kwargs=node.get_kwargs())
        stree.replace(node, [new_add_node])


def transform(stree: SymbolTree):
    add_mul_after_add(stree)
    erase_add(stree)
    replace_sub_to_add(stree)


def test_function_net():
    """
    Feature: Rewrite package api: sub-tree.
    Description: Use Rewrite to parse and transform a network with sub-network.
    Expectation: Rewrite can parse a network with sub-network and can modify node in sub-network successfully.
    """

    stree = SymbolTree.create(network)
    transform(stree)
    print(stree.get_code())
    stree.get_network()
