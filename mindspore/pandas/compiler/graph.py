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
import networkx as nx


class DirectedGraph:
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self._node_id = 0
        self._edge_id = 0

    def _incr_node_id(self):
        # TODO: Need a lock to make the increment thread safe
        self._node_id += 1

    def _incr_edge_id(self):
        # TODO: Need a lock to make the increment thread safe
        self._edge_id += 1

    def _add_node(self, name, func, stats, **kwargs):
        self._incr_node_id()
        self.graph.add_node(self._node_id, id=self._node_id, name=name, func=func, stats=stats, args=kwargs)
        return self._node_id

    def _add_edge(self, src, dest):
        self._incr_edge_id()
        self.graph.add_edge(src, dest, id=self._edge_id, args={'from': src, 'to': dest})

    def add_source_node(self, name, func, stats=None, **kwargs):
        return self._add_node(name, func, stats, **kwargs)

    def add_1op_node(self, name, func, child, stats=None, **kwargs):
        new_node = self._add_node(name, func, stats, **kwargs)
        self._add_edge(new_node, child)
        return new_node

    def add_2op_node(self, name, func, left_child, right_child, stats=None, **kwargs):
        new_node = self._add_node(name, func, stats, **kwargs)
        self._add_edge(new_node, left_child)
        self._add_edge(new_node, right_child)
        return new_node

    def add_op_node(self, name, func, children: list, stats=None, **kwargs):
        new_node = self._add_node(name, func, stats, **kwargs)
        for node in children:
            self._add_edge(new_node, node)
        return new_node

    def node(self, node_id):
        return self.graph.nodes[node_id]

    def number_of_nodes(self):
        self.graph.number_of_nodes

    def postorder_nodes(self, node):
        return list(nx.dfs_postorder_nodes(self.graph, node))

    def preorder_nodes(self, node):
        return list(nx.dfs_preorder_nodes(self.graph, node))

    def children(self, node):
        return nx.dfs_successors(self.graph, source=node, depth_limit=1)[node]

    def print(self, node_id, concise):
        return self._print_op(node_id, level=0, concise=concise)

    def _print_op(self, node_id, level, concise):
        # Walk the plan top-down from the input node and for each level,
        # print the operator and its operand(s).
        PREFIX = '+- '
        CSE_PREFIX = '*- '
        INDENT = '|  '

        out: str = ""

        if self.graph.in_degree(node_id) > 1:
            out += CSE_PREFIX
        else:
            out += PREFIX
        pairs = self.graph.nodes[node_id]
        out += "[{0}] {1}({2})".format(pairs['id'], pairs['name'], pairs['func'])
        if concise:
            try:
                stats = pairs['stats']
            except KeyError:
                stats = None

            if stats is not None:
                out += " {0}".format(stats)
        if not concise and len(pairs['args']) > 0:
            out += " args={0}".format(pairs['args'])
        out += '\n'
        descendants = self.graph.successors(node_id)
        for child in descendants:
            level += 1
            # Add indentation
            for i in range(level):
                out += INDENT
            out += self._print_op(child, level, concise)
            level -= 1

        return out

