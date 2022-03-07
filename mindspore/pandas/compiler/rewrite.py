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
import math

from .graph import LogicalPlan
from .statistics import Statistics
from .query_plan import Function
from .query_plan import Operator


class Rewrite:
    def __init__(self, plan, debug):
        # Create a new logical plan
        rwr_plan = LogicalPlan()

        in_graph = plan.graph
        in_root = plan.root
        dfs_nodes = plan.preorder_nodes(plan.root)
        old_new_map = dict()
        # walk DFS
        for node_id in dfs_nodes:
            node = in_graph.nodes[node_id]
            new_node_id = rwr_plan.clone_node(node)
            res = plan.result(node_id)
            if res is not None:
                rwr_plan.cache(new_node_id, res)

            old_new_map[node_id] = new_node_id
            if node_id == in_root:
                rwr_plan.root = new_node_id

        for node_id in dfs_nodes:
            edges = plan.edges(node_id)
            for edge in edges:
                new_src_node = old_new_map[edge[0]]
                new_dest_node = old_new_map[edge[1]]
                rwr_plan.add_edge(new_src_node, new_dest_node)

        self.rwr_plan = rwr_plan
        self.rwr_graph = rwr_plan.graph
        self.rwr_root = rwr_plan.root
        self.debug = debug

    def infer_groupby_cardinality(self, node_id):
        stats = Statistics()
        child_ids = self.rwr_plan.children(node_id)
        assert len(child_ids) == 1
        child_id = child_ids[0]
        child_stats = self.rwr_plan.stats(child_id)
        assert child_stats is not None
        if child_stats.ncolumns[0] is not math.nan:
            stats.infer(ncolumns=child_stats.ncolumns[0])
        self.rwr_plan.set_stats(node_id, stats)

    def infer_aggfn_cardinality(self, node_id):
        stats = Statistics()
        cur_node = self.rwr_graph.nodes[node_id]
        child_ids = self.rwr_plan.children(node_id)
        assert len(child_ids) == 1
        child_id = child_ids[0]
        child_stats = self.rwr_plan.stats(child_id)
        assert child_stats is not None
        if self.rwr_graph.nodes[child_id]['func'] == Function.GROUPBY:
            if child_stats.ncolumns[0] is not math.nan:
                stats.infer(ncolumns=child_stats.ncolumns[0])
        else:
            axis = cur_node['args']['axis']
            if axis == 0 and child_stats.ncolumns[0] is not math.nan:
                stats.infer(nrows=child_stats.ncolumns[0], ncolumns=1)
            elif axis == 1 and child_stats.nrows[0] is not math.nan:
                stats.infer(nrows=child_stats.nrows[0], ncolumns=1)
        self.rwr_plan.set_stats(node_id, stats)

    def leaf_node_stats(self, node_id):
        stats = self.rwr_plan.stats(node_id)

        if stats.ncolumns[0] is math.nan and stats.nrows[0] is math.nan:
            # If the leaf node has no statistics, do an estimate
            stats = Statistics()
            # Just set some fake numbers
            stats.estimate(nrows=101, ncolumns=8)
            self.rwr_plan.set_stats(node_id, stats)

    def add_statistics_object(self, node_id):
        if self.rwr_plan.stats(node_id) is None:
            self.rwr_plan.set_stats(node_id, Statistics())

    def bottom_up_rewrite(self):
        # A collection of rewrite rules that work by traversing post-order
        # These rules do not change the structure of the input plan
        rule_map = {
            Operator.SOURCE: self.leaf_node_stats,
            Operator.GROUPBY: self.infer_groupby_cardinality,
            Operator.AGGF: self.infer_aggfn_cardinality,
        }
        node_ids = self.rwr_plan.postorder_nodes(self.rwr_root)
        for node_id in node_ids:
            # Add statistics object to each node in the logical plan if there is one
            # This must be done first as subsequent rules assume there is a stat object
            # in each node of the plan.
            self.add_statistics_object(node_id)

            name = self.rwr_graph.nodes[node_id]['name']
            try:
                rule = rule_map[name]
            except KeyError:
                continue
            else:
                # Run the rewrite rule on the current node
                rule(node_id)

        return self.rwr_plan

    def top_down_rewrite(self):
        # A collection of rewrite rules that work by traversing depth-first-search
        # These rules do not change the structure of the input plan
        rule_map = {
            # TODO: add actual rewrites requires top-down walk
            Operator.GROUPBY: self.infer_groupby_cardinality,
            Operator.AGGF: self.infer_aggfn_cardinality,
        }
        node_ids = self.rwr_plan.preorder_nodes(self.rwr_root)
        for node_id in node_ids:
            name = self.rwr_graph.nodes[node_id]['name']
            try:
                rule = rule_map[name]
            except KeyError:
                continue
            else:
                # Run the checker on the current node
                rule(node_id)

        return self.rwr_plan

    def run(self):
        # Work on a bottom-up analysis and rewrite
        self.bottom_up_rewrite()

        if self.debug:
            print("=== Logical Plan (after Rewrite) ===")
            print(self.rwr_plan.print(self.rwr_root, concise=True))

        return self.rwr_plan
