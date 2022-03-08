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
    def __init__(self, workspace, plan, debug, pr_stats, pr_details):
        self.ws = workspace
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details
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
        if self.debug:
            print("=== Logical Plan (entering Rewrite) ===")
            print(self.rwr_plan.print(self.rwr_root, self.pr_stats, self.pr_details))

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
        return 1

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
        return 1

    def leaf_node_stats(self, node_id):
        stats = self.rwr_plan.stats(node_id)

        if stats.ncolumns[0] is math.nan and stats.nrows[0] is math.nan:
            # If the leaf node has no statistics, do an estimate
            stats = Statistics()
            # Just set some fake numbers
            stats.estimate(nrows=101, ncolumns=8)
            self.rwr_plan.set_stats(node_id, stats)
            return 1

    def merge_sel_proj(self, node_id):
        def check_sel_pattern(children):
            _lhs = _op = _const = None
            if len(children) != 2:
                _matched = 0  # failed
                return _matched, _lhs, _op, _const

            _first_id = children[0]
            _first_op = self.rwr_graph.nodes[_first_id]['name']
            _pred_id = children[1]
            _pred_node = self.rwr_graph.nodes[_pred_id]
            _pred_func = _pred_node['func']
            if _pred_func != Function.COMPOP:
                _matched = 0  # failed
                return _matched, _lhs, _op, _const

            _operands = self.rwr_plan.children(_pred_id)
            _lhs_id = _operands[0]
            _lhs_node = self.rwr_graph.nodes[_lhs_id]
            _lhs_func = _lhs_node['func']
            if _lhs_func != Function.PROJECT1:
                _matched = 0  # failed
                return _matched, _lhs, _op, _const

            _common_child_ids = self.rwr_plan.children(_lhs_id)
            _common_child_id = _common_child_ids[0]
            if _first_op == Operator.PROJECT:
                # merge the select with project
                _proj_child_ids = self.rwr_plan.children(_first_id)
                _proj_child_id = _proj_child_ids[0]
                if _common_child_id == _proj_child_id:
                    """
                    +- [1] Select(select)
                    |  +- [2] Project(project-n) or Project(project-1)
                    |  |  *- [3] <node>
                    |  +- [4] ScalarFn(compop)
                    |  |  +- [5] Project(project-1)
                    |  |  |  *- [3] <same-node-as-above>
                    """
                    _matched = 1  # found pattern 1
                    try:
                        prd = self.rwr_graph.nodes[_first_id]['args']['prd']
                    except KeyError:
                        # No predicate in the Project, we are good.
                        pass
                    else:
                        # TODO: Future extension to rewrite even there is a pred in Project
                        _matched = 0  # failed
                        return _matched, _lhs, _op, _const
                else:
                    _matched = 0  # failed
                    return _matched, _lhs, _op, _const
            elif _first_id == _common_child_id:
                """
                +- [1] Select(select)
                |  *- [2] <node>
                |  +- [3] ScalarFn(compop)
                |  |  +- [4] Project(project-1)
                |  |  |  *- [2] <same-node-as-above>
                """
                _matched = 2  # found pattern 2
            else:
                _matched = 0  # failed
                return _matched, _lhs, _op, _const

            _lhs = _lhs_node['args']['column']
            _op = _pred_node['args']['op']
            _const = _pred_node['args']['other']
            return _matched, _lhs, _op, _const

        cur_node = self.rwr_graph.nodes[node_id]
        child_ids = self.rwr_plan.children(node_id)
        child_id = child_ids[0]
        cur_op = cur_node['name']
        if cur_op == Operator.SELECT:
            child_op = self.rwr_graph.nodes[child_id]['name']
            if child_op == Operator.SELECT:
                # TODO: Future extension to merge the 2 selects
                res = -1
                return res
            else:
                matched, lhs, op, const = check_sel_pattern(child_ids)
                if matched == 1:
                    """
                    Input:
                    +- [1] Select(select)
                    |  +- [2] Project(project-n) or Project(project-1)
                    |  |  *- [3] <node>
                    |  +- [4] ScalarFn(compop)
                    |  |  +- [5] Project(project-1)
                    |  |  |  *- [3] <same-node-as-above>
                    """
                    select_id = node_id
                    project_id = child_id
                    self.rwr_graph.remove_edge(select_id, project_id)
                    parents = self.rwr_plan.parents(select_id)
                    for p in parents:
                        self.rwr_graph.remove_edge(p, select_id)
                        self.rwr_graph.add_edge(p, project_id)
                    if self.rwr_root == select_id:
                        # Re-position the root to the Project
                        self.rwr_root = self.rwr_plan.root = project_id

                    """
                    Output (after rewrite):
                    +- [2] Project(project-n) or Project(project-1) with predicate <lhs><op><const>
                    |  +- [3] <node>

                    If [1] Select is the root node of the plan, we need to set the [2] Project as the new root
                    """
                    # Add the pred to the Project
                    pred_expr = [op, lhs, const]  # stored in post-order
                    project_node = self.rwr_graph.nodes[project_id]
                    project_node['args']['prd'] = pred_expr
                    res = 2
                    return res
                else:
                    # no rewrite
                    res = -2
                    return res
        elif cur_op == Operator.PROJECT:
            child_op = self.rwr_graph.nodes[child_id]['name']
            try:
                prd = self.rwr_graph.nodes[node_id]['args']['prd']
            except KeyError:
                # No predicate in the Project, we are good, continue the rewrite.
                pass
            else:
                # TODO: Future extension to rewrite even there is a pred in Project
                res = -3
                return res

            if child_op == Operator.PROJECT:
                # TODO: Future extension to merge the 2 projects
                res = -4
                return res
            elif child_op == Operator.SELECT:
                # merge the project with select
                project_id = node_id
                select_id = child_id
                sel_child_ids = self.rwr_plan.children(select_id)
                matched, lhs, op, const = check_sel_pattern(sel_child_ids)
                if matched == 2:
                    """
                    Input:
                    +- [1] Project(project-n) or Project(project-1)
                    |  +- [2] Select(select)
                    |  |  *- [3] <node>
                    |  |  +- [4] ScalarFn(compop)
                    |  |  |  +- [5] Project(project-1)
                    |  |  |  |  *- [3] <same-node-as-above>
                    """
                    src_id = sel_child_ids[0]
                    pred_id = sel_child_ids[1]
                    self.rwr_graph.remove_edge(project_id, select_id)
                    self.rwr_graph.add_edge(project_id, src_id)
                    """
                    Output (after rewrite):
                    +- [1] Project(project-n) or Project(project-1) with predicate <lhs><op><const>
                    |  +- [3] <node>
                    """
                    # Add the pred to the Project
                    pred_expr = [op, lhs, const]  # stored in post-order
                    project_node = self.rwr_graph.nodes[project_id]
                    project_node['args']['prd'] = pred_expr
                    res = 2
                    return res
                else:
                    # no rewrite
                    res = -4
                    return res
            else:
                # no rewrite
                res = -5
                return res
        else:
            # no rewrite
            res = -6
            return res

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
                if self.ws.is_disable("rwr", name, rule.__name__):
                    continue
                result = rule(node_id)

        return self.rwr_plan

    def top_down_rewrite(self):
        # A collection of rewrite rules that work by traversing depth-first-search
        # These rules may change the structure of the input plan
        rule_map = {
            Operator.SELECT: self.merge_sel_proj,
            Operator.PROJECT: self.merge_sel_proj,
        }
        fixed_point = False
        while not fixed_point:
            node_ids = self.rwr_plan.preorder_nodes(self.rwr_root)
            fixed_point = True
            for node_id in node_ids:
                name = self.rwr_graph.nodes[node_id]['name']
                try:
                    rule = rule_map[name]
                except KeyError:
                    continue
                else:
                    # Run the rewrite on the current node
                    if self.ws.is_disable("rwr", name, rule.__name__):
                        continue
                    result = rule(node_id)
                    if result > 0:
                        # This rule rewrites something, reset the top-down traversal
                        # by breaking the for-loop to re-collect the nodes in the new plan.
                        if self.debug:
                            print(f"=== After rewriting node {node_id}:{name} " +
                                  f"with rule {rule.__name__} at code point {result} ===")
                            print(self.rwr_plan.print(self.rwr_root, self.pr_stats, self.pr_details))
                        fixed_point = False
                        break

        return self.rwr_plan

    def run(self):
        # Work on a bottom-up analysis and rewrite
        self.bottom_up_rewrite()
        if self.debug:
            print("=== Logical Plan (after bottom-up Rewrite) ===")
            print(self.rwr_plan.print(self.rwr_root, self.pr_stats, self.pr_details))

        self.top_down_rewrite()
        if self.debug:
            print("=== Logical Plan (after top-down Rewrite) ===")
            print(self.rwr_plan.print(self.rwr_root, self.pr_stats, self.pr_details))

        return self.rwr_plan
