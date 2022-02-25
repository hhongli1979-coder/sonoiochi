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
import copy
import math

from enum import Enum
from pandas._libs.lib import no_default, is_scalar

import mindspore.pandas as mpd
from .query_compiler import QueryCompiler as qc
from .graph import DirectedGraph, ValidatedPlan, LogicalPlan, PhysicalPlan


class PlanOpMixin:
    def __init__(self):
        # Initialize to an invalid node id
        self._node_id = 0

    @property
    def node_id(self):
        return self._node_id

    @node_id.setter
    def node_id(self, node_id):
        self._node_id = node_id


class Operator(Enum):
    SOURCE = 0
    SINK = 1
    FILTER = 2  # Support both selection and projection
    JOIN = 3
    UNION = 4
    GROUPBY = 5
    SORT = 6
    WINDOW = 7
    SCALARF = 8
    AGGF = 9
    WINDOWF = 10
    PROJECT = 11
    SELECT = 12

    def __str__(self):
        str_map: dict = {
            Operator.SOURCE: 'Read',
            Operator.SINK: 'Write',
            Operator.FILTER: 'Filter',
            Operator.JOIN: 'Join',
            Operator.UNION: 'Union',
            Operator.GROUPBY: 'Groupby',
            Operator.SORT: 'Sort',
            Operator.WINDOW: 'Window',
            Operator.SCALARF: 'ScalarFn',
            Operator.AGGF: 'AggregateFn',
            Operator.WINDOWF: 'WindowFn',
            Operator.PROJECT: 'Project',
            Operator.SELECT: 'Select'
        }
        try:
            str = str_map[self]
        except KeyError:
            return "Unknown"
        else:
            return str


class Function(Enum):
    DATAFRAME = 1
    SERIES = 2
    READ_CSV = 10
    GROUPBY = 11
    MERGE = 12
    SUM = 20
    COUNT = 21
    ISNA = 30
    SUMW= 40
    COUNTW = 41
    RANK = 42
    COMPOP = 50
    PROJECT1 = 60
    PROJECTN = 61
    SELECT = 62

    def __str__(self):
        str_map: dict = {
            Function.DATAFRAME: 'DataFrame',
            Function.SERIES: 'Series',
            Function.READ_CSV: 'read_csv',
            Function.GROUPBY: 'groupby',
            Function.MERGE: 'merge',
            Function.SUM: 'sum',
            Function.COUNT: 'count',
            Function.ISNA: 'isna',
            Function.SUMW: 'sum',
            Function.COUNTW: 'count',
            Function.RANK: 'rank',
            Function.COMPOP: 'compop',
            Function.PROJECT1: 'project-1',
            Function.PROJECTN: 'project-n',
            Function.SELECT: 'select',
        }
        try:
            str = str_map[self]
        except KeyError:
            return "Unknown"
        else:
            return str


fn_op_map: dict = {
    # Maintain a dictionary of { opname: run-time function }
    # All "run-time" functions must have the same signature of the node id of
    # the current operator followed by its keyword arguments.
    Function.READ_CSV: Operator.SOURCE,
    Function.DATAFRAME: Operator.SOURCE,
    Function.SERIES: Operator.SOURCE,
    Function.GROUPBY: Operator.GROUPBY,
    Function.SUM: Operator.AGGF,
    Function.COUNT: Operator.AGGF,
    Function.ISNA: Operator.SCALARF,
    Function.MERGE: Operator.JOIN,
    Function.COMPOP: Operator.SCALARF,
    Function.PROJECT1: Operator.PROJECT,
    Function.PROJECTN: Operator.PROJECT,
    Function.SELECT: Operator.SELECT,
}


class StatSource(Enum):
    UNKNOWN = 0
    ACTUAL = 1
    INFERRED = 2
    ESTIMATE = 3

    def __str__(self):
        str_map: dict = {
            StatSource.ESTIMATE: 'estimate',
            StatSource.INFERRED: 'inferred',
            StatSource.ACTUAL: 'actual',
            StatSource.UNKNOWN: 'unknown',
        }
        try:
            str = str_map[self]
        except KeyError:
            return 'unknown'
        else:
            return str


class Statistics:
    """
    Statistics() will set nrows and ncolumns to unknown
    Statistics(nrows, ncolumns) will set nrows and ncolumns according and assume these are actual cardinality
    Statistics(nrows) assumes this is from a Series and will set ncolumns to 1.
    """
    def __init__(self, nrows=None, ncolumns=1):
        if nrows is None:
            self._nrows = (math.nan, StatSource.UNKNOWN)
            self._ncolumns = (math.nan, StatSource.UNKNOWN)
        else:
            self._nrows = (nrows, StatSource.ACTUAL)
            self._ncolumns = (ncolumns, StatSource.ACTUAL)

    def __str__(self):
        out = "nrows({0})= {1}, ncols({2})= {3}".format(str(self._nrows[1]), self._nrows[0],
                                                        str(self._ncolumns[1]), self._ncolumns[0])
        return out

    @property
    def nrows(self):
        return self._nrows

    @nrows.setter
    def nrows(self, nrows):
        self._nrows: tuple = nrows

    @property
    def ncolumns(self):
        return self._ncolumns

    @ncolumns.setter
    def ncolumns(self, ncolumns):
        self._ncolumns: tuple = ncolumns

    def actual(self, nrows=None, ncolumns=None):
        if nrows is not None:
            self._nrows = (nrows, StatSource.ACTUAL)
        if ncolumns is not None:
            self._ncolumns = (ncolumns, StatSource.ACTUAL)

    def estimate(self, nrows=None, ncolumns=None):
        if nrows is not None:
            self._nrows = (nrows, StatSource.ESTIMATE)
        if ncolumns is not None:
            self._ncolumns = (ncolumns, StatSource.ESTIMATE)

    def infer(self, nrows=None, ncolumns=None):
        if nrows is not None:
            self._nrows = (nrows, StatSource.INFERRED)
        if ncolumns is not None:
            self._ncolumns = (ncolumns, StatSource.INFERRED)


class Checker:
    def __init__(self, workspace, root, debug):
        plan = ValidatedPlan(workspace, root)
        self.plan = plan
        self.graph = plan.graph
        self.root = plan.root
        self.debug = debug

    def check_read(self, node_id):
        pass

    def check_map(self, node_id):
        pass
        # raise NotImplementedError("Map function is not yet supported in lazy mode.")

    def check_groupby(self, node_id):
        node = self.graph.nodes[node_id]
        assert node['name'] == Operator.GROUPBY
        child_node_id = self.plan.children(node_id)[0]
        child = self.graph.nodes[child_node_id]
        if child['func'] == Function.DATAFRAME:
            axis = node['args']['axis']
            groupby_columns = node['args']['by']
            if groupby_columns is not None:
                if axis == 0:
                    columns = child['args']['columns']
                    if groupby_columns.key not in columns:
                        raise RuntimeError('Groupby columns "{0}" not in the input DataFrame'.format(groupby_columns))

    def check_afunc(self, node_id):
        pass

    def check_join(self, node_id):
        pass

    def check_filter(self, node_id):
        pass

    def run(self):
        # A collection of semantics checking rules
        rule_map = {
            Operator.SOURCE: self.check_read,
            Operator.SCALARF: self.check_map,
            Operator.GROUPBY: self.check_groupby,
            Operator.AGGF: self.check_afunc,
            Operator.JOIN: self.check_join,
            Operator.FILTER: self.check_filter,
        }
        node_ids = self.plan.postorder_nodes(self.root)
        for node_id in node_ids:
            name = self.graph.nodes[node_id]['name']
            try:
                checker = rule_map[name]
            except KeyError:
                continue
            else:
                # Run the checker on the current node
                checker(node_id)

        if self.debug:
            print("=== Logical Plan (after Checker) ===")
            print(self.plan.print(self.root, concise=True))

        # If no semantics error found, return the validated plan
        return self.plan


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


class Optimizer:
    def __init__(self, plan, debug):
        self.opt_plan = plan
        self.opt_graph = plan.graph
        self.opt_root = plan.root
        self.debug = debug

    def run(self):
        # Done nothing at this time
        if self.debug:
            print("=== Physical Plan (after Optimizer) ===")
            print(self.opt_plan.print(self.opt_root, concise=True))

        return self.opt_plan


class Executor:
    def __init__(self, plan, debug):
        self.plan = plan
        self.graph = plan.graph
        self.root = plan.root
        self.debug = debug

    def run_read_csv(self, node_id, **kwargs):
        # Input argument 'node_id' is not used.
        # To conform to the convention of the signature of all "run-time" functions,
        # node_id is passed along with the keyword arguments.
        filepath = kwargs.pop('filepath')
        result_df = qc.read_csv(filepath, **kwargs)
        return result_df

    def run_groupby(self, node_id, **kwargs):
        axis = kwargs.pop('axis')
        by = kwargs.pop('by')
        level = kwargs.pop('level')
        as_index = kwargs.pop('as_index')
        sort = kwargs.pop('sort')
        group_keys = kwargs.pop('group_keys')
        squeeze = kwargs.pop('squeeze')
        observed = kwargs.pop('observed')
        dropna = kwargs.pop('dropna')
        input_node = self.plan.children(node_id)

        # Groupby expects only 1 input
        assert len(input_node) == 1
        # Also check the input dataframe is valid
        input_dataframe = self.plan.result(input_node[0])

        from ..dataframe import DataFrame
        from ..series import Series
        assert isinstance(input_dataframe, (DataFrame, Series))

        result = qc.groupby(input_dataframe,
                            by, axis, level, as_index, sort, group_keys,
                            squeeze, observed, dropna)
        return result

    def run_aggfn(self, node_id, fn, **kwargs):
        # Aggregate function expects exactly 1 input
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        child_id = child_ids[0]
        child = self.graph.nodes[child_id]
        input_dataframe = self.plan.result(child_id)
        if child['func'] == Function.GROUPBY:
            # If its input is a Groupby, the input must be a DataFrameGroupBy object
            from ..groupby import DataFrameGroupBy
            assert isinstance(input_dataframe, DataFrameGroupBy)
            kwargs['op_name'] = fn
            result = self.run_groupby_reduce(node_id, **kwargs)
        else:
            # Input must be a DataFrame
            from ..dataframe import DataFrame
            assert isinstance(input_dataframe, DataFrame)
            axis = kwargs.pop('axis')
            skipna = kwargs.pop('skipna')
            numeric_only = kwargs.pop('numeric_only')
            min_count = kwargs.pop('min_count')
            result = qc.sum(input_dataframe, axis, skipna, numeric_only, min_count, **kwargs)

        return result

    def run_sum(self, node_id, **kwargs):
        result = self.run_aggfn(node_id, 'sum', **kwargs)
        return result

    def run_count(self, node_id, **kwargs):
        result = self.run_aggfn(node_id, 'count', **kwargs)
        return result

    def run_groupby_reduce(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        child_id = child_ids[0]
        from ..groupby import DataFrameGroupBy
        input_dataframe: DataFrameGroupBy = self.plan.result(child_id)

        """
        These five arguments below are not set in the logical plan, they're fetched from its Groupby child.

        drop, axis, by, by_dataframe, by_names
        """
        drop = input_dataframe._drop
        axis = input_dataframe._axis
        by = input_dataframe._by
        by_dataframe = input_dataframe._by_dataframe
        by_names = input_dataframe._by_names

        op_name = kwargs.pop('op_name')
        # Check that op_name exists
        result = qc.groupby_reduce(op_name, input_dataframe, drop, by, axis, by_dataframe, by_names)
        return result

    def run_merge(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        # Check that merge is a binary operator
        assert len(child_ids) == 2
        [left_node, right_node] = child_ids
        left_dataframe = self.plan.result(left_node)
        right_dataframe = self.plan.result(right_node)
        how = kwargs.get('how')
        left_index = kwargs.get('left_index')
        right_index = kwargs.get('right_index')
        if left_index or right_index or how in ['outer', 'cross']:
            raise NotImplementedError("Function not yet supported.")
        else:
            kwargs['left'] = left_dataframe
            kwargs['right'] = right_dataframe
            result = qc.merge(**kwargs)

        return result

    def run_compop(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input = self.plan.result(child_ids[0])
        op = kwargs.pop('op')
        other = kwargs.pop('other')
        result = qc.series_comp_op(input, op, other, None, None, 0)
        return result

    def run_project1(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input = self.plan.result(child_ids[0])
        column = kwargs.pop('column')
        result = qc.getitem_column(input, column)
        return result

    def run_projectn(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input = self.plan.result(child_ids[0])
        columns = kwargs.pop('columns')
        result = qc.getitem_column_array(input, columns)
        return result

    def run_select(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        input = self.plan.result(child_ids[0])
        predicates = kwargs.pop('predicates')
        result = input
        # TODO: We can't generate a plan with multiple predicates in the same SELECT yet.
        #       Hence we only test with one predicate.
        for p in child_ids[1:]:
            key = self.plan.result(p)
            result = qc.getitem_array(result, key)
        return result

    def run(self):
        func_map: dict = {
            Function.READ_CSV: self.run_read_csv,
            Function.GROUPBY: self.run_groupby,
            Function.SUM: self.run_sum,
            Function.COUNT: self.run_count,
            Function.MERGE: self.run_merge,
            Function.COMPOP: self.run_compop,
            Function.PROJECT1: self.run_project1,
            Function.PROJECTN: self.run_projectn,
            Function.SELECT: self.run_select,
        }

        order_of_exec = self.plan.postorder_nodes(self.root)

        for node_id in order_of_exec:
            func = self.graph.nodes[node_id]['func']
            node_id = self.graph.nodes[node_id]['id']

            result = self.plan.result(node_id)
            if result is None:
                # This node has not yet processed. Process it.
                args = self.graph.nodes[node_id]['args']
                # Preserve the original plan
                # Make a copy of the plan arguments
                # TODO: Do we need to preserve the internal rewr plan/opt plan?
                kwargs = copy.deepcopy(args)

                try:
                    func_call = func_map[func]
                except KeyError:
                    raise NotImplementedError("Function not yet supported.")
                else:
                    result = func_call(node_id, **kwargs)
                    result.node_id = node_id
                    self.plan.cache(node_id, result)

            if result is None:
                raise RuntimeError("Result of an intermediate operator is None.")

        final_result = self.plan.result(self.root)
        return final_result


class WorkSpace:
    dag = DirectedGraph()

    @classmethod
    def _cache(cls, node_id, result):
        result.node_id = node_id
        cls.dag.cache(node_id, result)

    @classmethod
    def explain(cls, plan, concise=True):
        node_id = plan.node_id
        out: str = ""
        out += "Plan:" + '\n'
        out += "=====" + '\n'
        out += cls.dag.print(node_id, concise)
        out += "== End ==" + '\n'

        """
        import networkx as nx
        import matplotlib.pyplot as plt
        nx.draw_networkx(cls.dag.graph, pos=nx.bipartite_layout(cls.dag.graph, set(cls.dag.graph[node])),
                         node_shape='s', node_size=450, node_color=None,
                         edge_color='y', arrows=True)
        plt.show()
        """

        return out

    @classmethod
    def _check(cls, workspace, root, debug):
        checker = Checker(workspace, root, debug)
        validated_plan = checker.run()
        return validated_plan

    @classmethod
    def _rewrite(cls, plan, debug):
        rewrite = Rewrite(plan, debug)
        logical_plan = rewrite.run()
        return logical_plan

    @classmethod
    def _optimize(cls, plan, debug):
        # TODO: Generate a physical plan from the logical plan
        optimizer = Optimizer(plan, debug)
        physical_plan = optimizer.run()
        return physical_plan

    @classmethod
    def _execute(cls, plan, debug):
        executor = Executor(plan, debug)
        result = executor.run()
        return result

    @classmethod
    def run(cls, node, debug=False):
        """
        pandas script
            |
         +-------+
         | Parse | -> Pre-validated plan
         +-------+       |
                   +----------+
                   | Semantic |
                   |  check   | -> Validated logical plan
                   +----------+       |
                                  +---------+
                                  | Rewrite | -> Optimal logical plan
                                  +---------+       |
                                              +----------+
                                              | Optimize | -> Physical plan
                                              +----------+       |
                                                           +-------+
                                                           | Build | -> Byte code
                                                           +-------+     |
                                                                     +-----+
                                                                     | Run |
                                                                     +-----+
                                                                         |
        Result <---------------------------------------------------------+

        """

        from .. import config

        try:
            config.mode = 'eager'
            node_id = node.node_id
            # Perform semantic checking
            # This phase does not modify the input plan. It only flags the first error, if any.
            validated_plan = cls._check(cls.dag, node_id, debug)
            # Run the rule-based optimizer to rewrite the validated plan into an optimal logical plan
            logical_plan = cls._rewrite(validated_plan, debug)
            # Run the cost-based optimizer to pick the lowest cost physical plan
            physical_plan = cls._optimize(logical_plan, debug)
            # No "Build" phase yet.
            # We run the plan by processing each operator in the plan in post-order
            result = cls._execute(physical_plan, debug)
        finally:
            config.mode = 'lazy'

        # cache the result?
        cls._cache(node_id, result)
        return result


class LogicalPlanBuilder:
    dag = WorkSpace.dag

    @classmethod
    def cross_reference(cls, node_id, pd_object, materialized=False):
        pd_object.node_id = node_id
        if materialized:
            cls.dag.cache(node_id, pd_object)

    @classmethod
    def leaf_dataframe(cls, df, index, columns):
        stats = Statistics(len(index), len(columns))
        kwargs: dict = {'index': index, 'columns': columns}
        node_id = cls.dag.add_source_node(name=fn_op_map[Function.DATAFRAME], func=Function.DATAFRAME,
                                          stats=stats, **kwargs)
        # Attach the materialized DataFrame object to the node
        cls.cross_reference(node_id, df, materialized=True)
        return df

    @classmethod
    def leaf_series(cls, s, index):
        stats = Statistics(len(index))
        kwargs: dict = {'index': index}
        node_id = cls.dag.add_source_node(name=fn_op_map[Function.SERIES], func=Function.SERIES,
                                          stats=stats, **kwargs)
        # Attach the materialized Series object to the node
        cls.cross_reference(node_id, s, materialized=True)
        return s

    @classmethod
    def read_csv(cls, filepath, **kwargs):
        kwargs['filepath'] = filepath
        node_id = cls.dag.add_source_node(name=fn_op_map[Function.READ_CSV], func=Function.READ_CSV, **kwargs)
        df = mpd.DataFrame()
        cls.cross_reference(node_id, df)
        return df

    @classmethod
    def groupby(
            cls, input_dataframe,
            by=None, axis=0, level=None, as_index=True, sort=True, group_keys=True,
            squeeze: bool = no_default, observed=False, dropna=True
    ):
        # Build a logical operator to represent the groupby()
        kwargs: dict = {'by': by, 'axis': axis, 'level': level, 'as_index': as_index, 'sort': sort,
                        'group_keys': group_keys, 'squeeze': squeeze, 'observed': observed, 'dropna': dropna}
        node_id = cls.dag.add_1op_node(name=fn_op_map[Function.GROUPBY], func=Function.GROUPBY,
                                       child=input_dataframe.node_id, **kwargs)

        from ..groupby import DataFrameGroupBy

        df = DataFrameGroupBy(input_dataframe)
        cls.cross_reference(node_id, df)
        return df

    @classmethod
    def sum(cls, input_dataframe, axis=0, skipna=True, numeric_only=False, min_count=0, **kwargs):
        # Build a logical operator to represent the sum()
        kwargs['axis'] = axis
        kwargs['skipna'] = skipna
        kwargs['numeric_only'] = numeric_only
        kwargs['min_count'] = min_count
        node_id = cls.dag.add_1op_node(name=fn_op_map[Function.SUM], func=Function.SUM,
                                       child=input_dataframe.node_id, **kwargs)
        df = mpd.DataFrame()
        cls.cross_reference(node_id, df)
        return df

    @classmethod
    def count(cls):
        pass

    @classmethod
    def groupby_reduce(cls, op_name, input_dataframe, drop, by, axis, by_dataframe, by_names, **kwargs):
        if op_name == 'count':
            func = Function.COUNT
        elif op_name == 'sum':
            func = Function.SUM
        else:
            raise NotImplementedError("Aggregate function that is not yet supported.")

        node_id = cls.dag.add_1op_node(name=fn_op_map[func], func=func, child=input_dataframe.node_id)
        if isinstance(input_dataframe, mpd.groupby.SeriesGroupBy):
            df = mpd.Series()
        else:
            df = mpd.DataFrame()
        cls.cross_reference(node_id, df)
        return df

    @classmethod
    def merge(cls, **kwargs):
        left = kwargs.pop('left')
        right = kwargs.pop('right')
        operands = [left.node_id, right.node_id]
        node_id = cls.dag.add_op_node(name=fn_op_map[Function.MERGE], func=Function.MERGE,
                                      children=operands, **kwargs)
        df = mpd.DataFrame()
        cls.cross_reference(node_id, df)
        return df

    @classmethod
    def series_comp_op(cls, input_obj, op, other, level=None, fill_value=None, axis=0):
        """
        Comparison operators, i.e., ==, <, <=, >, >=, and !=
        :param input_obj: Series
        :param op: the input comparison operator
        :param other: Series or DataFrame or scalar value (currently only value is supported.)
        :param level: only None is supported
        :param fill_value: only None is supported
        :param axis: 0 or index (only index axis is supported)
        :return: Series of Boolean type of the same shape as the input
        """
        if not isinstance(input_obj, mpd.Series):
            raise NotImplementedError(f"object {type(input_obj).__name__} is not supported yet.")
        # Other semantic checks are done before calling this function.

        # Build a logical operator to represent the comparison operator
        kwargs: dict = {'op': op, 'other': other, 'axis': axis, 'level': level, 'fill_value': fill_value}
        node_id = cls.dag.add_1op_node(name=fn_op_map[Function.COMPOP], func=Function.COMPOP,
                                       child=input_obj.node_id, **kwargs)
        if isinstance(input_obj, mpd.Series):
            new_obj = mpd.Series()
        elif isinstance(input_obj, mpd.DataFrame):
            new_obj = mpd.DataFrame()
        else:
            raise RuntimeError(f"invalid input {type(input_obj).__name__}.")

        cls.cross_reference(node_id, new_obj)
        return new_obj

    @classmethod
    def getitem_array(cls, input_obj, key):
        """

        :param input_obj: input Series or DataFrame
        :param key: can be one of the following forms:
            - an array of column(s), which is equivalent to ???
            - a Series of Boolean values, which will be used to filter rows
            - an expression that evaluated to a Series of Boolean values
        :return: a subset of the input Series or DataFrame
        """
        if isinstance(key, mpd.Series):
            node_id = cls._select(input_obj, key)
        else:
            node_id = cls._project_n_columns(input_obj, key)

        if isinstance(input_obj, mpd.Series):
            new_obj = mpd.Series()
        elif isinstance(input_obj, mpd.DataFrame):
            new_obj = mpd.DataFrame()
        cls.cross_reference(node_id, new_obj)
        return new_obj

    @classmethod
    def _select(cls, input_obj, predicates):
        operands = [input_obj.node_id]
        pred_str = ""
        if isinstance(predicates, list):
            count = 0
            for p in predicates:
                if count > 0:
                    pred_str += ", "
                operands.append(p.node_id)
                pred_str = f"node[{p.nodeid}]"
                count += 1
        else:
            operands.append(predicates.node_id)
            pred_str = f"node[{predicates.node_id}]"
        kwargs: dict = {'predicates': pred_str}
        node_id = cls.dag.add_op_node(name=fn_op_map[Function.SELECT], func=Function.SELECT,
                                      children=operands, **kwargs)
        return node_id

    @classmethod
    def _project_n_columns(cls, input_obj, columns):
        """
        Return a list of column(s) from the input DataFrame, e.g., df[['col1',...]]
        :param input_obj: input DataFrame
        :param column: list of column name(s) of the input DataFrame
        :return: a DataFrame of the projected column(s)
        """
        # columns is a list of str representing column names
        if not isinstance(columns, list) or any(not isinstance(col, str) for col in columns):
            raise RuntimeError("A list of str is expected.")
        kwargs: dict = {'columns': columns}
        node_id = cls.dag.add_1op_node(name=fn_op_map[Function.PROJECTN], func=Function.PROJECTN,
                                       child=input_obj.node_id, **kwargs)
        return node_id

    @classmethod
    def _project_1_column(cls, input_obj, column):
        # column is a str representing a column name
        if not isinstance(column, str):
            # This must be a KeyError exception because in the caller DataFrame.__getitem__,
            # it could be a legitimate error. The caller will catch the KeyError  and proceed further.
            raise KeyError("A str is expected.")
        kwargs: dict = {'column': column}
        node_id = cls.dag.add_1op_node(name=fn_op_map[Function.PROJECT1], func=Function.PROJECT1,
                                       child=input_obj.node_id, **kwargs)
        return node_id

    @classmethod
    def getitem_column(cls, input_obj, column):
        """
        Return one column from the input DataFrame, e.g., df.col1 or df['col1']
        :param input_obj: input DataFrame
        :param column: can be one of the following forms:
            - a str representing a column name of the input DataFrame
            - a sub-plan returning a Series of Boolean type
        :return: a Series of the projected column
        """
        if isinstance(column, mpd.Series):
            node_id = cls._select(input_obj, column)
            new_obj = mpd.DataFrame()
        else:
            # When project out one column e.g., df['col1'], the output is converted to a Series.
            # Note df[['col1']] has a slightly different semantics, the output remains a DataFrame.
            node_id = cls._project_1_column(input_obj, column)
            new_obj = mpd.Series()

        cls.cross_reference(node_id, new_obj)
        return new_obj
