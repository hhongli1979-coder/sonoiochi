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
from pandas._libs.lib import no_default

import mindspore.pandas as mpd
from .query_compiler import QueryCompiler as qc
from .graph import DirectedGraph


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
}


class StatSource(Enum):
    UNKNOWN = 0
    ACTUAL = 1
    INFERRED = 2
    ESTIMATE = 3

    def __str__(self):
        str_map: dict = {
            StatSource.ESTIMATE: 'Estimate',
            StatSource.INFERRED: 'Inferred',
            StatSource.ACTUAL: 'Actual',
            StatSource.UNKNOWN: 'Unknown',
        }
        try:
            str = str_map[self]
        except KeyError:
            return "Unknown"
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


class Checker:
    @classmethod
    def check_read(cls, graph, node_id):
        pass

    @classmethod
    def check_map(cls, graph, node_id):
        raise NotImplementedError("Map function is not yet supported in lazy mode.")

    @classmethod
    def check_groupby(cls, graph, node_id):
        node = graph.node(node_id)
        assert node['name'] == Operator.GROUPBY
        child_node_id = graph.children(node_id)[0]
        child = graph.node(child_node_id)
        if child['func'] == Function.DATAFRAME:
            axis = node['args']['axis']
            groupby_columns = node['args']['by']
            if groupby_columns is not None:
                if axis == 0:
                    columns = child['args']['columns']
                    if groupby_columns not in columns:
                        raise RuntimeError('Groupby columns "{0}" not in the input DataFrame'.format(groupby_columns))

    @classmethod
    def check_afunc(cls, graph, node_id):
        pass

    @classmethod
    def check_join(cls, graph, node_id):
        pass

    @classmethod
    def check_filter(cls, graph, node_id):
        pass


class Executor:
    @classmethod
    def run_read_csv(cls, node_id, **kwargs):
        # Input argument 'node_id' is not used.
        # To conform to the convention of the signature of all "run-time" functions,
        # node_id is passed along with the keyword arguments.
        filepath = kwargs.pop('filepath')
        result_df = qc.read_csv(filepath, **kwargs)
        Plan.cache(node_id, result_df)
        return result_df

    @classmethod
    def run_groupby(cls, node_id, **kwargs):
        plan = Plan.graph()

        axis = kwargs.pop('axis')
        by = kwargs.pop('by')
        level = kwargs.pop('level')
        as_index = kwargs.pop('as_index')
        sort = kwargs.pop('sort')
        group_keys = kwargs.pop('group_keys')
        squeeze = kwargs.pop('squeeze')
        observed = kwargs.pop('observed')
        dropna = kwargs.pop('dropna')
        input_node = plan.children(node_id)

        # Groupby expects only 1 input
        assert len(input_node) == 1
        # Also check the input dataframe is valid
        input_dataframe = Plan.cached_result(input_node[0])
        from ..dataframe import DataFrame
        assert isinstance(input_dataframe, DataFrame)

        result = qc.groupby(input_dataframe,
                            by, axis, level, as_index, sort, group_keys,
                            squeeze, observed, dropna)
        Plan.cache(node_id, result)
        return result

    @classmethod
    def run_sum(cls, node_id, **kwargs):
        plan = Plan.graph()

        # Sum expects only 1 input
        input_node = plan.children(node_id)
        assert len(input_node) == 1
        input_dataframe = Plan.cached_result(input_node[0])
        if plan.graph.nodes[input_node[0]]['func'] == Function.GROUPBY:
            # If its input is a Groupby, the input must be a DataFrameGroupBy object
            from ..groupby import DataFrameGroupBy
            assert isinstance(input_dataframe, DataFrameGroupBy)
            kwargs['op_name'] = 'sum'
            result = cls.run_groupby_reduce(node_id, **kwargs)
        else:
            # Input must be a DataFrame
            from ..dataframe import DataFrame
            assert isinstance(input_dataframe, DataFrame)
            axis = kwargs.pop('axis')
            skipna = kwargs.pop('skipna')
            numeric_only = kwargs.pop('numeric_only')
            min_count = kwargs.pop('min_count')
            result = qc.sum(input_dataframe, axis, skipna, numeric_only, min_count, **kwargs)

        Plan.cache(node_id, result)
        return result

    @classmethod
    def run_count(cls, node_id, **kwargs):
        plan = Plan.graph()

        # Count expects only 1 input, add code to check
        input_node = plan.children(node_id)
        assert len(input_node) == 1
        input_dataframe = Plan.cached_result(input_node[0])
        if plan.graph.nodes[input_node[0]]['func'] == Function.GROUPBY:
            # If its input is a Groupby, the input must be a DataFrameGroupBy object
            from ..groupby import DataFrameGroupBy
            assert isinstance(input_dataframe, DataFrameGroupBy)
            kwargs['op_name'] = 'count'
            result = cls.run_groupby_reduce(node_id, **kwargs)
        else:
            raise NotImplementedError("Function not yet supported.")
            """
            Input must be a DataFrame

            from ..dataframe import DataFrame
            assert isinstance(input_dataframe, DataFrame)

            axis = kwargs.pop('axis')
            skipna = kwargs.pop('skipna')
            numeric_only = kwargs.pop('numeric_only')
            min_count - kwargs.pop('min_count')
            result = qc.count(input_dataframe, axis, skipna, numeric_only, min_count, **kwargs)
            """

        Plan.cache(node_id, result)
        return result

    @classmethod
    def run_groupby_reduce(cls, node_id, **kwargs):
        plan = Plan.graph()

        from ..groupby import DataFrameGroupBy
        input_node = plan.children(node_id)
        input_dataframe: DataFrameGroupBy = Plan.cached_result(input_node[0])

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

    @classmethod
    def run_merge(cls, node_id, **kwargs):
        plan = Plan.graph()
        [left_node, right_node] = plan.children(node_id)
        # Check that merge is a binary operator
        assert len(plan.children(node_id)) == 2
        left_dataframe = Plan.cached_result(left_node)
        right_dataframe = Plan.cached_result(right_node)
        how = kwargs.get('how')
        left_index = kwargs.get('left_index')
        right_index = kwargs.get('right_index')
        if left_index or right_index or how in ['outer', 'cross']:
            raise NotImplementedError("Function not yet supported.")
        else:
            kwargs['left'] = left_dataframe
            kwargs['right'] = right_dataframe
            result = qc.merge(**kwargs)

        Plan.cache(node_id, result)
        return result


class Plan:
    _dag = DirectedGraph()
    _cache_results = dict()  # { node_id: return_value }

    @classmethod
    def graph(cls):
        return cls._dag

    @classmethod
    def cache(cls, node_id, result):
        result.node_id = node_id
        cls._cache_results[node_id] = result

    @classmethod
    def cached_result(cls, node_id):
        try:
            result = cls._cache_results[node_id]
        except KeyError:
            raise RuntimeError("Cached result not found.")
        else:
            return result

    @classmethod
    def explain(cls, plan, concise=True):
        out: str = ""
        out += "Plan:" + '\n'
        out += "=====" + '\n'
        out += cls._dag.print(plan, concise)
        out += "== End ==" + '\n'

        """
        import networkx as nx
        import matplotlib.pyplot as plt
        nx.draw_networkx(cls._dag.graph, pos=nx.bipartite_layout(cls._dag.graph, set(cls._dag.graph[node])),
                         node_shape='s', node_size=450, node_color=None,
                         edge_color='y', arrows=True)
        plt.show()
        """

        return out

    @classmethod
    def check(cls, plan):
        # A list of checker rules
        rule_map = {
            Operator.SOURCE: Checker.check_read,
            Operator.SCALARF: Checker.check_map,
            Operator.GROUPBY: Checker.check_groupby,
            Operator.AGGF: Checker.check_afunc,
            Operator.JOIN: Checker.check_join,
            Operator.FILTER: Checker.check_filter,
        }
        graph = Plan.graph()
        node_ids = graph.postorder_nodes(plan)
        for node_id in node_ids:
            name = graph.node(node_id)['name']
            try:
                checker = rule_map[name]
            except KeyError:
                continue
            else:
                # Run the checker on the current node
                checker(graph, node_id)

    @classmethod
    def rewrite(cls, plan):
        graph = Plan.graph()
        # new graph
        graph2 = DirectedGraph()
        node_id = graph.node(plan)
        dfs_nodes = graph.preorder_nodes(plan)
        """
        # walk DFS
        for node in dfs_nodes:
            graph2.add_op_node()
            children = graph.children(node_id)
            graph2.add_node()
        """

        return plan

    @classmethod
    def optimize(cls, graph_obj, plan):
        return plan

    @classmethod
    def execute(cls, plan):
        graph = Plan.graph()
        order_of_exec = graph.postorder_nodes(plan)
        func_map: dict = {
            Function.READ_CSV: Executor.run_read_csv,
            Function.GROUPBY: Executor.run_groupby,
            Function.SUM: Executor.run_sum,
            Function.COUNT: Executor.run_count,
            Function.MERGE: Executor.run_merge,
        }

        for node_id in order_of_exec:
            name = graph.node(node_id)['name']
            func = graph.node(node_id)['func']
            node_id = graph.node(node_id)['id']

            if node_id in cls._cache_results:
                # If the result is already computed and stored in the cache, return it.
                result = cls._cache_results[node_id]
            else:
                args = graph.node(node_id)['args']
                # Preserve the original plan
                # Make a copy of the plan arguments
                kwargs = copy.deepcopy(args)

                try:
                    func_call = func_map[func]
                except KeyError:
                    raise NotImplementedError("Function not yet supported.")
                else:
                    result = func_call(node_id, **kwargs)

            if result is None:
                raise RuntimeError("Result of an intermediate operator is None.")

        final_result = cls._cache_results[plan]
        return final_result

    @classmethod
    def run(cls, plan):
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

        config.mode = 'eager'
        # Perform semantic checking
        # This phase does not modify the input plan. It only flags the first error, if any.
        cls.check(plan)
        # Run the rule-based optimizer to rewrite the normalized plan into an optimal plan
        optimal_plan = cls.rewrite(plan)
        # Run the cost-based optimizer to pick the lowest cost physical plan
        graph3 = DirectedGraph()
        physical_plan = cls.optimize(graph3, optimal_plan)
        # No "Build" phase yet.
        # We run the plan by processing each operator in the plan in post-order
        result = cls.execute(physical_plan)
        config.mode = 'lazy'

        return result


class LogicalPlanBuilder:
    @classmethod
    def leaf_dataframe(cls, df, index, columns):
        stats = Statistics(len(index), len(columns))
        kwargs: dict = {'index': index, 'columns': columns}
        node_id = Plan.graph().add_source_node(name=fn_op_map[Function.DATAFRAME], func=Function.DATAFRAME,
                                               stats=stats, **kwargs)
        df.node_id = node_id

        Plan.cache(node_id, df)
        return df

    @classmethod
    def leaf_series(cls, s, index):
        stats = Statistics(len(index))
        kwargs: dict = {'index': index}
        node_id = Plan.graph().add_source_node(name=fn_op_map[Function.SERIES], func=Function.SERIES,
                                               stats=stats, **kwargs)
        s.node_id = node_id
        Plan.cache(node_id, s)
        return s

    @classmethod
    def read_csv(cls, filepath, **kwargs):
        stats = Statistics()
        stats.ncolumns = (101, StatSource.ACTUAL)
        kwargs['filepath'] = filepath
        node_id = Plan.graph().add_source_node(name=fn_op_map[Function.READ_CSV], func=Function.READ_CSV,
                                               stats=stats, **kwargs)
        df = mpd.DataFrame()
        df.node_id = node_id
        return df

    @classmethod
    def groupby(
            cls, input_dataframe,
            by=None, axis=0, level=None, as_index=True, sort=True, group_keys=True,
            squeeze: bool = no_default, observed=False, dropna=True
    ):
        # Build a logical operator to represent the groupby()
        stats = Statistics()
        stats.nrows = (math.nan, StatSource.UNKNOWN)
        child_node = Plan.graph().node(input_dataframe.node_id)
        try:
            child_stats = child_node['stats']
        except KeyError:
            raise RuntimeError('Attribute "stats" is missing')
        else:
            if child_stats is None:
                stats.ncolumns = None
            else:
                stats.ncolumns = (child_stats.ncolumns[0], StatSource.INFERRED)
        kwargs: dict = {'by': by, 'axis': axis, 'level': level, 'as_index': as_index, 'sort': sort,
                        'group_keys': group_keys, 'squeeze': squeeze, 'observed': observed, 'dropna': dropna}
        node_id = Plan.graph().add_1op_node(name=fn_op_map[Function.GROUPBY], func=Function.GROUPBY,
                                            stats=stats, child=input_dataframe.node_id, **kwargs)

        from ..groupby import DataFrameGroupBy

        result = DataFrameGroupBy(input_dataframe)
        # Attach the logical operator (id) to the result
        result.node_id = node_id
        return result

    @classmethod
    def sum(cls, input_dataframe, axis=0, skipna=True, numeric_only=False, min_count=0, **kwargs):
        # Build a logical operator to represent the sum()
        stats = Statistics()
        stats.nrows = (1, StatSource.INFERRED)
        child_node = Plan.graph().node(input_dataframe.node_id)
        try:
            child_stats = child_node['stats']
        except KeyError:
            raise RuntimeError('Attribute "stats" is missing')
        else:
            if child_stats is None:
                stats.ncolumns = None
            else:
                if axis == 0:
                    stats.ncolumns = (1, StatSource.INFERRED)
                    stats.nrows = (child_stats.ncolumns[0], StatSource.INFERRED)
                elif axis == 1:
                    stats.ncolumns = (1, StatSource.INFERRED)
                    stats.nrows = (child_stats.nrows[0], StatSource.INFERRED)

        kwargs['axis'] = axis
        kwargs['skipna'] = skipna
        kwargs['numeric_only'] = numeric_only
        kwargs['min_count'] = min_count
        node_id = Plan.graph().add_1op_node(name=fn_op_map[Function.SUM], func=Function.SUM,
                                            stats=stats, child=input_dataframe.node_id, **kwargs)

        result = mpd.DataFrame()
        # Attach the logical operator (id) to the result
        result.node_id = node_id
        return result

    @classmethod
    def count(cls):
        pass

    @classmethod
    def groupby_reduce(cls, op_name, input_dataframe, drop, by, axis, by_dataframe, by_names, **kwargs):
        stats = Statistics()
        stats.nrows = (math.nan, StatSource.UNKNOWN)
        child_node = Plan.graph().node(input_dataframe.node_id)
        try:
            child_stats = child_node['stats']
        except KeyError:
            raise RuntimeError('Attribute "stats" is missing')
        else:
            if child_stats is None:
                stats.ncolumns = None
            else:
                stats.ncolumns = (child_stats.ncolumns[0], StatSource.INFERRED)

        if op_name == 'count':
            func = Function.COUNT
        elif op_name == 'sum':
            func = Function.SUM
        else:
            raise NotImplementedError("Aggregate function that is not yet supported.")

        node_id = Plan.graph().add_1op_node(name=fn_op_map[func], func=func,
                                            stats=stats, child=input_dataframe.node_id)
        if isinstance(input_dataframe, mpd.groupby.SeriesGroupBy):
            result = mpd.Series()
        else:
            result = mpd.DataFrame()
        result.node_id = node_id
        return result

    @classmethod
    def merge(cls, **kwargs):
        left = kwargs.pop('left')
        right = kwargs.pop('right')
        operands = [left.node_id, right.node_id]
        node_id = Plan.graph().add_op_node(name=fn_op_map[Function.MERGE], func=Function.MERGE,
                                           children=operands, **kwargs)
        result = mpd.DataFrame()
        result.node_id = node_id
        return result


