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

import mindspore.pandas as mpd
from .query_compiler import QueryCompiler as qc
from .graph import DirectedGraph

from pandas._libs.lib import no_default


class LogicalPlan:
    _dag = DirectedGraph()
    _cache_results = dict()  # { node_id: return_value }

    @classmethod
    def _cache(cls, node_id, result):
        result.node_id = node_id
        cls._cache_results[node_id] = result

    @classmethod
    def explain(cls, node, concise=True):
        out: str = ""
        out += "Plan:" + '\n'
        out += "=====" + '\n'
        out += cls._dag.print(node, concise)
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
    def check(cls, node):
        # A list of checker rules
        rule_map = {
            'read': cls._check_read,
            'map': cls._check_map,
            'groupby': cls._check_groupby,
            'afunc': cls._check_afunc,
            'merge': cls._check_join,
            'filter': cls._check_filter,
        }
        graph = cls._dag.graph
        nodes = cls._dag.postorder_nodes(node)
        for cur_node in nodes:
            name = graph.nodes[cur_node]['name']
            try:
                checker = rule_map[name]
            except KeyError:
                continue

            # Run the checker on the current node
            checker(cur_node)

    @classmethod
    def normalize(cls, graph_obj, node):
        return node

    @classmethod
    def rewrite(cls, graph_obj, node):
        return node

    @classmethod
    def optimize(cls, graph_obj, node):
        return node

    @classmethod
    def run(cls, node):
        # Maintain a dictionary of { opname: run-time function }
        # All "run-time" functions must have the same signature of the node id of
        # the current operator followed by its keyword arguments.
        func_map = {
            'read_csv': cls._run_read_csv,
            'groupby': cls._run_groupby,
            'sum': cls._run_sum,
            'count': cls._run_count,
            'merge': cls._run_merge,
        }

        graph = cls._dag.graph
        order_of_exec = cls._dag.postorder_nodes(node)
        for cur_node in order_of_exec:
            name = graph.nodes[cur_node]['name']
            if func_map[name] is None:
                raise NotImplementedError("Function not yet supported.")

            node_id = graph.nodes[cur_node]['id']

            if node_id in cls._cache_results:
                # If the result is already computed and stored in the cache, return it.
                result = cls._cache_results[node_id]
            else:
                args = graph.nodes[cur_node]['args']
                # Preserve the original plan
                # Make a copy of the plan arguments
                kwargs = copy.deepcopy(args)
                result = func_map[name](node_id, **kwargs)

            if result is None:
                raise RuntimeError("Result of an intermediate operator is None.")

        final_result = cls._cache_results[node]
        return final_result

    @classmethod
    def read_csv(cls, filepath, **kwargs):
        kwargs['filepath'] = filepath
        node_id = cls._dag.add_source_node(name='read_csv', **kwargs)
        df = mpd.DataFrame()
        df.node_id = node_id
        return df

    @classmethod
    def _run_read_csv(cls, node_id, **kwargs):
        # Input argument 'node_id' is not used.
        # To conform to the convention of the signature of all "run-time" functions,
        # node_id is passed along with the keyword arguments.
        filepath = kwargs.pop('filepath')
        result_df = qc.read_csv(filepath, **kwargs)
        cls._cache(node_id, result_df)
        return result_df

    @classmethod
    def groupby(
            cls, input_dataframe,
            by=None, axis=0, level=None, as_index=True, sort=True, group_keys=True,
            squeeze: bool = no_default, observed=False, dropna=True
    ):
        # Build a logical operator to represent the groupby()
        kwargs: dict = {'by': by, 'axis': axis, 'level': level, 'as_index': as_index, 'sort': sort,
                        'group_keys': group_keys, 'squeeze': squeeze, 'observed': observed, 'dropna': dropna}
        node_id = cls._dag.add_1op_node(name='groupby', child=input_dataframe.node_id, **kwargs)

        from ..groupby import DataFrameGroupBy

        result = DataFrameGroupBy(input_dataframe)
        # Attach the logical operator (id) to the result
        result.node_id = node_id
        return result

    @classmethod
    def _run_groupby(cls, node_id, **kwargs):
        plan = cls._dag
        return_value = cls._cache_results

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
        input_dataframe = return_value[input_node[0]]
        from ..dataframe import DataFrame
        assert isinstance(input_dataframe, DataFrame)

        result = qc.groupby(input_dataframe,
                            by, axis, level, as_index, sort, group_keys,
                            squeeze, observed, dropna)
        cls._cache(node_id, result)
        return result

    @classmethod
    def sum(cls, input_dataframe, axis=0, skipna=True, numeric_only=False, min_count=0, **kwargs):
        # Build a logical operator to represent the sum()
        kwargs['axis'] = axis
        kwargs['skipna'] = skipna
        kwargs['numeric_only'] = numeric_only
        kwargs['min_count'] = min_count
        node_id = cls._dag.add_1op_node(name='sum', child=input_dataframe.node_id, **kwargs)

        result = mpd.DataFrame()
        # Attach the logical operator (id) to the result
        result.node_id = node_id
        return result

    @classmethod
    def _run_sum(cls, node_id, **kwargs):
        plan = cls._dag
        return_value = cls._cache_results

        # Sum expects only 1 input
        input_node = plan.children(node_id)
        assert len(input_node) == 1
        input_dataframe = return_value[input_node[0]]
        if plan.graph.nodes[input_node[0]]['name'] == 'groupby':
            # If its input is a Groupby, the input must be a DataFrameGroupBy object
            from ..groupby import DataFrameGroupBy
            assert isinstance(input_dataframe, DataFrameGroupBy)
            kwargs['op_name'] = 'sum'
            result = cls._run_groupby_reduce(node_id, **kwargs)
        else:
            # Input must be a DataFrame
            from ..dataframe import DataFrame
            assert isinstance(input_dataframe, DataFrame)
            axis = kwargs.pop('axis')
            skipna = kwargs.pop('skipna')
            numeric_only = kwargs.pop('numeric_only')
            min_count = kwargs.pop('min_count')
            result = qc.sum(input_dataframe, axis, skipna, numeric_only, min_count, **kwargs)

        cls._cache(node_id, result)
        return result

    @classmethod
    def count(cls):
        pass

    @classmethod
    def _run_count(cls, node_id, **kwargs):
        plan = cls._dag
        return_value = cls._cache_results

        # Count expects only 1 input, add code to check
        input_node = plan.children(node_id)
        assert len(input_node) == 1
        input_dataframe = return_value[input_node[0]]
        if plan.graph.nodes[input_node[0]]['name'] == 'groupby':
            # If its input is a Groupby, the input must be a DataFrameGroupBy object
            from ..groupby import DataFrameGroupBy
            assert isinstance(input_dataframe, DataFrameGroupBy)
            kwargs['op_name'] = 'count'
            result = cls._run_groupby_reduce(node_id, **kwargs)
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

        cls._cache(node_id, result)
        return result

    @classmethod
    def groupby_reduce(cls, op_name, input_dataframe, drop, by, axis, by_dataframe, by_names, **kwargs):
        node_id = cls._dag.add_1op_node(name=op_name, child=input_dataframe.node_id)
        if isinstance(input_dataframe, mpd.groupby.SeriesGroupBy):
            result = mpd.Series()
        else:
            result = mpd.DataFrame()
        result.node_id = node_id
        return result

    @classmethod
    def _run_groupby_reduce(cls, node_id, **kwargs):
        plan = cls._dag
        return_value = cls._cache_results

        from ..groupby import DataFrameGroupBy
        input_node = plan.children(node_id)
        input_dataframe: DataFrameGroupBy = return_value[input_node[0]]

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
    def merge(cls, **kwargs):
        left = kwargs.pop('left')
        right = kwargs.pop('right')
        operands = [left.node_id, right.node_id]
        node_id = cls._dag.add_op_node(name='merge', children=operands, **kwargs)
        result = mpd.DataFrame()
        result.node_id = node_id
        return result

    @classmethod
    def _run_merge(cls, node_id, **kwargs):
        plan = cls._dag
        return_value = cls._cache_results
        [left_node, right_node] = plan.children(node_id)
        # Check that merge is a binary operator
        assert len(plan.children(node_id)) == 2
        left_dataframe = return_value[left_node]
        right_dataframe = return_value[right_node]
        how = kwargs.get('how')
        left_index = kwargs.get('left_index')
        right_index = kwargs.get('right_index')
        if left_index or right_index or how in ['outer', 'cross']:
            raise NotImplementedError("Function not yet supported.")
        else:
            kwargs['left'] = left_dataframe
            kwargs['right'] = right_dataframe
            result = qc.merge(**kwargs)

        cls._cache(node_id, result)
        return result

    @classmethod
    def _check_read(cls, node):
        pass

    @classmethod
    def _check_map(cls, node):
        raise NotImplementedError("Map function is not yet supported in lazy mode.")

    @classmethod
    def _check_groupby(cls, node):
        pass

    @classmethod
    def _check_afunc(cls, node):
        pass

    @classmethod
    def _check_join(cls, node):
        pass

    @classmethod
    def _check_filter(cls, node):
        pass

