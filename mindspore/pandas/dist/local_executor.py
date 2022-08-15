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

#from .query_compiler import QueryCompiler as qc
from ..compiler.query_plan import Function, Operator, fn_op_map
from ..compiler.function_factory import FunctionFactory as ff


class Executor:
    def __init__(self, plan, multi_input=False):
    #def __init__(self, workspace, plan, debug, pr_stats, pr_details):
    #    self.ws = workspace
    #    self.snapshot = workspace.snapshot
        self.plan = plan.create_copy()
        self.graph = plan.graph
        self.root = plan.root
        ##variable to say whether input is a single partition or a list of segeral arguments
        #map and reduce ops will not be multi-input as it inly takes one input
        #join would be multi-input=True
        self.multi_input = multi_input
   #     self.debug = debug
   #     self.pr_stats = pr_stats
   #     self.pr_details = pr_details
    '''
    def is_optional_prd(self, node_id):
        node = self.graph.nodes[node_id]
        if node['name'] != Operator.PROJECT:
            return False
        try:
            node['args']
        except KeyError:
            return False
        else:
            try:
                optional = node['args']['optional']
            except KeyError:
                return False
            else:
                return True if 'prd' in optional else False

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
    '''
    def _run_aggfn(self, node_id, fn, **kwargs):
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
            result = self._run_groupby_reduce(node_id, **kwargs)
            print("GB NOT SUPPROTED YET")
        else:
            # Input must be a DataFrame
            from ..dataframe import DataFrame
            #todo, can be series too
            #assert isinstance(input_dataframe, DataFrame)
            """
            axis = kwargs.pop('axis')
            skipna = kwargs.pop('skipna')
            numeric_only = kwargs.pop('numeric_only')
            min_count = kwargs.pop('min_count')
            ##result = qc.sum(input_dataframe, axis, skipna, numeric_only, min_count, **kwargs)
            fn = getattr(ff, fn)
            init_fn = fn( axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)
            result = init_fn(input_dataframe)
            """
            if fn == 'min':
                axis = kwargs.pop('axis')
                skipna = kwargs.pop('skipna')
                level = kwargs.pop('level')
                numeric_only = kwargs.pop('numeric_only')
                fn = getattr(ff, fn)
                init_fn = fn(axis, skipna, level, numeric_only, **kwargs)
                result = init_fn(input_dataframe)
            elif fn == 'max':
                axis = kwargs.pop('axis')
                skipna = kwargs.pop('skipna')
                level = kwargs.pop('level')
                numeric_only = kwargs.pop('numeric_only')
                fn = getattr(ff, fn)
                init_fn = fn(axis, skipna, level, numeric_only, **kwargs)
                result = init_fn(input_dataframe)
            elif fn == 'sum':
                axis = kwargs.pop('axis')
                skipna = kwargs.pop('skipna')
                numeric_only = kwargs.pop('numeric_only')
                min_count = kwargs.pop('min_count')
                fn = getattr(ff, fn)
                if self.plan.graph.nodes[node_id]['name'] == Operator.REDUCE:
                    init_fn = ff.sum_reduce(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)
                elif min_count > 0:
                    init_fn = ff.sum_count(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)
                else:
                    init_fn = ff.sum(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)
                result = init_fn(input_dataframe)
            elif fn == 'count':
                axis = kwargs.pop('axis')
                numeric_only = kwargs.pop('numeric_only')
                fn = getattr(ff, fn)
                if self.plan.graph.nodes[node_id]['name'] == Operator.REDUCE:
                    init_fn = ff.sum(axis=axis, skipna=False, numeric_only=numeric_only, min_count=0, **kwargs)
                else:
                    init_fn = ff.count(axis=axis, numeric_only=numeric_only, **kwargs)
                result = init_fn(input_dataframe)
            elif fn == 'mean':
                axis = kwargs.pop('axis')
                skipna = kwargs.pop('skipna')
                numeric_only = kwargs.pop('numeric_only')
                fn = getattr(ff, fn)
                if self.plan.graph.nodes[node_id]['name'] == Operator.REDUCE:
                    init_fn = ff.reduce_mean(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)
                else:
                    init_fn = ff.sum_count(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)
                result = init_fn(input_dataframe)
            elif fn == 'median':
                axis = kwargs.pop('axis')
                skipna = kwargs.pop('skipna')
                level = kwargs.pop('level')
                numeric_only = kwargs.pop('numeric_only')
                fn = getattr(ff, fn)
                init_fn = fn(axis, skipna, level, numeric_only, **kwargs)
                result = init_fn(input_dataframe)
            else:
                raise NotImplementedError("Function not yet supported.")

        return result

    def run_sum(self, node_id, **kwargs):
        result = self._run_aggfn(node_id, 'sum', **kwargs)
        return result

    def run_count(self, node_id, **kwargs):
        result = self._run_aggfn(node_id, 'count', **kwargs)
        return result

    def run_min(self, node_id, **kwargs):
        result = self._run_aggfn(node_id, 'min', **kwargs)
        return result

    def run_max(self, node_id, **kwargs):
        result = self._run_aggfn(node_id, 'max', **kwargs)
        return result

    def run_size(self, node_id, **kwargs):
        result = self._run_aggfn(node_id, 'size', **kwargs)
        return result

    def run_mean(self, node_id, **kwargs):
        result = self._run_aggfn(node_id, 'mean', **kwargs)
        return result

    def run_median(self, node_id, **kwargs):
        result = self._run_aggfn(node_id, 'median', **kwargs)
        return result
    '''

    def _run_groupby_reduce(self, node_id, **kwargs):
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
        scalar_other = kwargs.pop('scalar_other')
        result = qc.series_comp_op(input, op, other, scalar_other, None, None, 0)
        return result

    def project_with_pred(self, source, columns, pred):
        op = pred[0]
        lhs = pred[1]
        const = pred[2]
        result = qc.project_with_pred(source, columns, lhs, op, const)
        return result

    def run_project1(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        source = self.plan.result(child_ids[0])

        column = kwargs.pop('column')
        try:
            pred = kwargs.pop('prd')
        except KeyError:
            result = qc.getitem_column(source, column)
        else:
            if self.is_optional_prd(node_id):
                result = qc.getitem_column(source, column)
            else:
                # Evaluate the predicate along with the projection
                result = self.project_with_pred(source, column, pred)
        return result

    def run_projectn(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        source = self.plan.result(child_ids[0])
        try:
            columns = kwargs.pop('columns')
        except KeyError:
            columns = source.columns
        try:
            pred = kwargs.pop('prd')
        except KeyError:
            result = qc.getitem_column_array(source, columns)
        else:
            if self.is_optional_prd(node_id):
                result = qc.getitem_column_array(source, columns)
            else:
                # Evaluate the predicate along with the projection
                result = self.project_with_pred(source, columns, pred)
        return result
    '''
    def run_map(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1 
        input_frame = self.plan.result(child_ids[0])
        fn = kwargs.pop('fn')
        return fn(input_frame)
        #return qc.map(input_frame, fn) 

    def run_reduce(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input_frame = self.plan.result(child_ids[0])
        fn = kwargs.pop('fn')
        if fn is None:
            raise error
        return fn(input_frame)
        #return qc.reduce(input_frame, fn) 
    ''' 
    #maybe in future we have nested dtask chains??
    def run_task_chain(self, node_id, **kwargs):
        _graph = kwargs['_graph']
        func = self.graph.nodes[node_id]['func']
        node_id = self.graph.nodes[node_id]['id']
        name = self.graph.nodes[node_id]['name']
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input_frame = self.plan.result(child_ids[0])
        fn = (lambda df: ff.task_chain(_graph, df))
        if fn is None:
            raise error
        if name == Operator.REDUCE:
            return qc.reduce(input_frame, fn) 
        else:
            return qc.map(input_frame, fn)




    def run_select(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        input = self.plan.result(child_ids[0])
        result = input
        # TODO: We can't generate a plan with multiple predicates in the same SELECT yet.
        #       Hence we only test with one predicate.
        for p in child_ids[1:]:
            key = self.plan.result(p)
            result = qc.getitem_array(result, key)
        return result
    '''

    def run_node_reference(self, node_id, **kwargs):
        _id = kwargs['_id']
        _offset = kwargs['_offset']
        if self.multi_input:
           return self.input[offset]
        else:
            assert(_offset ==0)
            return self.input

    def run(self, df):
        '''
        func_map: dict = {
            Function.READ_CSV: self.run_read_csv,
            Function.GROUPBY: self.run_groupby,
            Function.SUM: self.run_sum,
            Function.COUNT: self.run_count,
            Function.MAX: self.run_max,
            Function.MIN: self.run_min,
            Function.SIZE: self.run_size,
            Function.MEAN: self.run_mean,
            Function.MEDIAN: self.run_median,
            Function.MERGE: self.run_merge,
            Function.COMPOP: self.run_compop,
            Function.PROJECT1: self.run_project1,
            Function.PROJECTN: self.run_projectn,
            Function.SELECT: self.run_select,
            Function.NODE: self.run_node_reference,
        }
        '''


        func_map: dict = {
            Function.NODE: self.run_node_reference,
            Function.SUM: self.run_sum,
            Function.COUNT: self.run_count,
            Function.MAX: self.run_max,
            Function.MIN: self.run_min,
            Function.SIZE: self.run_size,
            Function.MEAN: self.run_mean,
            Function.MEDIAN: self.run_median,
        }

        order_of_exec = self.plan.postorder_nodes(self.root)
        ##setup input and get the data from KV is needed
        self.input = df

        for node_id in order_of_exec:
            func = self.graph.nodes[node_id]['func']
            node_id = self.graph.nodes[node_id]['id']
            name = self.graph.nodes[node_id]['name']

            result = self.plan.result(node_id)
            if result is None:
                # This node has not yet processed. Process it.
                args = self.graph.nodes[node_id]['args']
                # Preserve the original plan
                # Make a copy of the plan arguments
                # TODO: Do we need to preserve the internal rewr plan/opt plan?
                ###kwargs = copy.deepcopy(args)
                kwargs = args

                try:
                    '''
                    if name == Operator.REGION or name == Operator.TASKCHAIN:
                        ##run Region or taskchain
                        temp_exec = Executor(self.ws,func, self.debug, self.pr_stats, self.pr_details)
                        result = temp_exec.run()
                        result.node_id = node_id
                        self.plan.cache(node_id, result)
                        continue
                    elif func == Function.TASKCHAIN:
                         func = self.run_task_chain
                    '''
                    if func == Function.UDF:
                        if self.graph.nodes[node_id]['name'] == Operator.MAP1:
                            func_call = self.run_map
                        elif self.graph.nodes[node_id]['name'] == Operator.REDUCE:
                            func_call = self.run_reduce
                        else:
                            print("UDF function not supported", name)

                    else: 
                        func_call = func_map[func]
                        #print("function not supported in local executor yet!!!", func)
                except KeyError:
                    raise NotImplementedError("Function not yet supported.")
                else:
                    '''
                    if not isinstance(func_call, str):
                        self.snapshot.entry(func_call.__name__)
                    else:
                        self.snapshot.entry(func_call)
                    '''

                    result = func_call(node_id, **kwargs)
                    self.plan.cache(node_id, result)
                    '''
                    if not isinstance(func_call, str):
                        self.snapshot.exit(func_call.__name__)
                    else:
                        self.snapshot.exit(func_call)
                    '''

            if result is None:
                raise RuntimeError("Result of an intermediate operator is None.")

        final_result = self.plan.result(self.root)
        return final_result
