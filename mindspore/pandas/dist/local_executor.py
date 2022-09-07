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
import pandas

#from .query_compiler import QueryCompiler as qc
from ..compiler.query_plan import Function, Operator, fn_op_map
from ..compiler.function_factory import FunctionFactory as ff


class Executor:
    def __init__(self, plan, multi_input=False):
        # def __init__(self, workspace, plan, debug, pr_stats, pr_details):
        #    self.ws = workspace
        #    self.snapshot = workspace.snapshot
        self.plan = plan.create_copy()
        self.graph = plan.graph
        self.root = plan.root
        # variable to say whether input is a single partition or a list of segeral arguments
        # map and reduce ops will not be multi-input as it inly takes one input
        # join would be multi-input=True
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
    '''

    def run_read_csv(self, node_id, **kwargs):
        # Input argument 'node_id' is not used.
        # To conform to the convention of the signature of all "run-time" functions,
        # node_id is passed along with the keyword arguments.
        filepath = kwargs.get('filepath')
        result_df = qc.read_csv(filepath, **kwargs)
        return result_df
    '''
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
        func = self.graph.nodes[node_id]['func']
        if func == Function.UDF:
            fn = kwargs.get('fn')
        else:
            dict_map_exception = {'mean': getattr(ff, 'sum_count')}
            if (str(func) == 'sum') and ('min_count' in kwargs) and (kwargs['min_count'] > 0):
                fn = getattr(ff, 'sum_count')
            else:
                fn = dict_map_exception[str(func)] if str(func) in dict_map_exception else getattr(ff, str(func))
        try:
            if func == Function.MATH:
                # running a math op against a scalar value inside op args
                right_object = kwargs.get('other')
                fn = fn(**kwargs)
                output =  fn(input_frame, right_object)
            else:
                fn = fn(**kwargs)
                output =  fn(input_frame)
        except Exception as e:
            raise("Hit excpetion in map", e)
        return output

    def run_map2(self, node_id, **kwargs):
        func = self.graph.nodes[node_id]['func']
        child_ids = self.plan.children(node_id)
        left_dataframe = self.plan.result(child_ids[0])
        right_dataframe = self.plan.result(child_ids[1])
        fn = getattr(ff, str(func))
        init_fn = fn(**kwargs)
        try:
            output = init_fn(left_dataframe, right_dataframe)
        except Exception as e:
            print('Hit exception in map2', e)
        return output


    def run_reduce(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input_frame = self.plan.result(child_ids[0])
        func = self.graph.nodes[node_id]['func']
        if func == Function.UDF:
            fn = kwargs.get('fn')
        else:
            dict_reduce_exception = {'mean': getattr(ff, 'reduce_mean'), 'sum': getattr(
                ff, 'sum_reduce'), 'count': getattr(ff, 'sum')}
            fn = dict_reduce_exception[str(func)] if str(func) in dict_reduce_exception else getattr(ff, str(func))
            fn = fn(**kwargs)
        if fn is None:
            raise error
        try:
            output =  fn(input_frame)
        except Exception as e:
            print("Hit excpetion in reduce", e)
        return output
        # return qc.reduce(input_frame, fn)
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
        _offset = kwargs['_offset']
        if self.multi_input:
            return self.input[_offset]
        else:
            assert(_offset == 0)
            return self.input[0]

    def run_aux(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        if child_ids:
            df = self.plan.result(child_ids[0])
            return df
        else:
            return self.input[0]

    def run(self, df_list):
        '''
        func_map: dict = {
            Function.READ_CSV: self.run_read_csv,
            Function.GROUPBY: self.run_groupby,
            Function.MERGE: self.run_merge,
            Function.COMPOP: self.run_compop,
            Function.PROJECT1: self.run_project1,
            Function.PROJECTN: self.run_projectn,
            Function.SELECT: self.run_select,
            Function.NODE: self.run_node_reference,
        }
        '''

        #return df_list[0]
        order_of_exec = self.plan.postorder_nodes(self.root)
        # setup input and get the data from KV is needed
        self.input = df_list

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
                    if name == Operator.MAP1:
                        func_call = self.run_map
                    elif name == Operator.MAP2: 
                        func_call = self.run_map2
                    elif name == Operator.REDUCEPARTITIONS:
                        func_call = self.run_reduce
                    elif name == Operator.SOURCE and func == Function.NODE:
                        func_call = self.run_node_reference
                    elif name == Operator.AUX:
                        func_call = self.run_aux
                    elif name == Operator.SINK:
                        func_call = self.run_map
                    else:
                        raise NotImplementedError("Function not yet supported in local_executor.")
                except KeyError:
                    raise NotImplementedError("Function not yet supported.")
                else:
                    '''
                    if not isinstance(func_call, str):
                        self.snapshot.entry(func_call.__name__)
                    else:
                        self.snapshot.entry(func_call)
                    '''

                    try:
                        result = func_call(node_id, **args)
                        self.plan.cache(node_id, result)
                    except Exception as e:
                        print("Exception, in local_exector", name, func,func_call,":", e)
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
