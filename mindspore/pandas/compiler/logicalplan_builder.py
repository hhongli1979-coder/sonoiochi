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
import mindspore.pandas as mpd

from pandas._libs.lib import no_default
from .query_plan import Function, fn_op_map
from .statistics import Statistics
from .workspace import WorkSpace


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
