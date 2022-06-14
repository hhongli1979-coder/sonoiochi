from collections import OrderedDict, defaultdict
import copy
import operator as operator
import pandas
import numpy as np
import math
import mindspore.pandas as mpd
from mindspore.pandas.util import *
from mindspore.pandas.backend.base_frame import BaseFrame
import mindspore.pandas.backend.eager.multithread_operators as mt_ops
import mindspore.pandas.backend.eager.partition_operators as st_ops
import mindspore.pandas.backend.eager.multiprocess_operators as mp_ops

if mpd.config.concurrency in ["multiprocess", "plasma", "ray", "yr"]:
    from .ds_partition import DSPartition as Partition
else:
    from .partition import Partition


class EagerFrame(BaseFrame):
    def __init__(self, partitions=None):
        """
        Parameters:
        ----------
        partitions: numpy 2D array
        """
        if mpd.config.concurrency in ["multiprocess", "plasma", "ray", "yr"]:
            self.ops = mp_ops
        elif mpd.config.concurrency == "multithread":
            self.ops = mt_ops
        else:
            self.ops = st_ops

        #create an empty frame
        if partitions is None:
            part = Partition.put(pandas.DataFrame())
            self.partitions = np.array([part])
        else:
            self.partitions = partitions

    @property
    def index(self):
        return self.index_from_partitions()

    @property
    def columns(self):
        return self.columns_from_partitions()

    @property
    def num_rows(self):
        row_count = 0
        for first_col in self.partitions.T[0]:
            row_count += first_col.num_rows
        return row_count

    @property
    def num_cols(self):
        col_count = 0
        for first_row in self.partitions[0]:
            col_count += first_row.num_cols
        return col_count

    @property
    def shape(self):
        return self.num_rows, self.num_cols

    @property
    def partition_shape(self):
        return self.partitions.shape

    @property
    def axes(self):
        return [self.index, self.columns]

    def index_from_partitions(self):
        index0 = self.partitions[0, 0].index
        index = index0
        for part in self.partitions[1:, 0]:
            index = index.append(part.index)
        return index

    def set_index(self, new_labels):
        self.ops.set_index(self.partitions, new_labels)

    def setitem_element(self, set_item_fn, *args, **kwargs):
        """
        picking up the specific partion and updating that partition only to improve performance
        """
        is_series = kwargs['is_series']
        #Dataframe
        if not is_series:
            assert len(args) == 3
            index_col = self.columns.tolist().index(args[0])
            index_row = self.index.tolist().index(args[1])
            part_loc_col, _ = self.get_internal_loc(index_col,1)
            part_loc_row, _ = self.get_internal_loc(index_row,0)
            original_part = self.partitions[part_loc_row][part_loc_col]
            part_value = set_item_fn(original_part.get(), is_series)
            new_part = original_part.put(part_value)
            original_part.update(new_part)
            self.ops.reset_coord(self.partitions)
        #Series
        else:
            key = kwargs['key']
            index_row = self.index.tolist().index(key)
            part_loc_row, _ = self.get_internal_loc(index_row,0)
            original_part = self.partitions[part_loc_row][0]
            part_value = set_item_fn(original_part.get(), is_series)
            new_part = original_part.put(part_value)
            original_part.update(new_part)
            self.ops.reset_coord(self.partitions)
        return

    def append(self, other):
        df_row_split_points = self.get_axis_split_points(axis=1)
        df_in = self.axis_repartition(axis=1, by='split_pos', by_data=df_row_split_points)
        df_other = other.axis_repartition(axis=1, by='split_pos', by_data=df_row_split_points)
        new_part = np.append(df_in.partitions, df_other.partitions, axis=0)
        # update the coord of the appended new partitions
        self.ops.reset_coord(new_part)
        return EagerFrame(new_part) 

    def columns_from_partitions(self):
        column0 = self.partitions[0, 0].columns
        if column0 is None: #Series has no column
            return None
        else:
            columns = column0
            for i, part in enumerate(self.partitions[0, 1:]):
                columns = columns.append(part.columns)
            return columns


    def __getitem__(self, key):
        self.ops.flush(self.partitions)
        df = self.ops.to_pandas(self.partitions)
        return df[key]

    def get_columns_with_pred_2(self, columns, lhs, op, rhs):
        """
        This code is not enable. It implements an alternative of `get_columns_with_pred` by applying
        the predicate in parallel. We did not see any performance benefit from running in multi-threading
        environment.
        """
        all_columns = self.columns_from_partitions()
        if all_columns is None:
            columns_ids = None
        else:
            column_ids = []
            try:
                if isinstance(columns, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
                    columns_ids = all_columns.get_indexer_for(columns)
                    column_ids.sort()
                elif hashable(columns):
                    all_columns_list = all_columns.to_list()
                    column_ids = [all_columns_list.index(columns)]
            except TypeError:
                print(f'type {type(columns)} is not a supported column type')

        # Input: predicate
        # Output: N partitions of an 1-column DataFrame containing row ids
        pred_eval_func = PredEval(lhs, op, rhs)
        row_id_parts: Partition = self.ops.map(self.partitions, pred_eval_func)
        # Consolidate the row ids from all partitions into a single 1-column DataFrame
        row_ids = []
        for row_part in row_id_parts:
            for part in row_part:
                # N rows, 1 column (N >= 0)
                row_ids += list(part.data.values[:, 0])

        result = self.mask(row_ids, column_ids)
        return result

    def apply_predicate(self, lhs, op, rhs):
        column_name = lhs
        all_columns_list = self.columns_from_partitions().tolist()
        column_id = all_columns_list.index(column_name)
        if op == 'eq':
            func = operator.eq
        elif op == 'gt':
            func = operator.gt
        elif op == 'lt':
            func = operator.lt
        elif op == 'ge':
            func = operator.ge
        elif op == 'le':
            func = operator.le
        elif op == 'ne':
            func = operator.ne

        rows_ids = []
        expr = 'df.' + lhs + '.values.__' + op + '__(' + str(rhs) + ')'
        for row_part in self.partitions:
            for part in row_part:
                df = part.data
                if lhs in df.columns:
                    np_array = eval(expr)
                    rows_ids += list(df.index[np_array])
        return rows_ids

    def get_columns(self, columns, lhs=None, op=None, rhs=None, is_series=False):
        all_columns = self.columns_from_partitions()
        if all_columns is None:
            columns_ids = None
        else:
            columns_ids = []
            try:
                if isinstance(columns, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
                    columns_ids = all_columns.get_indexer_for(columns)
                    columns_ids = np.sort(columns_ids)
                elif hashable(columns):
                    all_columns_list = all_columns.to_list()
                    columns_ids = [all_columns_list.index(columns)]
            except TypeError:
                print(f'type {type(columns)} is not a supported column type')
        if lhs is None:
            row_ids = None
        else:
            # Evaluate the predicate
            row_ids = self.apply_predicate(lhs, op, rhs)

        output_eagerframe = self.mask(row_ids, columns_ids, is_series)
        return output_eagerframe

    def get_rows(self, indices):
        all_indices = self.index_from_partitions()
        indices_ids = []
        try:
            if isinstance(indices, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
                indices_ids = all_indices.get_indexer_for(indices)
                indices_ids = np.sort(indices_ids)
            elif hashable(indices):
                indices_ids = all_indices.get_indexer_for(indices)
            elif isinstance(indices, slice):
                indices_ids = indices
            output_eagerframe = self.mask(indices_ids, None)
            return output_eagerframe
        except TypeError:
            print(f'type {type(indices)} is not a supported index type')

    def map(self, map_func, fuse=False, pass_coord=False, **kwargs):
        if self.partitions.shape == (1,1):
            frame = self.repartition(mpd.config.partition_shape)
        else:
            frame = self
        if mpd.config.concurrency in ["multiprocess", "plasma", "ray"]:
            output_partitions = frame.ops.map(frame.partitions, map_func, fuse, pass_coord=pass_coord, **kwargs)
        else:
            output_partitions = frame.ops.map(frame.partitions, map_func, pass_coord, **kwargs)
        return EagerFrame(output_partitions)

    def injective_map(self, cond, other, func, is_scalar=False, need_repartition=False):
        if cond is None:
            cond_partitions = None
        else:
            if need_repartition:
                df_row_split_points = self.get_axis_split_points(axis=0)
                cond_row_split_points = cond.get_axis_split_points(axis=0)
                if not np.array_equal(df_row_split_points, cond_row_split_points):
                    cond = cond.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
            cond_partitions = cond.partitions
        if is_scalar:
            output_partitions = self.ops.injective_map(self.partitions, cond_partitions, other, func, is_scalar)
        else:
            output_partitions = self.ops.injective_map(self.partitions, cond_partitions, other.partitions, func, is_scalar)
        return EagerFrame(output_partitions)

    def reduce(self, reduce_func, axis=0):
        output_partitions = self.ops.reduce(self.partitions, reduce_func, axis=axis)
        if axis == 0 and isinstance(output_partitions[0,0].get(), pandas.Series):
            output_partitions = output_partitions.T
            for row_part in output_partitions:
                for part in row_part:
                    part.coord = (part.coord[1], part.coord[0])
        return EagerFrame(output_partitions)

    def map_reduce(self, map_func, reduce_func, axis=0):
        mapped_partitions = self.ops.map(self.partitions, map_func)
        reduced_partitions = self.ops.reduce(mapped_partitions, reduce_func, axis=axis)

        # if reduced_partitions only contain one scalar, return the scalar directly
        if reduced_partitions.size == 1 and np.isscalar(reduced_partitions[0][0].get()):
            return reduced_partitions[0][0].get()

        #TODO: need better way to check for series type and do transpose. Get is inefficient.
        if axis == 0 and isinstance(reduced_partitions[0,0].get(), pandas.Series):
            reduced_partitions = reduced_partitions.T
            for row_part in reduced_partitions:
                for part in row_part:
                    part.coord = (part.coord[1], part.coord[0])
        return EagerFrame(reduced_partitions)

    def repartition(self, output_shape, mblock_size=mpd.config.mblock_size):
        output_partitions = self.ops.repartition(self.partitions, output_shape, mblock_size)
        return EagerFrame(output_partitions)

    def get_axis_split_points(self, axis):
        return self.ops.get_axis_split_points(self.partitions, axis)

    def get_axis_repart_range(self, axis, by, by_data):
        return self.ops.get_axis_repart_range(self.partitions, axis=axis, by=by, by_data=by_data)

    def axis_repartition(self, axis, by, by_data):
        output_partitions = self.ops.axis_repartition(self.partitions, axis=axis, by=by, by_data=by_data)
        return EagerFrame(output_partitions)

    def to_pandas(self, force_series=False):
        self.ops.flush(self.partitions)
        return self.ops.to_pandas(self.partitions, force_series)

    def values(self):
        self.ops.flush(self.partitions)
        return self.ops.values(self.partitions)

    def flush(self):
        self.partitions = self.ops.flush(self.partitions)

    def apply_on_axis(self, func, axis):
        """Apply the given function along axis

        Args:
            func: callable, the function to apply on the dataframe
            axis: int {0, 1}, the axis to apply the func along

        Return:
            An EagerFrame or a pandas.Series, depend on whether func is a reduce dimension operation
        """

        output_partitions = self.ops.reduce(self.partitions, func, axis)
        #if isinstance(output_partitions[0][0].data, pandas.Series) and output_partitions.shape[0] == 1:
        #     output_partitions = output_partitions.transpose()
        # can't return real pandas.Series here....
        # return pandas.concat([part.data for part in output_partitions.flatten()])

        result = EagerFrame(output_partitions)
        return result

    def to_numpy(self, dtype, copy, na_value):
        '''
        print("in eager_frame, partitions is ")
        for row_part in self.partitions:
            for part in row_part:
                print("part is :", part)
                try:
                    print("part.data is :", part.data)
                except:
                    print("part has no data")
        '''
        return self.ops.to_numpy(self.partitions, dtype, copy, na_value)

    def to_csv(self, path_or_buf=None, **kwargs):
        return self.ops.to_csv(self.partitions, path_or_buf, **kwargs)

    def get_column_widths_of_partitions(self):
        self.ops.flush(self.partitions)
        col_widths = [part.num_cols for part in self.partitions[0]]
        return col_widths

    def get_row_lengths_of_partitions(self):
        self.ops.flush(self.partitions)
        row_lengths = [part.num_rows for part in self.partitions[:, 0]]
        return row_lengths

    def get_dict_of_partition_index(self, axis, indices, are_indices_sorted=False):
        ###NOTE: reference of Modin source code
        """
        Parameters:
        axis (int, {0 or 1}): get indices along the rows or columns (0 - rows, 1 - columns)
        indices (list-like): the global indices to convert
        """
        # TODO: Support handling of slices with specified 'step'. For now, converting them into a range
        if isinstance(indices, slice) and (
            indices.step is not None and indices.step != 1
        ):
            indices = range(*indices.indices(len(self.axes[axis])))
        # Fasttrack slices
        if isinstance(indices, slice) or (is_range_like(indices) and indices.step == 1):
            # Converting range-like indexer to slice
            indices = slice(indices.start, indices.stop, indices.step)
            if is_full_grab_slice(indices, sequence_len=len(self.axes[axis])):
                return OrderedDict(
                    zip(
                        range(self.partitions.shape[axis]),
                        [slice(None)] * self.partitions.shape[axis],
                    )
                )
            # Empty selection case
            if indices.start == indices.stop and indices.start is not None:
                return OrderedDict()
            if indices.start is None or indices.start == 0:
                last_part, last_idx = list(
                    self.get_dict_of_partition_index(axis, [indices.stop]).items()
                )[0]
                dict_of_slices = OrderedDict(
                    zip(range(last_part), [slice(None)] * last_part)
                )
                dict_of_slices.update({last_part: slice(last_idx[0])})
                return dict_of_slices
            elif indices.stop is None or indices.stop >= len(self.axes[axis]):
                first_part, first_idx = list(
                    self.get_dict_of_partition_index(axis, [indices.start]).items()
                )[0]
                dict_of_slices = OrderedDict({first_part: slice(first_idx[0], None)})
                num_partitions = np.size(self.partitions, axis=axis)
                part_list = range(first_part + 1, num_partitions)
                dict_of_slices.update(
                    OrderedDict(zip(part_list, [slice(None)] * len(part_list)))
                )
                return dict_of_slices
            else:
                first_part, first_idx = list(
                    self.get_dict_of_partition_index(axis, [indices.start]).items()
                )[0]
                last_part, last_idx = list(
                    self.get_dict_of_partition_index(axis, [indices.stop]).items()
                )[0]
                if first_part == last_part:
                    return OrderedDict({first_part: slice(first_idx[0], last_idx[0])})
                else:
                    if last_part - first_part == 1:
                        return OrderedDict(
                            # TODO: it might not maintain the order
                            {
                                first_part: slice(first_idx[0], None),
                                last_part: slice(None, last_idx[0]),
                            }
                        )
                    else:
                        dict_of_slices = OrderedDict(
                            {first_part: slice(first_idx[0], None)}
                        )
                        part_list = range(first_part + 1, last_part)
                        dict_of_slices.update(
                            OrderedDict(zip(part_list, [slice(None)] * len(part_list)))
                        )
                        dict_of_slices.update({last_part: slice(None, last_idx[0])})
                        return dict_of_slices
        if isinstance(indices, list):
            # Converting python list to numpy for faster processing
            indices = np.array(indices, dtype=np.int64)
        negative_mask = np.less(indices, 0)
        has_negative = np.any(negative_mask)
        if has_negative:
            # We're going to modify 'indices' inplace in a numpy way, so doing a copy/converting indices to numpy.
            indices = (
                indices.copy()
                if isinstance(indices, np.ndarray)
                else np.array(indices, dtype=np.int64)
            )
            indices[negative_mask] = indices[negative_mask] % len(self.axes[axis])
        # If the `indices` array was modified because of the negative indices conversion
        # then the original order was broken and so we have to sort anyway:
        if has_negative or not are_indices_sorted:
            indices = np.sort(indices)
        if axis == 0:
            bins = np.array(self.get_row_lengths_of_partitions())
        else:
            bins = np.array(self.get_column_widths_of_partitions())
        cumulative = np.append(bins[:-1].cumsum(), np.iinfo(bins.dtype).max)
        partition_ids = np.digitize(indices, cumulative)
        count_for_each_partition = np.array([(partition_ids == i).sum() for i in range(len(cumulative))]).cumsum()

        def internal(block_idx, global_index):
            """Transform global index to internal one for given block (identified by its index)."""
            return (
                global_index
                if not block_idx
                else np.subtract(
                    global_index, cumulative[min(block_idx, len(cumulative) - 1) - 1]
                )
            )

        if count_for_each_partition[0] > 0:
            first_partition_indices = [
                (0, internal(0, indices[slice(count_for_each_partition[0])]))
            ]
        else:
            first_partition_indices = []
        partition_ids_with_indices = first_partition_indices + [
            (
                i,
                internal(
                    i,
                    indices[
                        slice(
                            count_for_each_partition[i - 1],
                            count_for_each_partition[i],
                        )
                    ],
                ),
            )
            for i in range(1, len(count_for_each_partition))
            if count_for_each_partition[i] > count_for_each_partition[i - 1]
        ]

        return OrderedDict(partition_ids_with_indices)

    ##TODO: check the difference with func get_dict_of_partition_index
    def get_dict_of_internal_index(self, part_sizes, indices):
        """Get internal index of input indices.

        Args:
            part_sizes (np.ndarray): size of each partition on either axis 0 or 1.
            indices (np.ndarray): array of integers to be transformed to internal indices.

        Returns:
            result_dict (dict): dictionary where the key is partition id and the value is
            np.ndarray of internal indices in that partition.
        """
        result_dict = defaultdict(list)
        if not len(indices):
            result_dict[0] = []
            return result_dict
        part_num = len(part_sizes)
        part_sizes = np.append(0, part_sizes)
        part_sizes_cumsum = part_sizes.cumsum()
        part_sizes_cumsum = np.append(part_sizes_cumsum[:-1], np.iinfo(part_sizes_cumsum.dtype).max)
        part_global_start = part_sizes_cumsum[:-1]
        part_global_end = part_sizes_cumsum[1:]
        partition_ids = np.digitize(indices, part_global_end)
        count_arr = np.bincount(partition_ids, minlength=part_num)
        part_counts = np.repeat(np.arange(part_num), count_arr)
        part_bounds = np.repeat(part_global_start, count_arr)
        internal_ids = np.subtract(indices, part_bounds)
        partition_ids_with_indices = list(zip(part_counts, internal_ids))
        for k, v in partition_ids_with_indices:
            result_dict[k].append(v)
        return result_dict

    def mask(self, rows_index, columns_index, is_series=False):
        if np.array_equal(rows_index, []) or np.array_equal(columns_index, []):
            # edge case: if we are removing all partitions, we need to create a new empty partition
            part = Partition.put(pandas.DataFrame())
            arr = np.array([[part]])
            return EagerFrame(arr)

        num_rows, num_cols = self.partitions.shape
        if rows_index is not None:
            rows_partition_index_dict = self.get_dict_of_partition_index(0, rows_index)
        else:
            rows_partition_index_dict = {i: slice(None) for i in range(num_rows)}

        if columns_index is not None:
            columns_partition_index_dict = self.get_dict_of_partition_index(1, columns_index)
        else:
            columns_partition_index_dict = {i: slice(None) for i in range(num_cols)}

        output_partitions = self.ops.mask(self.partitions, rows_index, columns_index, rows_partition_index_dict, columns_partition_index_dict, is_series)
        return EagerFrame(output_partitions)
    
    def rolling_map(self, map_func, **kwargs):
        axis = kwargs.get('axis')
        output_partitions = self.axis_partition(axis)
        mapped_partitions = self.ops.map(output_partitions, map_func, **kwargs)
        return EagerFrame(mapped_partitions)

    def axis_partition(self, axis):
        output_partitions = self.ops.axis_partition(self.partitions, axis=axis)
        return output_partitions

    def groupby_reduce(self, axis, keys, as_index, map_func, reduce_func, reset_index_func, **kwargs):
        mapped_partitions = self.ops.groupby_map(self.partitions, axis, keys.partitions, map_func)
        reduced_partitions = self.ops.reduce(mapped_partitions, reduce_func, axis)
        if as_index:
            return EagerFrame(reduced_partitions)
        else:
            rows, cols = reduced_partitions.shape
            output_partitions = np.ndarray(reduced_partitions.shape, dtype=object)
            l_kwargs = {'drop': True}
            for i in range(rows):
                output_partitions[i, 0] = reduced_partitions[i, 0].apply(reset_index_func)
                for j in range(1, cols):
                    output_partitions[i, j] = reduced_partitions[i, j].apply(reset_index_func, **l_kwargs)
            return EagerFrame(output_partitions)

    def combine_fold(self, other_dataframe, orig_df_cols, orig_other_cols, fold_func, df_shapes):
        '''
        Repartitions one of the dfs if they do not have the same number of columns

        Then call reduce function on both dataframes
        '''
        if df_shapes[0][1] > df_shapes[1][1]:
            other_part_col_size = other_dataframe.partitions[0][0].get().shape[1]
            output_cols = math.ceil(df_shapes[0][1] / other_part_col_size)

            output_shape = (self.partitions.shape[0], output_cols)
            self.partitions = self.ops.repartition(self.partitions, output_shape, mpd.config.mblock_size)
        elif df_shapes[0][1] < df_shapes[1][1]:
            this_part_col_size = self.partitions[0][0].get().shape[1]
            output_cols = math.ceil(df_shapes[1][1] / this_part_col_size)

            output_shape = (other_dataframe.partitions.shape[0], output_cols)
            other_dataframe.partitions = self.ops.repartition(other_dataframe.partitions, output_shape, mpd.config.mblock_size)

        output_partitions = self.ops.combine_reduce(self.partitions, other_dataframe.partitions, orig_df_cols, orig_other_cols, fold_func)
        return EagerFrame(output_partitions)

    def fold(self, fold_func, axis=0):
        output_partitions = self.ops.reduce(self.partitions, fold_func, axis)
        #if output_partitions only contain one scalar, return the scalar directly
        if output_partitions.size==1 and np.isscalar(output_partitions[0][0].get()):
            return output_partitions[0][0].get()
        else:
            return EagerFrame(output_partitions)   

    def get_internal_loc(self, loc, axis, allow_append=False):
        """Get the partition location and location inside the partition given a global location.

        Args:
            loc (int): The location in the frame on axis.
            axis (int {0, 1}): The axis to calculate internal location on.
            allow_append (bool, default False): Determines if loc can be the length of index/columns.

        Returns:
            part_loc (int): the indice of row/column partition that loc falls into.
            internal_loc (int): the indice of item inside the partition.

        Raises:
            ValueError: When loc is out of range.
        """
        if loc < 0:
            raise ValueError(f"loc should be 0 or a positive integer, got {loc}")

        part_loc = -1
        part_start = -1
        part_end = 0
        if axis == 0:
            for part in self.partitions[:, 0]:
                part_loc += 1
                part_start = part_end
                part_end += len(part.index)
                if part_start <= loc < part_end:
                    return part_loc, loc - part_start
            if allow_append and loc == part_end:
                return part_loc, loc - part_start
            else:
                raise ValueError(f"loc {loc} out of range")
        else:
            for part in self.partitions[0]:
                part_loc += 1
                part_start = part_end
                part_end += len(part.columns)
                if part_start <= loc < part_end:
                    return part_loc, loc - part_start
            if allow_append and loc == part_end:
                return part_loc, loc - part_start
            else:
                raise ValueError(f"loc {loc} out of range")

    def apply_select_indice_axis(self, func, func_concat, indice, axis):
        """Apply func to the row or column partition specified by the indice.

        Args:
            func (callable): The function to apply.
            indice (int): The indice of the partition on this given axis.
            axis (int, {0, 1}): 0 for column partition, 1 for row partition.

        Returns:
            EagerFrame.

        Raises:
            ValueError: If the output has a different number of rows/columns with the input.
        """
        partition_shape = self.partitions.shape
        if axis == 0:
            column_df_parts = [part.get() for part in self.partitions[:, indice]]
            column_df_lens = [len(df.index) for df in column_df_parts]
            column_df = func_concat(column_df_parts, axis=axis)
            len_rows = len(column_df.index)
            output_df = func(column_df)
            # If func is an inplace operation
            if output_df is None:
                output_df = column_df
            if len(output_df.index) != len_rows:
                raise ValueError(f"Index length mismatch, should be {len_rows}, got {len(output_df.index)}")
            pos = 0
            for i in range(partition_shape[0]):
                data = output_df.iloc[pos:pos+column_df_lens[i], :]
                data_r, data_c = data.shape
                self.partitions[i, indice] = Partition.put(data, coord=(i, indice), num_rows=data_r, num_cols=data_c)
                pos += column_df_lens[i]
        else:
            row_df_parts = [part.get() for part in self.partitions[indice, :]]
            row_df_lens = [len(df.columns) for df in row_df_parts]
            row_df = func_concat(row_df_parts, axis=axis)
            len_cols = len(row_df.columns)
            output_df = func(row_df)
            # If func is an inplace operation
            if output_df is None:
                output_df = row_df
            if len(output_df.index) != len_cols:
                raise ValueError(f"Column length mismatch, should be {len_cols}, got {len(output_df.columns)}")
            pos = 0
            for i in range(partition_shape[1]):
                data = output_df.iloc[:, pos:pos + row_df_lens[i]]
                data_r, data_c = data.shape
                self.partitions[indice, i] = Partition.put(data, coord=(indice, i), num_rows=data_r, num_cols=data_c)
                pos += row_df_lens[i]
        return self

    def apply_select_indice(self, axis, func, labels, indices, new_index, new_columns, keep_reminding=False):
        """
        Apply a function across an entire axis for a subset of the data

        Parameters:
        axis (int, {0,1}): 0 for column partition, 1 for row partition
        func (callable): The function to apply
        labels (list-like): the index/columns keys to apply over, default: None
        indices (list-like): the numeric indices to apply over, default: None
        new_index (list-like): the new index of the result
        new_columns (list-like): the new columns of the result
        keep_reminding (boolean): whetheror not to drop the data that is not applied over, default: False

        Returns:
            EagerFrame: a new EagerFrame

        """
        assert labels is not None or indices is not None
        old_index = self.index if axis else self.columns
        if labels is not None:
            indices = old_index.get_indexer_for(labels)
        dict_indices = self.get_dict_of_partition_index(axis^1, indices)
        output_partitions = self.ops.axis_partition_to_selected_indices(self.partitions, axis, func, dict_indices, keep_reminding=keep_reminding)
        #overwrite self.partitions
        self.partitions = output_partitions
        ## need to be added when we can initialize eager_frame with index and column
        # if new_index is None:
        #     new_index = self.index if axis == 1 else None
        # if new_columns is None:
        #     new_columns = self.columns if axis == 0 else None
        return EagerFrame(self.partitions)

    def to_labels(self, column_list: list):
        extracted_columns = self.get_columns(column_list).to_pandas()

        if extracted_columns.columns.to_list() != column_list:
            extracted_columns = extracted_columns.reindex(columns=column_list)

        if len(column_list) == 1:
            new_labels = pandas.Index(extracted_columns.squeeze(axis=1))
        else:
            new_labels = pandas.MultiIndex.from_frame(extracted_columns)

        return new_labels

    def squeeze(self, axis=None):
        output_partitions = self.ops.squeeze(self.partitions, axis=axis)
        return EagerFrame(output_partitions)

    def view(self, rows_index, columns_index):
        row_ascending = True
        col_ascending = True
        if len(rows_index) >= 1 and not np.all(rows_index[1:] > rows_index[:-1]):
            rows_index_argsort = rows_index.argsort()
            rows_index_sorted = rows_index[rows_index_argsort]
            rows_index_argsort_argsort = rows_index_argsort.argsort()
            row_ascending = False
        else:
            rows_index_sorted = rows_index
        if len(columns_index) >= 1 and not np.all(columns_index[1:] > columns_index[:-1]):
            columns_index_argsort = columns_index.argsort()
            columns_index_sorted = columns_index[columns_index_argsort]
            columns_index_argsort_argsort = columns_index_argsort.argsort()
            col_ascending = False
        else:
            columns_index_sorted = columns_index

        num_rows, num_cols = self.partitions.shape
        partition_row_lengths = self.get_row_lengths_of_partitions()
        partition_column_lengths = self.get_column_widths_of_partitions()
        if rows_index_sorted is not None:
            rows_partition_index_dict = self.get_dict_of_internal_index(partition_row_lengths, rows_index_sorted)
        else:
            rows_partition_index_dict = {i: slice(None) for i in range(num_rows)}
        if columns_index_sorted is not None:
            columns_partition_index_dict = self.get_dict_of_internal_index(partition_column_lengths, columns_index_sorted)
        else:
            columns_partition_index_dict = {i: slice(None) for i in range(num_cols)}
        view_parts = self.ops.mask(self.partitions, rows_index_sorted, columns_index_sorted, rows_partition_index_dict, columns_partition_index_dict)

        if not row_ascending:
            view_parts = self.ops.reduce(view_parts,
                                         reduce_func=lambda df: df.iloc[rows_index_argsort_argsort],
                                         axis=0)
        if not col_ascending:
            view_parts = self.ops.reduce(view_parts,
                                         reduce_func=lambda df: df.iloc[:, columns_index_argsort_argsort],
                                         axis=1)

        return EagerFrame(view_parts)

    def transpose(self):
        self.partitions = self.partitions.T
        for row_part in self.partitions:
            for part in row_part:
                part.coord = (part.coord[1], part.coord[0])

    def update(self, new_dataframe):
        partition = Partition.put(new_dataframe, (0, 0), container_type=type(new_dataframe))
        partition_array = np.array([[partition]])  # single partition
        new_partitions = self.ops.repartition(partition_array, self.partitions.shape, mpd.config.mblock_size)
        try:
            assert self.partitions.shape == new_partitions.shape
        except:
            raise ValueError("Cannot update backend partitons with different shape")
        self.ops.update(self.partitions, new_partitions)

    def copy(self, deep=True):
        if not deep:
            output_partitions = copy.copy(self.partitions)
        else:
            # temporary fix, will remove when yr fixs the error
            if mpd.config.concurrency == "yr":
                self.ops.flush(self.partitions)
            output_partitions = copy.deepcopy(self.partitions)
        return EagerFrame(output_partitions)

    @property
    def series_like(self):
        if len(self.shape) > 1 and self.shape[1] <= 1:
            return True
        if self.partition_shape[1] != 1:
            return False
        rows_one = True
        for i in range(self.partition_shape[0]):
            p = self.partitions[i,0]
            # in future more the container_type check to the pandas factory to suppport different types in future
            if p.num_rows >= 1:
                rows_one = False
        if rows_one:
            return True
        else:
            return False

    def axis_frame(self, axis):
        output_partitions = self.ops.axis_partition(self.partitions, axis)
        return EagerFrame(output_partitions)

    def reduceByKey(self, keyby_fn, reduce_fn):
        output_partitions= self.ops.reduceByKey(self.partitions, keyby_fn, reduce_fn)
        return EagerFrame(output_partitions)

    def remove_empty_rows(self):
        output_partitions = self.ops.remove_empty_rows(self.partitions)
        return EagerFrame(output_partitions)

    def append_column(self, appending_frame):
        df_row_split_points = self.get_axis_split_points(axis=0)
        append_row_split_points = appending_frame.get_axis_split_points(axis=0)
        if not np.array_equal(df_row_split_points, append_row_split_points):
            appending_frame = appending_frame.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
        self.partitions = np.concatenate([self.partitions, appending_frame.partitions], axis=1)
        # update the coord of the appended new partitions
        self.ops.reset_coord(self.partitions)

class PredEval:
    def __init__(self, lhs, op, rhs):
        self.op = op
        self.lhs = lhs
        self.rhs = str(rhs)

    def __call__(self, df):
        if self.lhs not in df.columns:
            return pandas.DataFrame({'rowid': []})
        np_array = eval('df.' + self.lhs + '.values.__' + self.op + '__(' + self.rhs + ')')
        row_ids = df.index[np_array]
        result = pandas.DataFrame({'rowid': row_ids})
        return result
