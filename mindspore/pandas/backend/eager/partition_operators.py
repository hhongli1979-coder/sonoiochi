import numpy as np
import pandas

from .partition import Partition


class SinglethreadOperator:
    @classmethod
    def map(cls, partitions, map_func):
        output_partitions = np.array(
            [
                [part.apply(map_func) for part in row_parts]
                for row_parts in partitions
            ]
        )
        return output_partitions

    @classmethod
    def injective_map(cls, partitions, cond_partitions, other, func, is_scalar):
        lrows, lcols = partitions.shape
        if lcols > 1 and cond_partitions.shape[1] == 1:
            is_broadcast = True
        else:
            is_broadcast = False
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        for i in range(lrows):
            for j in range(lcols):
                if is_scalar:
                    if is_broadcast:
                        output_partitions[i, j] = partitions[i, j].apply(func, cond_partitions[i, 0].get(), other)
                    else:
                        output_partitions[i, j] = partitions[i, j].apply(func, cond_partitions[i, j].get(), other)
                else:
                    output_partitions[i, j] = partitions[i, j].apply(func, cond_partitions[i, j].get(),
                                                                     other[i, j].get())
        return output_partitions

    @classmethod
    def reduce(cls, partitions, reduce_func, axis=0, concat_axis=None):
        num_rows, num_cols = partitions.shape
        if axis == 0:
            output_parts = np.ndarray((1, num_cols), dtype=object)
            for j in range(num_cols):
                data = pandas.concat([part.get() for part in partitions[:, j]], axis=axis)
                coord = (0, j)
                if isinstance(data, pandas.Series):
                    data = data.to_frame()
                data_r, data_c = data.shape
                data = reduce_func(data)
                output_parts[0][j] = Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)
        else:
            output_parts = np.ndarray((num_rows, 1), dtype=object)
            for i in range(num_rows):
                data = pandas.concat([part.get() for part in partitions[i, :]], axis=axis)
                coord = (i, 0)
                if isinstance(data, pandas.Series):
                    data = data.to_frame()
                data_r, data_c = data.shape
                data = reduce_func(data)
                output_parts[i][0] = Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)

        return output_parts

    @classmethod
    def to_pandas(cls, partitions, expect_series):
        if expect_series:
            # just 'stacking' each data part to be squeezed later (if we squeeze immediately, scalar may be squeezed)
            if partitions.shape[0] == 1:
                pandas_ser = pandas.concat([part.get() for part in partitions.flatten()], axis=1)
            else:
                pandas_ser = pandas.concat([part.get() for part in partitions.flatten()], axis=0)
            # squeeze pandas_ser according to the shape (so it becomes Series)
            if pandas_ser.shape[0] == 1 and pandas_ser.shape[1] != 1:
                # to handle where NaN exists, which may cause upcasting for other data (i.e. to float64)
                pd_ser_no_nan = pandas_ser.dropna(axis=0)
                dtype_no_nan = set(pd_ser_no_nan.dtypes.to_list())
                if len(dtype_no_nan) != 0:
                    get_type = dtype_no_nan.pop()
                    if len(dtype_no_nan) == 0 and 'int' in str(get_type):
                        pandas_ser = pandas_ser.squeeze(0).astype(get_type)
                    else:
                        pandas_ser = pandas_ser.squeeze(0)
                else:
                    pandas_ser = pandas_ser.squeeze(0)
            elif pandas_ser.shape[0] != 1 and pandas_ser.shape[1] == 1:
                # to handle where NaN exists, which may cause upcasting for other data (i.e. to float64)
                pd_ser_no_nan = pandas_ser.dropna(axis=1)
                dtype_no_nan = set(pd_ser_no_nan.dtypes.to_list())
                if len(dtype_no_nan) != 0:
                    get_type = dtype_no_nan.pop()
                    if len(dtype_no_nan) == 0 and 'int' in str(get_type):
                        pandas_ser = pandas_ser.squeeze(1).astype(get_type)
                    else:
                        pandas_ser = pandas_ser.squeeze(1)
                else:
                    pandas_ser = pandas_ser.squeeze(1)
            # squeezing singular data will make it a scalar (convert it back to Series)
            # note this is a temporary solution, currently we know that '__unsqueeze_series__' indicates
            # the axis that the op has been applied to, hence the index should be other than '__unsqueeze_series__'
            else:
                if pandas_ser.columns != None and '__unsqueeze_series__' not in pandas_ser.columns:
                    pandas_ser = pandas.Series(pandas_ser.squeeze(), index=pandas_ser.columns)
                else:
                    pandas_ser = pandas.Series(pandas_ser.squeeze(), index=pandas_ser.index)
            if not isinstance(pandas_ser, pandas.DataFrame) and pandas_ser.name == '__unsqueeze_series__':
                pandas_ser.name = None
            return pandas_ser

        row_dfs = []
        for row_parts in partitions:
            row_df = []
            for part in row_parts:
                # if the partition is a series, then the column doesn't really exist, we should transpose it back
                if part.container_type is pandas.Series:
                    data = part.get().T
                else:
                    data = part.get()
                row_df.append(data)
            row_dfs.append(pandas.concat(row_df, axis=1))
        pandas_df = pandas.concat(row_dfs)
        return pandas_df

    @classmethod
    def values(cls, partitions):
        container_type = partitions[0, 0].container_type
        if container_type is pandas.DataFrame:
            row_dfs = [pandas.concat([part.get() for part in row_parts], axis=1) for row_parts in partitions]
            output_df = pandas.concat(row_dfs)
            return output_df
        elif container_type is pandas.Series:
            output_ser = pandas.concat([part.get() for part in partitions[:, 0]])
            if output_ser.name == '__unsqueeze_series__':
                output_ser.name = None
            return output_ser
        # if isinstance(partitions[0, 0].get(), pandas.Series) and partitions.shape[1] == 1:
        #     output_df = pandas.concat([row_part[0].get() for row_part in partitions])
        # elif isinstance(partitions[0, 0].get(), pandas.Series) and partitions.shape[0] == 1:
        #     output_df = pandas.concat([col_part.get() for col_part in partitions[0]])
        # elif isinstance(partitions[0, 0].get(), pandas.DataFrame):
        #     row_dfs = [pandas.concat([part.get() for part in row_parts], axis=1) for row_parts in partitions]
        #     output_df = pandas.concat(row_dfs)
        else:
            output_df = [part for row_parts in partitions for part in row_parts[0].get()]
            return output_df
        #return output_df

    @classmethod
    def axis_partition(cls, partitions, axis):
        """Perform repartitioning along given axis.

        Args:
            partitions: the input partitions.
            axis: {0, 1}
                0 for column partitions, 1 for row partitions.

        Return:
            output_partitions: a numpy array of partitions.
        """
        num_rows, num_cols = partitions.shape
        if axis == 0:
            output_parts = np.ndarray((1, num_cols), dtype=object)
            for j in range(num_cols):
                data = pandas.concat([part.get() for part in partitions[:, j]], axis=axis)
                coord = (0, j)
                data_r, data_c = data.shape
                output_parts[0][j] = Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)
        else:
            output_parts = np.ndarray((num_rows, 1), dtype=object)
            for i in range(num_rows):
                data = pandas.concat([part.get() for part in partitions[i, :]], axis=axis)
                coord = (i, 0)
                data_r, data_c = data.shape
                output_parts[i][0] = Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)

        return output_parts

    @classmethod
    def to_numpy(cls, partitions, dtype, copy, na_value):
        if isinstance(partitions[0, 0].get(), pandas.Series):
            return np.block([part.get().to_numpy(dtype, copy, na_value) for part in partitions[:, 0]])
        else:
            return np.block(
                [[part.get().to_numpy(dtype, copy, na_value) for part in row_parts] for row_parts in partitions])

    @classmethod
    def get_column_widths(cls, partitions):
        col_widths = [part.num_cols for part in partitions[0]]
        return col_widths

    @classmethod
    def get_row_lengths(cls, partitions):
        row_lengths = [part.num_rows for part in partitions[:, 0]]
        return row_lengths

    @classmethod
    def mask(cls, partitions, rows_index, columns_index, rows_partition_index_dict, columns_partition_index_dict,
             is_series=False):
        ##optimize the case where we select all rows
        ##when we select all rows or columns the partition_index_dict is {i: slice(None) for i in range(num_rows or num_columns)}
        output_partitions = np.array(
            [
                [
                    partitions[row_idx][col_idx].mask(row_internal_indices, col_internal_indices, is_series)
                    for col_idx, col_internal_indices in columns_partition_index_dict.items()
                ]
                for row_idx, row_internal_indices in rows_partition_index_dict.items()
            ]
        )
        ## Since whole partitions could be dropped above, need to make sure coord index is correct now
        cls.reset_coord(output_partitions)

        return output_partitions

    @classmethod
    def groupby_map(cls, partitions, axis, keys_partitions, map_func):
        """Perform repartitioning along given axis

        Args:
            partitions: the masked partitions
            axis: {0 for ‘index’, 1 for ‘columns’}, @classmethod
    default 0
                Split along rows (0) or columns (1).
            keys_partitions: the keys partitions
            map_func:

        Return:
            output_partitions: a numpy array of partitions
        """

        keys_partitions = cls.axis_partition(keys_partitions, axis ^ 1)

        if axis == 0:
            output_partitions = np.array(
                [
                    [part.group_apply(map_func, key_parts[0]) for part in row_parts]
                    for row_parts, key_parts in zip(partitions, keys_partitions)
                ]
            )
        else:
            output_partitions = np.array(
                [
                    [part.group_apply(map_func, key_parts[0]) for part, key_parts in zip(row_parts, keys_partitions)]
                    for row_parts in partitions
                ]
            )
        return output_partitions

    @classmethod
    def reset_coord(cls, partitions):
        num_rows, num_cols = partitions.shape
        for r in range(num_rows):
            for c in range(num_cols):
                partitions[r][c].coord = (r, c)

    @classmethod
    def squeeze(cls, partitions, axis=None):
        output_partitions = np.array([
            [part.squeeze(axis) for part in row_partitions]
            for row_partitions in partitions
        ])
        return output_partitions

    @classmethod
    def repartition(cls, parts, output_shape, mblock_size):
        """Perform repartition on partitions, experimental.

        Args:
            parts (np.ndarray): numpy array of Partition objects.
            output_shape (tuple(int, int)): the expected output partition shape.
            mblock_size (int): the minimum block size.

        Returns:
            result (np.ndarray): numpy array of Partition objects.
        """
        row_size, col_size = output_shape
        if parts.shape == (1, 1):
            df = parts[0, 0].get()
            is_series = type(df) is pandas.Series
            if is_series:
                row_len = df.shape[0]
                col_len = None
            else:
                row_len, col_len = df.shape
            if row_len == 0:
                # Don't repartition an empty dataframe
                return parts

            row_quot = row_len // row_size
            col_quot = col_len // col_size if not is_series else None
            if row_quot == 0 and col_quot == 0:
                # small dataframe, there is no need to repartition it
                return parts

            if row_quot != 0:
                row_remain = row_len % row_size
                row_block_size = row_quot
                last_row_block_size = row_quot if row_remain == 0 else row_quot + row_remain
                part_row_size = max(row_block_size, mblock_size)
                last_part_row_size = max(last_row_block_size, mblock_size)
                if part_row_size < mblock_size:
                    row_size = row_len // part_row_size if row_len % part_row_size == 0 else row_len // part_row_size + 1
                    row_slices = [slice(start, start + part_row_size) for start in
                                  [i * part_row_size for i in range(row_size)]]
                else:
                    row_slices = [slice(start, start + part_row_size) for start in
                                  [i * part_row_size for i in range(row_size - 1)]]
                    row_slices.append(
                        slice(part_row_size * (row_size - 1), part_row_size * (row_size - 1) + last_part_row_size))
            else:
                row_size = mblock_size
                row_slices = [slice(0, row_len)]

            if col_quot is not None and col_quot != 0:
                col_remain = col_len % col_size
                col_block_size = col_quot
                last_col_block_size = col_quot if col_remain == 0 else col_quot + col_remain
                part_col_size = max(col_block_size, mblock_size)
                last_part_col_size = max(last_col_block_size, mblock_size)
                if part_col_size < mblock_size:
                    col_size = col_len // part_col_size if col_len % part_col_size == 0 else col_len // part_col_size + 1
                    col_slices = [slice(start, start + part_col_size) for start in
                                  [j * part_col_size for j in range(col_size)]]
                else:
                    col_slices = [slice(start, start + part_col_size) for start in
                                  [j * part_col_size for j in range(col_size - 1)]]
                    col_slices.append(
                        slice(part_col_size * (col_size - 1), part_col_size * (col_size - 1) + last_part_col_size))
            else:
                col_size = mblock_size
                col_slices = [slice(0, col_len)]

            if is_series or col_quot == 0:
                output_parts = np.array(
                    [[Partition.put(df.iloc[rs].copy(), (i, 0), container_type=pandas.Series)]
                     if is_series else [Partition.put(df.iloc[rs].copy(), (i, 0))]
                     for i, rs in zip(range(row_size), row_slices)]
                )
            elif row_quot == 0:
                output_parts = np.array(
                    [[Partition.put(df.iloc[:, cs].copy(), (0, j)) for j, cs in zip(range(col_size), col_slices)]]
                )
            else:
                output_parts = np.array(
                    [[Partition.put(df.iloc[rs, cs].copy(), (i, j)) for j, cs in zip(range(col_size), col_slices)]
                     for i, rs in zip(range(row_size), row_slices)]
                )
            return output_parts
        else:
            cur_rp, cur_cp = parts.shape
            if cur_rp != row_size:
                parts = cls.axis_repartition(parts, axis=0, mblock_size=mblock_size, by_data=output_shape[0])
            if cur_cp != col_size:
                parts = cls.axis_repartition(parts, axis=1, mblock_size=mblock_size, by_data=output_shape[1])
            return parts

    @classmethod
    def get_axis_split_points(cls, parts, axis):
        """Get partition slicing positions along the axis.

        Args:
            parts (np.ndarray): numpy array of Partition objects.
            axis {0, 1}: the axis to calculate on, 0 for row, 1 for column.

        Returns:
            split_points (np.ndarray): array of slicing positions.
        """
        axis_lens = cls.get_row_lengths(parts) if axis == 0 else cls.get_column_widths(parts)
        axis_lens.insert(0, 0)
        axis_lens = np.array(axis_lens)
        split_points = axis_lens.cumsum()
        return split_points

    @classmethod
    def get_axis_repart_range(cls, parts, axis, mblock_size=32, by='size', by_data=None):
        """Calculate the repartition range.

        Args:
            parts (np.ndarray): numpy array of Partition objects.
            axis {0, 1}: axis to repartition on, 0 for row, 1 for column.
            mblock_size (int): minimum block size.
            by {'size', 'split_pos'}: specify whether to compute the split points or directly use given data.
            by_data Union(int, np.ndarray): an integer value that represents repartition size, or a numpy array represents
            split points.

        Returns:
            repart_range_dict (dict{int: dict{int: slice}): A dictionary of dictionary, where key is new partition.
            indice, value is a dictionary of old partition indices and corresponding slice objects.
            axis_size (int): size of the axis after repartition.

        Raises:
            AttributeError: when neither size or new_split_points is provided.
        """
        old_split_points = cls.get_axis_split_points(parts, axis)
        axis_len = old_split_points[-1]
        if by_data is None:
            raise AttributeError("Must provide new_split_points or size")
        if by == 'size':
            size = by_data
            quotient = axis_len // size
            remainder = axis_len % size
            block_size = max(quotient, mblock_size)
            new_split_points = np.append(np.arange(start=0, stop=block_size*size, step=block_size), axis_len)
        else:
            new_split_points = by_data
        repart_range_dict = {}
        p_old = 0
        for p_new in range(len(new_split_points) - 1):
            slices = {}
            new_start = new_split_points[p_new]
            new_stop = new_split_points[p_new + 1]
            while p_old < len(old_split_points) - 1:
                old_start = old_split_points[p_old]
                old_stop = old_split_points[p_old + 1]
                if old_stop <= new_start:
                    p_old += 1
                    continue
                elif old_start >= new_stop:
                    break

                if old_start < new_start:
                    if old_stop <= new_stop:
                        slices[p_old] = slice(new_start - old_start, None, None)
                        p_old += 1
                    else:
                        slices[p_old] = slice(new_start - old_start, new_stop - old_start, None)
                        break
                else:
                    if old_stop <= new_stop:
                        slices[p_old] = slice(None)
                        p_old += 1
                    else:
                        slices[p_old] = slice(0, new_stop - old_start, None)
                        break
            repart_range_dict[p_new] = slices

        axis_size = len(new_split_points) - 1
        return repart_range_dict, axis_size

    @classmethod
    def axis_repartition(cls, parts, axis=0, mblock_size=32, by='size', by_data=None):
        repart_range_dict, axis_size = cls.get_axis_repart_range(parts,
                                                             axis=axis,
                                                             mblock_size=mblock_size,
                                                             by=by,
                                                             by_data=by_data)
        if axis == 0:
            new_shape_row = axis_size
            new_shape_col = len(parts[0])
        else:
            new_shape_row = len(parts)
            new_shape_col = axis_size
        result = np.ndarray((new_shape_row, new_shape_col), dtype=object)
        if axis == 0:
            for j in range(len(result[0])):
                for i, d in repart_range_dict.items():
                    segments = []
                    for m, s in d.items():
                        segments.append(parts[m, j].data.iloc[s])
                    data = pandas.concat(segments, axis=0)
                    result[i, j] = Partition.put(data, (i, j), *data.shape)
        else:
            for i in range(len(result)):
                for j, d in repart_range_dict.items():
                    segments = []
                    for n, s in d.items():
                        segments.append(parts[i, n].data.iloc[:, s])
                    data = pandas.concat(segments, axis=1)
                    result[i, j] = Partition.put(data, (i, j), *data.shape)

        return result

    @classmethod
    def set_index(cls, partitions, labels):
        start = 0
        for row_parts in partitions:
            end = start + row_parts[0].num_rows
            if labels is None:
                sub_new_labels = pandas.RangeIndex(start, end)
            else:
                sub_new_labels = labels[start:end]
            for part in row_parts:
                part.set_index(sub_new_labels)
            start = end

    @classmethod
    def axis_partition_to_selected_indices(cls, partitions, axis, func, indices, keep_reminding=False):
        if partitions.size == 0:
            return np.array([[]])
        if keep_reminding:
            selected_partitions = partitions
        else:
            selected_partitions = partitions if axis else partitions.T
            selected_partitions = np.array([selected_partitions[i] for i in indices])
            selected_partitions = selected_partitions if axis else selected_partitions.T
        if axis == 0:
            reminded_partitions = cls.axis_partition(partitions, axis)[0]
            applied_partitions = cls.axis_partition(selected_partitions, axis)[0]
        else:
            reminded_partitions = cls.axis_partition(partitions, axis)[:, 0]
            applied_partitions = cls.axis_partition(selected_partitions, axis)[:, 0]
        if not keep_reminding:
            result = np.array(
                [
                    [part.apply(func, internal_indices=indices[i])]
                    for i, part in zip(indices, applied_partitions)
                ]
            )
        else:
            result = np.array(
                [
                    [reminded_partitions[i]
                     if i not in indices
                     else applied_partitions[i].apply(func, internal_indices=indices[i])]
                    for i in range(len(reminded_partitions))
                ]
            )
        return result if axis else result.T

    @classmethod
    def update(cls, partitions, new_partitions):
        output_partitions = np.array(
            [
                [part.update(new_part) for part, new_part in zip(row_parts, new_row_parts)]
                for row_parts, new_row_parts in zip(partitions, new_partitions)
            ]
        )
        return output_partitions

    @classmethod
    def flush(cls, partitions):
        return partitions

    @classmethod
    def remove_empty_rows(cls, partitions):
        del_list = []
        for i, row_part in enumerate(partitions):
            if len(row_part[0].get().index) == 0:
                del_list.append(i)
        output_partitions = np.delete(partitions, del_list, axis=0)
        cls.reset_coord(output_partitions)
        return output_partitions
