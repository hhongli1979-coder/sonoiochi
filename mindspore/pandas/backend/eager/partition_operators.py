from collections import defaultdict, OrderedDict
import numpy as np
import pandas
import math

from .partition import Partition


def map(partitions, map_func):
    output_partitions = np.array(
        [
            [part.apply(map_func) for part in row_parts]
            for row_parts in partitions
        ]
    )
    return output_partitions

def reduce(partitions, reduce_func, axis=0):
    num_rows, num_cols = partitions.shape
    if axis == 0:
        output_parts = np.ndarray((1, num_cols), dtype=object)
        for j in range(num_cols):
            data = pandas.concat([part.get() for part in partitions[:, j]], axis=axis)
            coord = (0, j)
            data_r, data_c = data.shape
            data = reduce_func(data)
            output_parts[0][j] = Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)
    else:
        output_parts = np.ndarray((num_rows, 1), dtype=object)
        for i in range(num_rows):
            data = pandas.concat([part.get() for part in partitions[i, :]], axis=axis)
            coord = (i, 0)
            data_r, data_c = data.shape
            data = reduce_func(data)
            output_parts[i][0] = Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)

    return output_parts

def repartition(partitions, output_shape):
    input_shape = partitions.shape

    def slice_task(df, i, j, part_row_size, part_col_size, p, q):
        df_data = df.iloc[i : i + part_row_size, j : j + part_col_size].copy()
        return Partition.put(df_data, (p, q), len(df_data), len(df_data.columns))

    if input_shape == (1,1):
        df = partitions[0,0].get()
        if len(df) == 0:
            return partitions
        part_row_size = max(1, math.ceil(len(df) / output_shape[0]))
        part_col_size = max(1, math.ceil(len(df.columns) / output_shape[1]))
        output_partitions = np.array(
            [
                [slice_task(df, i, j, part_row_size, part_col_size, p, q)
                    for j, q in zip(range(0, len(df.columns), part_col_size), range(output_shape[1]))
                ]
                for i, p in zip(range(0, len(df), part_row_size), range(output_shape[0]))
            ]
        )
        return output_partitions
    else:
        print('Repartition not supported')
        return None


def to_pandas(partitions):
    if isinstance(partitions[0,0].get(), pandas.Series) and partitions.shape[1] == 1:
        output_df = pandas.concat([row_part[0].get() for row_part in partitions])
    elif isinstance(partitions[0,0].get(), pandas.Series) and partitions.shape[0] == 1:
        output_df = pandas.concat([col_part.get() for col_part in partitions[0]])
    else:
        row_dfs = [pandas.concat([part.get() for part in row_parts], axis=1) for row_parts in partitions]
        output_df = pandas.concat(row_dfs)
    return output_df

def axis_partition(partitions, axis):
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

def to_numpy(partitions):
    return np.block([[part.get().to_numpy() for part in row_parts] for row_parts in partitions])

def get_column_widths(partitions):
    col_widths = [part.num_cols for part in partitions[0]]
    return col_widths

def get_row_lengths(partitions):
    row_lengths = [part.num_rows for part in partitions[:, 0]]
    return row_lengths

def get_dict_of_partition_index(partitions, partition_sizes, indices):
    ###NOTE: reference of Modin source code
    """
    partition_sizes: a list
    when axis==0, it needs partition_row_lengths
    when axis==0, it needs partition_column_widths
    """
    bins = np.array(partition_sizes)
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

def mask(partitions, rows_index, columns_index):
    partition_column_widths = get_column_widths(partitions)
    partition_row_lengths = get_row_lengths(partitions)

    if rows_index is not None:
        rows_partition_index_dict = get_dict_of_partition_index(partitions, partition_row_lengths, rows_index)
    if columns_index is not None:
        columns_partition_index_dict = get_dict_of_partition_index(partitions, partition_column_widths, columns_index)

    ##optimize the case where we select all rows
    if rows_index is None and columns_index is not None:
        output_partitions = np.array(
            [
                [
                    partitions[row_idx][col_idx].mask(None, col_internal_indices)
                    for col_idx, col_internal_indices in columns_partition_index_dict.items()
                ]
                for row_idx in range(partitions.shape[0])
            ]
        )
    elif columns_index is None and rows_index is not None:
        output_partitions = np.array(
            [
                [
                    partitions[row_idx][col_idx].mask(row_internal_indices, None)
                    for col_idx in range(partitions.shape[1])
                ]
                for row_idx, row_internal_indices in rows_partition_index_dict.items()
            ]
        )
    else:
        output_partitions = np.array(
            [
                [
                    partitions[row_idx][col_idx].mask(row_internal_indices, col_internal_indices)
                    for col_idx, col_internal_indices in columns_partition_index_dict.items()
                ]
                for row_idx, row_internal_indices in rows_partition_index_dict.items()
            ]
         )
    ## Since whole partitions could be dropped above, need to make sure coord index is correct now
    reset_coord(output_partitions)

    return output_partitions

def groupby_map(partitions, axis, keys_partitions, map_func):
    """Perform repartitioning along given axis

    Args:
        partitions: the masked partitions
        axis: {0 for ‘index’, 1 for ‘columns’}, default 0
            Split along rows (0) or columns (1).
        keys_partitions: the keys partitions
        map_func:

    Return:
        output_partitions: a numpy array of partitions
    """

    keys_partitions = axis_partition(keys_partitions, axis^1)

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


def reset_coord(partitions):
    num_rows, num_cols = partitions.shape
    for r in range(num_rows):
        for c in range(num_cols):
            partitions[r][c].coord = (r,c)


def squeeze(partitions, axis=None):
    output_partitions = np.array([
        [part.squeeze(axis) for part in row_partitions]
        for row_partitions in partitions
    ])
    return output_partitions


def get_dict_of_internal_index(part_sizes, indices):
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


def indexing_mask(partitions, rows_index, columns_index):
    partition_column_widths = get_column_widths(partitions)
    partition_row_lengths = get_row_lengths(partitions)

    if rows_index is not None:
        rows_partition_index_dict = get_dict_of_internal_index(partition_row_lengths, rows_index)
    if columns_index is not None:
        columns_partition_index_dict = get_dict_of_internal_index(partition_column_widths, columns_index)

    if rows_index is None and columns_index is not None:
        output_partitions = np.array(
            [
                [
                    partitions[row_idx][col_idx].mask(None, col_internal_indices)
                    for col_idx, col_internal_indices in columns_partition_index_dict.items()
                ]
                for row_idx in range(partitions.shape[0])
            ]
        )
    elif columns_index is None and rows_index is not None:
        output_partitions = np.array(
            [
                [
                    partitions[row_idx][col_idx].mask(row_internal_indices, None)
                    for col_idx in range(partitions.shape[1])
                ]
                for row_idx, row_internal_indices in rows_partition_index_dict.items()
            ]
        )
    else:
        output_partitions = np.array(
            [
                [
                    partitions[row_idx][col_idx].mask(row_internal_indices, col_internal_indices)
                    for col_idx, col_internal_indices in columns_partition_index_dict.items()
                ]
                for row_idx, row_internal_indices in rows_partition_index_dict.items()
            ]
         )
    ## Since whole partitions could be dropped above, need to make sure coord index is correct now
    reset_coord(output_partitions)

    return output_partitions
