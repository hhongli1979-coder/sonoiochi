import concurrent.futures
import numpy as np
import pandas
from math import ceil

from .ds_partition import DSPartition as Partition
from .multithread_operators import to_csv, repartition
from .partition_operators import to_numpy, to_pandas, get_column_widths, get_row_lengths, get_dict_of_partition_index
from .scheduler import Scheduler


def map(partitions, map_func):
    map_func_id = Scheduler.put(map_func)
    output_partitions = np.ndarray(partitions.shape, dtype=object)
    input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}

    pending_ids = list(input_futures.keys())
    while len(pending_ids) > 0:
        ready_ids, pending_ids = Scheduler.wait(pending_ids)
        for fid in ready_ids:
            output_part = input_futures[fid].apply(map_func_id)
            output_partitions[output_part.coord] = output_part

    return output_partitions


def _remote_map_axis(client, data_id_list, func_id, axis):
    num_data = len(data_id_list)
    status, values = client.get([*data_id_list, func_id], 1)

    # sometimes has error when getting dataframe from object store.
    # TODO: Need to return errored id back to pending list.
    # The return value for error id is an empty string. 
    # Loop through all values to remove bad values.
    data_list = []
    for v in values:
        if isinstance(v, pandas.DataFrame):
            data_list.append(v)

    axis_df = pandas.concat(data_list, axis=axis)
    func = values[-1]
    output = func(axis_df)
    return output


# TODO: Should repartition to multiple axis partition so that concat and reduction is distributed
def reduce(partitions, reduce_func, axis=0):
    reduce_func_id = Scheduler.put(reduce_func)
    if axis == 0:
        output_partitions = np.ndarray((1, partitions.shape[1]), dtype=object)
    else:
        output_partitions = np.ndarray((partitions.shape[0], 1), dtype=object)
    input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}

    pending_ids_mask = np.zeros(partitions.shape)
    pending_ids = list(input_futures.keys())
    while len(pending_ids) > 0:
        ready_ids, pending_ids = Scheduler.wait(pending_ids)
        for fid in ready_ids:
            coord = input_futures[fid].coord
            pending_ids_mask[coord] = 1
            if axis == 0:
                idx = coord[1]
                # start reduction as soon as whole column of partitions are ready
                if pending_ids_mask[:, idx].all():
                    axis_id_list = [part.data_id for part in partitions[:, idx]]
                    future_id = Scheduler.remote(_remote_map_axis, axis_id_list, reduce_func_id, axis)
                    output_part = Partition(future_id, coord=(0, idx))
                    output_partitions[output_part.coord] = output_part
            elif axis == 1:
                idx = coord[0]
                if pending_ids_mask[idx, :].all():
                    axis_id_list = [part.data_id for part in partitions[idx, :]]
                    future_id = Scheduler.remote(_remote_map_axis, axis_id_list, reduce_func_id, axis)
                    output_part = Partition(future_id, coord=(idx, 0))
                    output_partitions[output_part.coord] = output_part

    return output_partitions


def repartition(partitions, output_shape):
    input_shape = partitions.shape

    def slice_task(df, i, j, part_row_size, part_col_size, p, q):
        return Partition.put(
            df.iloc[i: i + part_row_size, j: j + part_col_size].copy(),
            (p, q),
            part_row_size,
            part_col_size)

    if input_shape == (1, 1):
        df = partitions[0, 0].get()
    else:
        df = to_pandas(partitions)
    part_row_size = max(1, ceil(len(df) / output_shape[0]))
    part_col_size = max(1, ceil(len(df.columns) / output_shape[1]))
    n_rows = len(df) // part_row_size if len(df) % part_row_size == 0 else len(df) // part_row_size + 1
    n_cols = len(df.columns) // part_col_size if len(df.columns) % part_col_size == 0 \
        else len(df.columns) // part_col_size + 1
    output_partitions = np.ndarray((n_rows, n_cols), dtype=object)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_parts = {}
        for i, p in zip(range(0, len(df), part_row_size), range(output_shape[0])):
            for j, q in zip(range(0, len(df.columns), part_col_size), range(output_shape[1])):
                future_parts[executor.submit(slice_task, df, i, j, part_row_size, part_col_size, p, q)] = (p, q)

        for future in concurrent.futures.as_completed(future_parts):
            input_coord = future_parts[future]
            output_part = future.result()
            output_partitions[output_part.coord] = output_part

    return output_partitions


def _remote_concat_axis(client, data_id_list, axis):
    num_data = len(data_id_list)
    status, values = client.get([*data_id_list], 1)

    # sometimes has error when getting dataframe from object store.
    # TODO: Need to return errored id back to pending list.
    # The return value for error id is an empty string. 
    # Loop through all values to remove bad values.
    data_list = []
    for v in values:
        if isinstance(v, pandas.DataFrame):
            data_list.append(v)

    output = pandas.concat(data_list, axis=axis)
    return output


def axis_partition(partitions, axis):
    """Perform repartitioning along given axis

    Args:
        partitions: the input partitions
        axis: {0, 1}
            0 for column partitions, 1 for row partitions

    Return:
        output_partitions: a numpy array of partitions
    """
    # similar to reduce, except no apply_func
    if axis == 0:
        output_partitions = np.ndarray((1, partitions.shape[1]), dtype=object)
    else:
        output_partitions = np.ndarray((partitions.shape[0], 1), dtype=object)
    input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}

    pending_ids_mask = np.zeros(partitions.shape)
    pending_ids = list(input_futures.keys())
    while len(pending_ids) > 0:
        ready_ids, pending_ids = Scheduler.wait(pending_ids)
        for fid in ready_ids:
            coord = input_futures[fid].coord
            pending_ids_mask[coord] = 1
            if axis == 0:
                idx = coord[1]
                # start concat as soon as whole column of partitions are ready
                if pending_ids_mask[:, idx].all():
                    axis_id_list = [part.data_id for part in partitions[:, idx]]
                    future_id = Scheduler.remote(_remote_concat_axis, axis_id_list, axis)
                    output_part = Partition(future_id, coord=(0, idx))
                    output_partitions[output_part.coord] = output_part
            elif axis == 1:
                idx = coord[0]
                if pending_ids_mask[idx, :].all():
                    axis_id_list = [part.data_id for part in partitions[idx, :]]
                    future_id = Scheduler.remote(_remote_concat_axis, axis_id_list, axis)
                    output_part = Partition(future_id, coord=(idx, 0))
                    output_partitions[output_part.coord] = output_part

    return output_partitions


def mask(partitions, rows_index, columns_index):
    partition_column_widths = get_column_widths(partitions)
    partition_row_lengths = get_row_lengths(partitions)
    num_rows, num_cols = partitions.shape

    if rows_index is not None:
        rows_partition_index_dict = get_dict_of_partition_index(partitions, partition_row_lengths, rows_index)
        num_rows = len(rows_partition_index_dict)
    else:
        rows_partition_index_dict = {i: slice(None) for i in range(num_rows)}

    if columns_index is not None:
        columns_partition_index_dict = get_dict_of_partition_index(partitions, partition_column_widths, columns_index)
        num_cols = len(columns_partition_index_dict)
    else:
        columns_partition_index_dict = {i: slice(None) for i in range(num_cols)}

    output_shape = (num_rows, num_cols)
    output_partitions = np.ndarray(output_shape, dtype=object)
    input_futures = {part.data_id: part for row_parts in partitions for part in row_parts
                     if part.coord[0] in rows_partition_index_dict.keys() and
                     part.coord[1] in columns_partition_index_dict.keys()}

    row_id_mapping = {v: k for k, v in enumerate(rows_partition_index_dict)}
    col_id_mapping = {v: k for k, v in enumerate(columns_partition_index_dict)}

    pending_ids = list(input_futures.keys())
    while len(pending_ids) > 0:
        ready_ids, pending_ids = Scheduler.wait(pending_ids)
        for fid in ready_ids:
            coord = input_futures[fid].coord
            row_internal_indices = rows_partition_index_dict[coord[0]]
            col_internal_indices = columns_partition_index_dict[coord[1]]
            output_part = input_futures[fid].mask(row_internal_indices, col_internal_indices)
            output_part.coord = row_id_mapping.get(output_part.coord[0]), col_id_mapping.get(output_part.coord[1])
            output_partitions[output_part.coord] = output_part

    return output_partitions


def groupby_map(partitions, axis, keys_partitions, map_func):
    map_func_id = Scheduler.put(map_func)

    # TODO: stream down finished axis_partition instead of waiting for all axis_partitions
    keys_partitions = axis_partition(keys_partitions, axis ^ 1)
    keys_futures = {part.data_id: part for row_parts in keys_partitions for part in row_parts}

    output_partitions = np.ndarray(partitions.shape, dtype=object)
    input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}

    input_pending_mask = np.zeros(partitions.shape)
    key_pending_mask = np.zeros(keys_partitions.shape)
    pending_ids = list(input_futures.keys()) + list(keys_futures.keys())
    while len(pending_ids) > 0:
        ready_ids, pending_ids = Scheduler.wait(pending_ids)
        for fid in ready_ids:
            has_input_fid = True
            if fid in input_futures:
                coord = input_futures[fid].coord
                input_pending_mask[coord] = 1
            elif fid in keys_futures:
                has_input_fid = False
                coord = keys_futures[fid].coord
                key_pending_mask[coord] = 1
            else:
                print('unexpected future id', fid)

            if axis == 0:
                row = coord[0]
                if has_input_fid and key_pending_mask[row, 0] == 1:
                    input_part = input_futures[fid]
                    key_part = keys_partitions[row, 0]
                    output_part = input_part.group_apply(map_func_id, key_part.data_id)
                    output_partitions[output_part.coord] = output_part
                elif not has_input_fid:
                    for col in range(partitions.shape[1]):
                        if input_pending_mask[row, col] == 1:
                            input_part = partitions[row, col]
                            key_part = keys_futures[fid]
                            output_part = input_part.group_apply(map_func_id, key_part.data_id)
                            output_partitions[output_part.coord] = output_part
                            input_pending_mask[row, col] = 0  # turn off so don't apply again
            else:
                col = coord[1]
                if has_input_fid and key_pending_mask[0, col] == 1:
                    input_part = input_futures[fid]
                    key_part = keys_partitions[0, col]
                    output_part = input_part.group_apply(map_func_id, key_part.data_id)
                    output_partitions[output_part.coord] = output_part
                elif not has_input_fid:
                    for row in range(partitions.shape[0]):
                        if input_pending_mask[row, col] == 1:
                            input_part = partitions[row, col]
                            key_part = keys_futures[fid]
                            output_part = input_part.group_apply(map_func_id, key_part.data_id)
                            output_partitions[output_part.coord] = output_part
                            input_pending_mask[row, col] = 0  # turn off so don't apply again

    return output_partitions
