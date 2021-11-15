import concurrent.futures
import numpy as np
import pandas

from .partition import Partition
from .partition_operators import mask, groupby_reduce

def map(partitions, map_func):
    output_partitions = np.ndarray(partitions.shape, dtype=object)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_parts = {executor.submit(part.apply, map_func) : part for row_parts in partitions for part in row_parts}
        for future in concurrent.futures.as_completed(future_parts):
            input_part = future_parts[future]
            output_part = future.result()
            output_partitions[output_part.coord] = output_part
    return output_partitions

def reduce(partitions, reduce_func):
    num_rows, num_cols = partitions.shape
    col_parts = []
    for j in range(num_cols):
        col_parts.append(Partition(pandas.concat([part.get() for part in partitions[:, j]])))
    output_partitions = np.array(
        [
            [part.apply(reduce_func) ]
            for part in col_parts
        ]
    )
    return output_partitions

def repartition(partitions, output_shape):
    input_shape = partitions.shape

    def slice_task(df, i, j, part_row_size, part_col_size, p, q):
        return Partition(
                    df.iloc[i : i + part_row_size, j : j + part_col_size].copy(),
                    (p, q),
                    part_row_size,
                    part_col_size)

    if input_shape == (1,1):
        df = partitions[0,0].get()
        part_row_size = max(1, round(len(df) / output_shape[0]))
        part_col_size = max(1, round(len(df.columns) / output_shape[1]))
        output_partitions = np.ndarray(output_shape, dtype=object)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_parts = {}
            for i, p in zip(range(0, len(df), part_row_size), range(output_shape[0])):
                for j, q in zip(range(0, len(df.columns), part_col_size), range(output_shape[1])):
                    future_parts[executor.submit(slice_task, df, i, j, part_row_size, part_col_size, p, q)] = (p,q)

            for future in concurrent.futures.as_completed(future_parts):
                input_coord = future_parts[future]
                output_part = future.result()
                output_partitions[output_part.coord] = output_part

        return output_partitions
    else:
        print('Repartition not supported')
        return None

def to_pandas(partitions):
    row_dfs = [pandas.concat([part.get() for part in row_parts], axis=1) for row_parts in partitions]
    output_df = pandas.concat(row_dfs)
    return output_df

def axis_partition(partitions, axis):
    """Perform repartitioning along given axis

    Args:
        partitions: the input partitions
        axis: {0, 1}
            0 for column partitions, 1 for row partitions

    Return:
        output_partitions: a numpy array of partitions
    """
    num_rows, num_cols = partitions.shape
    def wrap_partitions(axis, idx):
        if axis == 0:
            data = pandas.concat([part.get() for part in partitions[:, idx]], axis=axis)
            coord = (0, idx)
        else:
            data = pandas.concat([part.get() for part in partitions[idx, :]], axis=axis)
            coord = (idx, 0)
        data_r, data_c = data.shape
        return Partition(data=data, coord=coord, num_rows=data_r, num_cols=data_c)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        if axis == 0:
            output_parts = np.ndarray((1, num_cols), dtype=object)
            future_parts = {executor.submit(wrap_partitions, axis, j): j for j in range(num_cols)}
            for future in concurrent.futures.as_completed(future_parts):
                idx = future_parts[future]
                output_parts[0][idx] = future.result()
        elif axis == 1:
            output_parts = np.ndarray((num_rows, 1), dtype=object)
            future_parts = {executor.submit(wrap_partitions, axis, i): i for i in range(num_rows)}
            for future in concurrent.futures.as_completed(future_parts):
                idx = future_parts[future]
                output_parts[idx][0] = future.result()

    return output_parts

def to_numpy(partitions):
    return np.block([[part.get().to_numpy() for part in row_parts] for row_parts in partitions])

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
    output_partitions = np.ndarray(partitions.shape, dtype=object)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        if axis == 0:
            future_parts = {executor.submit(part.group_apply, map_func, key_parts[0]) : part
            for row_parts, key_parts in zip(partitions, keys_partitions) for part in row_parts }
        else:
            future_parts = {executor.submit(part.group_apply, map_func, key_parts[0]) : part
            for row_parts in partitions for part, key_parts in zip(row_parts, keys_partitions)}

        for future in concurrent.futures.as_completed(future_parts):
            input_part = future_parts[future]
            output_part = future.result()
            output_partitions[output_part.coord] = output_part
    return output_partitions
