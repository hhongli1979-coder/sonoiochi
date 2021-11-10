import numpy as np
import pandas

from .partition import Partition

def map(partitions, map_func):
    output_partitions = np.array(
        [
            [part.apply(map_func) for part in row_parts]
            for row_parts in partitions
        ]
    )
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
    if input_shape == (1,1):
        df = partitions[0,0].get()
        part_row_size = max(1, round(len(df) / output_shape[0]))
        part_col_size = max(1, round(len(df.columns) / output_shape[1]))
        output_partitions = np.array(
            [
                [Partition(
                    df.iloc[i : i + part_row_size, j : j + part_col_size].copy(),
                    (p, q), 
                    part_row_size,
                    part_col_size)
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
    if axis == 0:
        output_parts = np.ndarray((1, num_cols), dtype=object)
        for j in range(num_cols):
            output_parts[0][j] = Partition(pandas.concat([part.get() for part in partitions[:, j]], axis=axis))
    elif axis == 1:
        output_parts = np.ndarray((num_rows, 1), dtype=object)
        for i in range(num_rows):
            output_parts[i][0] = Partition(pandas.concat([part.get() for part in partitions[i, :]], axis=axis))

    return output_parts

def to_numpy(partitions):
    return np.block([[part.get().to_numpy() for part in row_parts] for row_parts in partitions])
