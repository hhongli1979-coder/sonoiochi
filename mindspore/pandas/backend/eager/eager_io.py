import numpy as np
import pandas
import mindspore.pandas as mpd
from .eager_frame import EagerFrame
from .partition import Partition

def read_csv(filepath):
    pandas_df = pandas.read_csv(filepath)
    partition = Partition(pandas_df, (0,0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
    output_frame = EagerFrame(np.array([[partition]])) #single partition

    #TODO: add code to figureout repartition shape
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def from_numpy(input_array, index, columns):
    pandas_df = pandas.DataFrame(input_array, index=index, columns=columns)
    partition = Partition(pandas_df, (0,0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
    output_frame = EagerFrame(np.array([[partition]])) #single partition

    #TODO: add code to figureout repartition shape
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def from_numpy2(input_array):
    input_rows, input_cols = input_array.shape
    part_rows, part_cols = mpd.config.partition_shape
    part_row_size = max(1, round(input_rows / part_rows))
    part_col_size = max(1, round(input_cols / part_cols))
    print('part row cols ', (part_row_size, part_col_size))
    output_partitions = np.array(
        [
            [Partition(
                pandas.DataFrame(input_array[i : i + part_row_size, j : j + part_col_size]),
                (p, q),
                part_row_size,
                part_col_size)
                for j, q in zip(range(0, input_cols, part_col_size), range(part_cols))
            ]
            for i, p in zip(range(0, input_rows, part_row_size), range(part_rows))
        ]
    )
    return EagerFrame(output_partitions)


def from_pandas(pandas_df):
    partition = Partition(pandas_df, (0, 0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
    output_frame = EagerFrame(np.array([[partition]]))  # single partition

    # TODO: add code to figure out repartition shape
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def create_backend_frame(data, index, columns):
    if isinstance(data, np.ndarray):
        return from_numpy(data, index=index, columns=columns)
    else:
        pandas_df = pandas.DataFrame(data, index=index, columns=columns)
        return from_pandas(pandas_df)
