import numpy as np
import pandas
import os
from io import BytesIO
from threading import Thread
import pandas._libs.lib as lib
import pathlib

import mindspore.pandas as mpd
from .eager_frame import EagerFrame
from .partition import Partition

def read_csv(filepath, **kwargs):

    header = kwargs.get('header', "infer")

    if kwargs.get('sep', lib.no_default) == lib.no_default and \
        kwargs.get('delimiter', None) == None and \
        (header == 'infer' or header == None) and \
        kwargs.get('names', lib.no_default) == lib.no_default and \
        kwargs.get('index_col', None) == None and \
        kwargs.get('usecols', None) == None and \
        kwargs.get('squeeze', False) == False and \
        kwargs.get('prefix', lib.no_default) == lib.no_default and \
        kwargs.get('mangle_dups_cols', True) == True and \
        kwargs.get('dtype', None) == None and \
        kwargs.get('engine', None) == None and \
        kwargs.get('converters', None) == None and \
        kwargs.get('true_values', None) == None and \
        kwargs.get('false_values', None) == None and \
        kwargs.get('skipinitialspace', False) == False and \
        kwargs.get('skiprows', None) == None and \
        kwargs.get('skipfooter', 0) == 0 and \
        kwargs.get('nrows', None) == None and \
        kwargs.get('na_values', None) == None and \
        kwargs.get('keep_default_na', True) == True and \
        kwargs.get('na_filter', True) == True and \
        kwargs.get('verbose', False) == False and \
        kwargs.get('skip_blank_lines', True) == True and \
        kwargs.get('parse_dates', False) == False and \
        kwargs.get('infer_datetime_format', False) == False and \
        kwargs.get('keep_date_col', False) == False and \
        kwargs.get('date_parser', None) == None and \
        kwargs.get('dayfirst', False) == False and \
        kwargs.get('cache_dates', True) == True and \
        kwargs.get('iterator', False) == False and \
        kwargs.get('chunksize', None) == None and \
        kwargs.get('compression', "infer") == "infer" and \
        kwargs.get('thousands', None) == None and \
        kwargs.get('decimal', ".") == "." and \
        kwargs.get('lineterminator', None) == None and \
        kwargs.get('quotechar', '"') == '"' and \
        kwargs.get('quoting', 0) == 0 and \
        kwargs.get('doublequote', True) == True and \
        kwargs.get('escapechar', None) == None and \
        kwargs.get('comment', None) == None and \
        kwargs.get('encoding', None) == None and \
        kwargs.get('encoding_errors', "strict") == "strict" and \
        kwargs.get('dialect', None) == None and \
        kwargs.get('error_bad_lines', None) == None and \
        kwargs.get('warn_bad_lines', None) == None and \
        kwargs.get('on_bad_lines', None) == None and \
        kwargs.get('delim_whitespace', False) == False and \
        kwargs.get('low_memory', True) == True and \
        kwargs.get('memory_map', False) == False and \
        kwargs.get('float_precision', None) == None and \
        kwargs.get('storage_options', None) == None:\

        df = fast_read_csv(filepath, header=kwargs.get('header', "infer"))
    else:
        df = pandas.read_csv(filepath, **kwargs)

    partition = Partition(df, (0,0), num_rows=len(df), num_cols=len(df.columns))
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

def run_fast_get_split_points_cpp(file_path):
    '''
    Calls cpp file and gets split_values from its output
    '''
    cur_work_dir = str(pathlib.Path(__file__).parent.resolve())
    # get_split_points_path = cur_work_dir + "/get_split_points"
    import mindspore._c_dataengine as cde
    num_threads = mpd.config.partition_shape[0]
    if num_threads < 4:
        num_threads = 4
    split_str = cde.PandasUtil.read_csv_offset(file_path, num_threads) 
    return split_str

def fast_make_splits(file_path):
    '''
    Make split_points. We create a split between 2 consecutive split_points. 
    So if split_points is [-1, 5, 15], we create 2 splits -> [0, 5] and [6, 15]
    '''
    splits_str = run_fast_get_split_points_cpp(file_path)
    if int(splits_str[0]) < 5000: # 5000 is the number of bytes where we can afford to combine 2 chunks. We do this to avoid chunks with only header and no dataframe.
        splits_str.pop(0)
    split_points = [0 - 1]

    for i in splits_str:
        split_points.append(int(i))

    split_points.append(os.path.getsize(file_path))
    return split_points

def fast_read_chunk_thread(f, dfs, num_thread, split_points, header):
    '''
    Go to proper location in the file using seek() and read exact chunk. And then call pandas.read_csv() on the chunk.
    '''
    f.seek(split_points[num_thread]+1, 0)
    chunk = f.read(split_points[num_thread+1] - split_points[num_thread] - 1)
    chunk_b = BytesIO(chunk)
    f.close()

    if num_thread != 0:
        header = None
    try:
        dfs[num_thread] = pandas.read_csv(chunk_b, header=header)
    except Exception as e:
        print(f"in fast_read_csv, read_csv gave exception {e}")

def fast_read_file_threads(file_name, split_points, header):
    '''
    read using multi-threading
    '''
    num_threads = len(split_points)-1
    dfs = [None for _ in range(num_threads)]
    threads = [None for _ in range(num_threads)]

    for i in range(num_threads):
        f = open(file_name, 'rb')
        threads[i] = Thread(target=fast_read_chunk_thread, name=("thread"+str(i)), args=(f, dfs, i, split_points, header))
        threads[i].start()

    for i in range(num_threads):
        threads[i].join()

    return dfs

def fast_read_csv(file_path, header):
    '''
    optimized version of read_csv()
    Only works for ASCII CSV files
    For now, supports only 1 parameter - header
    '''

    split_points = fast_make_splits(file_path)

    dfs = fast_read_file_threads(file_path, split_points, header)

    for i in range(1, len(dfs)):
        if dfs[i] is not None:
            dfs[i].columns = dfs[0].columns

    eager_df = pandas.concat(dfs, ignore_index=True)

    return eager_df
