import concurrent.futures
import math
import numpy as np
import pandas
import os
from io import BytesIO
from threading import Thread
import pandas._libs.lib as lib
import pathlib

import mindspore.pandas as mpd
from .eager_frame import EagerFrame

if mpd.config.concurrency == "multiprocess" or mpd.config.concurrency == "plasma" or mpd.config.concurrency == "ray":
    from .ds_partition import DSPartition as Partition
else:
    from .partition import Partition


def read_csv(filepath, **kwargs):

    header = kwargs.get('header', "infer")

    if isinstance(filepath, str) and \
        os.path.exists(filepath) and \
        kwargs.get('sep', lib.no_default) == lib.no_default and \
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
        pandas.io.common.infer_compression(filepath, "infer") == None and \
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

    partition = Partition.put(df, (0,0), num_rows=len(df), num_cols=len(df.columns))
    output_frame = EagerFrame(np.array([[partition]])) #single partition

    #TODO: add code to figureout repartition shape
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def read_csv_chunk(filepath):
    csv_iter = pandas.read_csv(filepath, chunksize=1000000, memory_map=True)
    partition_list = []
    for i, pandas_df in enumerate(csv_iter):
        partition_list.append(Partition.put(pandas_df, (i,0)))
    print('>>> num chunk', len(partition_list))
    output_frame = EagerFrame(np.array(partition_list).reshape((len(partition_list), 1)))

    return output_frame


def _partition_numpy(input_array, index, columns, output_shape):

    def slice_task(input_array, index, columns, i, j, part_row_size, part_col_size, p, q):
        input_rows, input_cols = input_array.shape
        i_end = min(i + part_row_size, input_rows)
        j_end = min(j + part_col_size, input_cols)
        if index is None:
            index_slice = None
        else:
            index_slice = index[i : i_end].copy()
        if columns is None:
            column_slice = None
        else:
            column_slice = columns[j : j_end].copy()
        input_slice = input_array[i : i_end, j : j_end].copy()
        return Partition.put(
                    pandas.DataFrame(input_slice, index=index_slice, columns=column_slice),
                    (p, q),
                    i_end - i,
                    j_end - j)

    input_rows, input_cols = input_array.shape
    part_row_size = max(1, math.ceil(input_rows / output_shape[0]))
    part_col_size = max(1, math.ceil(input_cols / output_shape[1]))
    n_rows = input_rows // part_row_size if input_rows % part_row_size == 0 else input_rows // part_row_size + 1
    n_cols = input_cols // part_col_size if input_cols % part_col_size == 0 \
        else input_cols // part_col_size + 1
    output_partitions = np.ndarray((n_rows, n_cols), dtype=object)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_parts = {}
        for i, p in zip(range(0, input_rows, part_row_size), range(output_shape[0])):
            for j, q in zip(range(0, input_cols, part_col_size), range(output_shape[1])):
                future_parts[executor.submit(slice_task, input_array, index, columns, i, j, part_row_size, part_col_size, p, q)] = (p,q)

        for future in concurrent.futures.as_completed(future_parts):
            input_coord = future_parts[future]
            output_part = future.result()
            output_partitions[output_part.coord] = output_part

    return output_partitions


def from_numpy(input_array, index, columns):
    #TODO: remove the conditional after fixing all plasma and ray bugs
    if mpd.config.concurrency == "plasma" or mpd.config.concurrency == "ray":
        partitions = _partition_numpy(input_array, index, columns, mpd.config.partition_shape)
        output_frame = EagerFrame(partitions)
    else:
        pandas_df = pandas.DataFrame(input_array, index=index, columns=columns)
        partition = Partition.put(pandas_df, (0,0))
        output_frame = EagerFrame(np.array([[partition]])) #single partition

        #TODO: add code to figureout repartition shape
        output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def from_pandas(pandas_df, is_series=False):
    partition = Partition.put(pandas_df, (0, 0), is_series=is_series)
    output_frame = EagerFrame(np.array([[partition]]))  # single partition

    # TODO: add code to figure out repartition shape
    if is_series:
        output_frame = output_frame.repartition((mpd.config.partition_shape[0], 1))
    else:
        output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def create_backend_frame(data, index, columns, is_series=False):
    if is_series:
        if columns is not None:
            raise ValueError(f"No axis named {columns} for object type Series")
        else:
            pandas_series = pandas.Series(data, index=index)
            return from_pandas(pandas_series, is_series=True)
    else:
        if isinstance(data, np.ndarray):
            return from_numpy(data, index=index, columns=columns)
        else:
            pandas_df = pandas.DataFrame(data, index=index, columns=columns)
            return from_pandas(pandas_df)


def run_fast_get_split_points_cpp(file_path):
    '''
    Calls cpp file and gets split_values from its output
    '''
    import mindspore._c_dataengine as cde
    num_threads = mpd.config.partition_shape[0]
    split_str = cde.PandasUtil.read_csv_offset(file_path, num_threads)
    return split_str


def find_next_newline(offset,f):
    f.seek(offset)
    partial_line = f.readline()
    offset = offset + len(partial_line)
    partial_line = f.readline()
    offset = offset + len(partial_line)
    return offset


def fast_make_splits(file_path):
    '''
    Make split_points. We create a split between 2 consecutive split_points.
    So if split_points is [-1, 5, 15], we create 2 splits -> [0, 5] and [6, 15]
    '''
    file_size = os.path.getsize(file_path)
    num_chunks = mpd.config.partition_shape[0]
    chunk_size = max(1,int(file_size / num_chunks))
    offset = chunk_size
    split_points = [0]
    with open(file_path, 'rb') as f:
        for i in range(num_chunks):

            offset = find_next_newline(offset, f)
            ## Check if the newline was at end of file
            if offset < file_size:
                split_points.append(offset)
                offset += chunk_size
            if offset >= file_size:
                split_points.append(file_size)
                break

    return split_points


def fast_read_chunk_thread(f, dfs, num_thread, split_points, header):
    '''
    Go to proper location in the file using seek() and read exact chunk. And then call pandas.read_csv() on the chunk.
    '''
    f.seek(split_points[num_thread], 0)
    chunk = f.read(split_points[num_thread+1] - split_points[num_thread])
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

    type_mismatch = False

    for i in range(1, len(dfs)):
        num_cols = len(dfs[0].columns)
        if dfs[i] is not None:
            df_num_cols = len(dfs[i].columns)
            ## deal with case where some df chunk has some missing columns in input
            if df_num_cols == num_cols:
                dfs[i].columns = dfs[0].columns
            else:
                dfs[i].columns = dfs[0].columns[0:df_num_cols]
                dfs[i].reindex(dfs[0].columns, axis="columns")
            if not dfs[i].dtypes.equals(dfs[0].dtypes):
                type_mismatch = True
                difference = dfs[i].dtypes.compare(dfs[0].dtypes)

    if type_mismatch == True:
        print("WARNING: Different chunks of file ", file_path, " have different column types, defaulting to pandas read_csv")
        #print(difference)
        eager_df = pandas.read_csv(file_path, header=header)
    else:
        eager_df = pandas.concat(dfs, ignore_index=True)

    return eager_df
