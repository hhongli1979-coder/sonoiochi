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

if mpd.config.concurrency in ["multiprocess", "plasma", "ray", "yr"]:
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

        try:
            output_frame = fast_read_csv(filepath, header=kwargs.get('header', "infer"))
            output_frame.set_index(None)
            return output_frame
        except Exception as e:
             print("Warning, issue with parallel read csv, defaulting back to pandas read_csv", e)

    df = pandas.read_csv(filepath, **kwargs)
    partition = Partition.put(df, (0,0), num_rows=len(df), num_cols=len(df.columns))
    output_frame = EagerFrame(np.array([[partition]])) #single partition

    #TODO: add code to figureout repartition shape
    output_frame = output_frame.repartition(mpd.config.partition_shape)

    if kwargs.get('index_col', None):
        output_frame.set_index(df.index)
    else:
        output_frame.set_index(None)

    return output_frame

def read_feather(filepath, **kwargs):
    df = pandas.read_feather(filepath, **kwargs)
    partition = Partition.put(df, (0,0), num_rows=len(df), num_cols=len(df.columns))
    output_frame = EagerFrame(np.array([[partition]]))
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame

def _partition_numpy(input_array, index, columns, output_shape):

    def slice_task(input_array, index, columns, i, j, part_row_size, part_col_size, p, q):
        input_rows = input_array.shape[0]
        input_cols = 1
        if input_array.ndim == 2:
            input_cols = input_array.shape[1]
        i_end = min(i + part_row_size, input_rows)
        j_end = min(j + part_col_size, input_cols)
        if index is None:
            index_slice = range(i, i_end)
        else:
            index_slice = index[i : i_end].copy()
        if columns is None:
            column_slice = range(j, j_end)
        else:
            column_slice = columns[j : j_end].copy()
        if input_array.ndim == 2:
            input_slice = input_array[i : i_end, j : j_end].copy()
        else:
            input_slice = input_array[i : i_end].copy()
        return Partition.put(
                    pandas.DataFrame(input_slice, index=index_slice, columns=column_slice),
                    (p, q),
                    i_end - i,
                    j_end - j)

    input_rows = input_array.shape[0]
    input_cols = 1
    if input_array.ndim == 2:
        input_cols = input_array.shape[1]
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


def from_numpy(input_array, index, columns, dtype, copy):
    # # TODO: remove the conditional after fixing all plasma and ray bugs
    # if mpd.config.concurrency == "plasma" or mpd.config.concurrency == "ray":
    #     partitions = _partition_numpy(input_array, index, columns, mpd.config.partition_shape)
    #     output_frame = EagerFrame(partitions)
    # else:
    pandas_df = pandas.DataFrame(input_array, index=index, columns=columns, dtype=dtype, copy=copy)
    partition = Partition.put(data=pandas_df, coord=(0, 0))
    output_frame = EagerFrame(np.array([[partition]])) #single partition

    #TODO: add code to figureout repartition shape
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def from_pandas(pandas_df, container_type=pandas.DataFrame):
    partition = Partition.put(data=pandas_df, coord=(0, 0))
    output_frame = EagerFrame(np.array([[partition]]))  # single partition

    # TODO: add code to figure out repartition shape
    if container_type == pandas.Series:
        output_frame = output_frame.repartition((mpd.config.partition_shape[0], 1))
    else:
        output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame


def create_backend_frame(data, index, columns, dtype, copy, container_type=pandas.DataFrame):
    if container_type == pandas.Series:
        if columns is not None:
            raise ValueError(f"No axis named {columns} for object type Series")
        else:
            pandas_series = pandas.Series(data, index=index, dtype=dtype, copy=copy)
            return from_pandas(pandas_series, container_type=container_type)
    elif container_type == mpd.Parallel:
        if data is None:
            data = []
        if isinstance(data, list):
            partition = Partition.put(data, coord=(0, 0), container_type=container_type)
            output_frame = EagerFrame(np.array([[partition]]))  # single partition

            # TODO: add code to figure out repartition shape
            output_frame = output_frame.repartition((mpd.config.partition_shape[0], 1))
            return output_frame
        else:
            raise ("Error container type not known", container_type, type(data))
    else:
        if isinstance(data, np.ndarray):
            return from_numpy(data, index=index, columns=columns, dtype=dtype, copy=copy)
        if isinstance(data, mpd.Series):
            if data.name is not None:
                if lib.is_list_like(data.name):
                    raise TypeError(f"unhashable type: 'list'")
                else:
                    columns = [data.name]
            pandas_df = pandas.DataFrame(data, index=index, columns=columns, dtype=dtype, copy=copy)
            return from_pandas(pandas_df)
        else:
            pandas_df = pandas.DataFrame(data, index=index, columns=columns, dtype=dtype, copy=copy)
            return from_pandas(pandas_df)


def read_csv_mapfn(df_meta, **kwargs):

    df_meta = df_meta.iloc[0]
    f = open(df_meta.filepath, 'rb')
    f.seek(df_meta.start, 0)
    chunk = f.read(df_meta.end - df_meta.start)
    df_first_row = kwargs.pop('df_first_row')
    header_None = isinstance(df_first_row, pandas.DataFrame)
    if header_None:
        df_first_row = df_first_row.to_string()
        list_string = df_first_row.split()
        #get the column names and add it to each partition
        df_first_row = ','.join(list_string[:len(list_string)//2])
        df_first_row = df_first_row + '\n'
        df_first_row = df_first_row.encode()
        chunk = df_first_row + chunk
    chunk_b = BytesIO(chunk)
    f.close()

    df = None
    try:
        df = pandas.read_csv(chunk_b, header=df_meta["header"])
        df_num_cols = len(df.columns)
        if len(df.columns) == len(df_meta["column_names"]):
            df.columns = df_meta["column_names"]
        else:
            df.columns = df_meta["column_names"][0:df_num_cols]
            df.reindex(df_meta["column_names"], axis="columns")
        if not df.dtypes.equals(df_meta["column_types"]):
            # Return None and we will check in caller if there are invalid partitions
            return None
    except Exception as e:
        print(f"in fast_read_csv, read_csv gave exception {e}", flush=True)

    if header_None:
        # in header==None case, get rid of the first row (i.e. column names) being attached to each partition previously
        return df.iloc[1:]
    else:
        return df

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

def fast_read_csv(file_path, header, **kwargs):
    '''
    optimized version of read_csv()
    Only works for ASCII CSV files
    For now, supports only 1 parameter - header
    '''

    split_points = fast_make_splits(file_path)

    # read first 3 rows to get column types and header info
    min_number_rows = 3
    df_head = pandas.read_csv(file_path, header=header, nrows=min_number_rows)
    cols = df_head.columns
    dtypes = df_head.dtypes

    #for header==None, get the first row(including column names) first, and attach it to each partiton to get the correct result
    if header == None:
        df_first_row = pandas.read_csv(file_path, nrows=1)
    else:
        df_first_row = None

    df_meta = pandas.DataFrame(None, columns=["start", "end", "column_names", "column_types", "filepath", "header"])
    for i in range(len(split_points)-1):
        local_header = None if (i > 0) else header
        df_meta.loc[i] = [split_points[i], split_points[i+1], cols, dtypes, file_path, local_header]

    meta_partition = Partition.put(df_meta, (0,0), num_rows=len(df_meta), num_cols=len(df_meta.columns))
    meta_frame = EagerFrame(np.array([[meta_partition]])) #single partition
    meta_frame = meta_frame.repartition((len(df_meta),1))

    kwargs["df_first_row"] = df_first_row
    frame = meta_frame.map(read_csv_mapfn, **kwargs)

    # If chunking caused issues with column datatypes revert to pandas
    # This can be commented out for performance testing, need to find a better way
    valid = True
    for row_part in frame.partitions:
        if not row_part[0].container_type == pandas.DataFrame and not row_part[0].container_type == pandas.Series:
            valid = False
    if valid == False:
        print("Warning, parallel read_csv hit some issues so defaulting to serial pandas read_csv")
        orig_df = pandas.read_csv(file_path, header=header)
        partition = Partition.put(orig_df, (0,0), num_rows=len(orig_df), num_cols=len(orig_df.columns))
        frame = EagerFrame(np.array([[partition]])) #single partition
        frame = frame.repartition((len(df_meta),1))

    return frame


def build_series_backend_frame(data, index, dtype, name, copy):
    if isinstance(data, pandas.Series):
        # TODO: If index/dtype/name is given, we need to create a new series
        if index or dtype or name:
            data = pandas.Series(data, index, dtype, name, copy)
        pandas_df = pandas.DataFrame(data)
        return from_pandas(pandas_df, container_type=pandas.Series)
    elif isinstance(data, mpd.Series):
        # TODO: If index/dtype/name specified, need to do the selection
        return data.copy(deep=True)
    else:
        pandas_df = pandas.DataFrame(pandas.Series(data, index=index, dtype=dtype, name=name, copy=copy))
        return from_pandas(pandas_df, container_type=pandas.Series)
