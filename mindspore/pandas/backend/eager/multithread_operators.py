import concurrent.futures
from ctypes import c_bool
import mmap
from multiprocessing import Process, Array
import numpy as np
import io
import stat
import os
import gzip
import bz2
import lzma

import pandas

from mindspore.pandas.util import *

from .partition import Partition
from .partition_operators import SinglethreadOperator


class MultithreadOperator(SinglethreadOperator):
    @classmethod
    def map(cls, partitions, map_func, pass_coord=False, **kwargs):
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            if pass_coord:
                future_parts = {executor.submit(part.apply, map_func, coord=(row_idx, col_idx), **kwargs):
                                    part for row_idx, row_parts in enumerate(partitions) for col_idx, part in
                                enumerate(row_parts)}
            else:
                future_parts = {executor.submit(part.apply, map_func, **kwargs): part for row_parts in partitions for
                                part
                                in row_parts}
            for future in concurrent.futures.as_completed(future_parts):
                input_part = future_parts[future]
                output_part = future.result()
                output_partitions[output_part.coord] = output_part
        return output_partitions

    @classmethod
    def injective_map(cls, partitions, cond_partitions, other, func, is_scalar):
        lrows, lcols = partitions.shape
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        if cond_partitions is None:
            # func.__call__(df, other)
            with concurrent.futures.ThreadPoolExecutor() as executor:
                if is_scalar:
                    future_parts = {executor.submit(partitions[i, j].apply, func, other): (i, j)
                                    for i in range(lrows) for j in range(lcols)}
                else:
                    if lcols > 1 and other.shape[1] == 1:
                        future_parts = {executor.submit(partitions[i, j].apply, func, other[j][0].get().squeeze(1)): (i, j)
                                        for i in range(lrows) for j in range(lcols)}
                    else:
                        future_parts = {executor.submit(partitions[i, j].apply, func, other[i][j].get()): (i, j)
                                        for i in range(lrows) for j in range(lcols)}
                for future in concurrent.futures.as_completed(future_parts):
                    output_part = future.result()
                    output_partitions[output_part.coord] = output_part
            return output_partitions

        # func.__call__(df, cond, other)
        if lcols > 1 and cond_partitions.shape[1] == 1:
            is_broadcast = True
        else:
            is_broadcast = False
        with concurrent.futures.ThreadPoolExecutor() as executor:
            if is_scalar:
                if is_broadcast:
                    future_parts = {
                        executor.submit(partitions[i, j].apply, func, cond_partitions[i, 0].get().squeeze(1), other): (i, j)
                        for i in range(lrows) for j in range(lcols)}
                else:
                    future_parts = {
                        executor.submit(partitions[i, j].apply, func, cond_partitions[i, j].get().squeeze(1), other): (i, j)
                        for i in range(lrows) for j in range(lcols)}
            else:
                future_parts = {
                    executor.submit(partitions[i, j].apply, func, cond_partitions[i, j].get(), other[i, j].get()): (
                        i, j)
                    for i in range(lrows) for j in range(lcols)}
            for future in concurrent.futures.as_completed(future_parts):
                output_part = future.result()
                output_partitions[output_part.coord] = output_part
        return output_partitions

    @classmethod
    def reduce(cls, partitions, reduce_func, axis=0, concat_axis=None):
        num_rows, num_cols = partitions.shape
        container_type = partitions[0, 0].container_type
        if concat_axis is None:
            concat_axis = axis

        def wrap_partitions(axis, idx):
            if axis == 0:
                if container_type is pandas.Series:
                    if concat_axis == 0:
                        data = pandas.concat([part.get() for part in partitions[:, idx]], axis=axis)
                    else:
                        data = pandas.concat([part.get().T for part in partitions[:, idx]], axis=axis)
                elif container_type is pandas.DataFrame:
                    data = pandas.concat([part.get() for part in partitions[:, idx]], axis=axis)
                else:
                    data = [part.get() for part in partitions[:, idx]]
                coord = (0, idx)
            else:
                data = pandas.concat([part.get() for part in partitions[idx, :]], axis=axis)
                coord = (idx, 0)
            data = reduce_func(data)
            # if result is scalar, return directly
            if np.isscalar(data):
                return Partition.put(data=data, coord=coord, container_type="scalar")
            return Partition.put(data=data, coord=coord)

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

    @classmethod
    def combine_reduce(cls, partitions, other_df_partitions, orig_df_cols, orig_other_cols, reduce_func):
        num_cols = partitions.shape[1]
        other_cols = other_df_partitions.shape[1]

        max_cols = max(num_cols, other_cols)

        def combine_partitions(idx):
            """
            No axis argument since pandas df.combine only applies to columns i.e. axis=0

            Since one of the dfs may have more partitions columns, check if idx surpasses the smaller df

            If yes, apply reduce_func with the smaller df as empty df
            """
            if idx >= num_cols:
                data = pandas.DataFrame([])
                data2 = pandas.concat([part.get() for part in other_df_partitions[:, idx]], axis=0)
                coord = (0, idx)
                if isinstance(data, pandas.Series):
                    data = data.to_frame()
                if isinstance(data2, pandas.Series):
                    data2 = data2.to_frame()
                data_r, data_c = data.shape
            elif idx >= other_cols:
                data = pandas.concat([part.get() for part in partitions[:, idx]], axis=0)
                data2 = pandas.DataFrame([])
                coord = (0, idx)
                if isinstance(data, pandas.Series):
                    data = data.to_frame()
                if isinstance(data2, pandas.Series):
                    data2 = data2.to_frame()
                data_r, data_c = data.shape
            else:
                data = pandas.concat([part.get() for part in partitions[:, idx]], axis=0)
                data2 = pandas.concat([part.get() for part in other_df_partitions[:, idx]], axis=0)
                coord = (0, idx)
                if isinstance(data, pandas.Series):
                    data = data.to_frame()
                if isinstance(data2, pandas.Series):
                    data2 = data2.to_frame()
                data_r, data_c = data.shape

            if idx >= num_cols:
                data = reduce_func(data2, data, orig_other_cols, orig_df_cols)
            else:
                data = reduce_func(data, data2, orig_df_cols, orig_other_cols)

            return Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)

        with concurrent.futures.ThreadPoolExecutor() as executor:
            output_parts = np.ndarray((1, max_cols), dtype=object)
            future_parts = {executor.submit(combine_partitions, j): j for j in range(max_cols)}
            for future in concurrent.futures.as_completed(future_parts):
                idx = future_parts[future]
                output_parts[0][idx] = future.result()

        return output_parts

    @classmethod
    def axis_partition(cls, partitions, axis):
        """Perform repartitioning along given axis

        Args:
            partitions: the input partitions
            axis: {0, 1}
                0 for column partitions, 1 for row partitions

        Return:
            output_partitions: a numpy array of partitions
        """
        num_rows, num_cols = partitions.shape
        is_series = partitions[0][0].container_type == pandas.Series

        def wrap_partitions(axis, idx):
            if axis == 0:
                data = pandas.concat([part.get() for part in partitions[:, idx]], axis=axis)
                coord = (0, idx)
            else:
                data = pandas.concat([part.get() for part in partitions[idx, :]], axis=axis)
                coord = (idx, 0)
            if is_series:
                data_r = len(data)
                return Partition.put(data=data, coord=coord, num_rows=data_r)
            data_r, data_c = data.shape
            return Partition.put(data=data, coord=coord, num_rows=data_r, num_cols=data_c)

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
            output_partitions = np.ndarray((len(applied_partitions), 1), dtype=object)
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_parts = {executor.submit(part.apply, func, internal_indices=indices[i]): j for i, j, part in
                                zip(indices, range(len(indices)), applied_partitions)}
                for future in concurrent.futures.as_completed(future_parts):
                    idx = future_parts[future]
                    output_partitions[idx] = future.result()
        else:
            output_partitions = np.ndarray((len(reminded_partitions), 1), dtype=object)
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_parts = {executor.submit(part.apply, func, internal_indices=indices[i]): i for i, part in
                                zip(indices, applied_partitions[list(indices)])}
                for future in concurrent.futures.as_completed(future_parts):
                    idx = future_parts[future]
                    output_partitions[idx] = future.result()
            ##fill up the output_partitions with the reminded_partitions
            for i in range(len(reminded_partitions)):
                if i not in indices:
                    output_partitions[i] = reminded_partitions[i]
        result = output_partitions if axis else output_partitions.T
        return result

    @classmethod
    def groupby_map(cls, partitions, axis, keys_partitions, map_func):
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
        keys_partitions = cls.axis_partition(keys_partitions, axis ^ 1)
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            if axis == 0:
                future_parts = {executor.submit(part.group_apply, map_func, key_parts[0]): part
                                for row_parts, key_parts in zip(partitions, keys_partitions) for part in row_parts}
            else:
                future_parts = {executor.submit(part.group_apply, map_func, key_parts[0]): part
                                for row_parts in partitions for part, key_parts in zip(row_parts, keys_partitions)}

            for future in concurrent.futures.as_completed(future_parts):
                input_part = future_parts[future]
                output_part = future.result()
                output_partitions[output_part.coord] = output_part
        return output_partitions

    @classmethod
    def to_csv_row(cls, a, i, row_parts, path_or_buf, **kwargs):
        '''
        create row_part from small parts and then call pandas.to_csv() on the row_part.
        '''

        if i > 0:
            kwargs["header"] = False
            kwargs["mode"] = 'a'
        mode = kwargs.get("mode", 'w')

        compression = None
        if kwargs["compression"] == 'gzip':
            compression = gzip
        elif kwargs["compression"] == 'bz2':
            compression = bz2
        elif kwargs["compression"] == 'xz':
            compression = lzma

        # create row_part
        row_parts_to_concat = [x.get() for x in row_parts if x is not None]
        if len(row_parts_to_concat) == 0:
            # no partition to concat (all are None), csv is just empty string. If path_or_buf is True, there is no point in writing empty string to file.
            return ""
        else:
            # concat partitions; axis=1 because we want to concat horizontally (since we want to make a big row_part from all partitions in the same row).
            concatted_row_parts = pandas.concat(row_parts_to_concat, axis=1)
        # call pandas's to_csv() on the row_part - output will be string
        csv_str = concatted_row_parts.to_csv(path_or_buf=None, **kwargs)
        if path_or_buf is None:
            # if path_or_buf is None, output has to be str, so return
            return csv_str
        else:
            # write to file; Array "a" is used to synchronize diff processes writing to the same file
            if i == 0:
                # this is first proc, so it has to write first
                if compression:
                    with compression.open(path_or_buf, mode) as f:
                        os.chmod(path_or_buf, stat.S_IWUSR | stat.S_IRUSR)
                        f.write(csv_str.encode(encoding='UTF-8'))
                else:
                    with open(path_or_buf, mode) as f:
                        os.chmod(path_or_buf, stat.S_IWUSR | stat.S_IRUSR)
                        f.write(csv_str)
            else:
                # for all procs with numbers > 0 (i.e., second proc onwards) have to wait until previous proc has already written to file
                while a[i - 1] is False:
                    pass
                # previous proc has written to file (bec a[i-1] is True), so now we can write
                if compression:
                    with compression.open(path_or_buf, mode) as f:
                        os.chmod(path_or_buf, stat.S_IWUSR | stat.S_IRUSR)
                        f.write(csv_str.encode(encoding='UTF-8'))
                else:
                    with open(path_or_buf, mode) as f:
                        os.chmod(path_or_buf, stat.S_IWUSR | stat.S_IRUSR)
                        f.write(csv_str)
            # proc is done writing, so indicate this to all procs after current proc.
            a[i] = True

    @classmethod
    def to_csv(cls, parts, path_or_buf, **kwargs):
        '''
        optimized version of pandas's to_csv()

        Uses multiprocessing

        Not supported:
        chunksize
        storage_options
        '''

        if path_or_buf is None:
            # return string
            csv_strs = [None for _ in range(len(parts))]
            a = None  # for syntactic reasons
            with concurrent.futures.ProcessPoolExecutor() as executor:
                future_parts = {}
                # num of procs will be same as number of row_partitions
                for i in range(len(parts)):
                    future_parts[executor.submit(cls.to_csv_row, a, i, parts[i], path_or_buf, **kwargs)] = i
                for future in concurrent.futures.as_completed(future_parts):
                    index = future_parts[future]
                    csv_strs[index] = future.result()  # get output; output will be string
                # join strings to get final csv_str
                csv_str = "".join([x for x in csv_strs])
                return csv_str
        else:
            if isinstance(path_or_buf, io.TextIOWrapper):
                path_or_buf = path_or_buf.name

            if isinstance(path_or_buf, (str, bytes, mmap.mmap)):
                # TODO: check mode, performance?
                mode = kwargs.get("mode", 'w')
                encoding = kwargs.get("encoding", "utf-8")
                errors = kwargs.get("errors", "strict")

                if is_binary_mode(path_or_buf, mode) and "b" not in mode:
                    mode += "b"
                try:
                    # Check whether the filename is to be opened in binary mode.
                    # Binary mode does not support 'encoding' and 'newline'.
                    if encoding and "b" not in mode:
                        with open(path_or_buf, mode, encoding=encoding, errors=errors, newline="") as f:
                            pass
                    else:
                        with open(path_or_buf, mode) as f:
                            pass
                except IOError:
                    print(f'Error: {path_or_buf} does not appear to exist.')

                if mode == 'r':
                    raise IOError(f'the file is not writable, please change the file mode')

                # since path_or_buf is not None, we have to write to file
                a = Array(c_bool,
                          len(parts))  # for synchronizing multiple processes writing to the same file. Proc 'i' only writes when Proc 'i-1' has finished writing (indicated by a[i-1] = True). 'a'[0..len(a)-1] will be False by default.
                processes = [None for _ in range(len(parts))]
                for i in range(len(parts)):
                    processes[i] = Process(target=cls.to_csv_row, args=(a, i, parts[i], path_or_buf), kwargs=kwargs)
                    processes[i].start()
                # wait for all procs to finish.
                for i in range(len(processes)):
                    processes[i].join()
                return None

            if not is_file_like(path_or_buf):
                raise ValueError(f"Invalid file path or buffer object type: {type(path_or_buf)}")

    @classmethod
    def squeeze(cls, partitions, axis=None):
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_parts = {executor.submit(part.squeeze, axis): part for row_parts in partitions for part in row_parts}
            for future in concurrent.futures.as_completed(future_parts):
                input_part = future_parts[future]
                output_part = future.result()
                output_partitions[output_part.coord] = output_part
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
            elif type(df) is list:
                row_len = len(df)
                col_len = None
            else:
                row_len, col_len = df.shape
            if row_len == 0:
                # If dataframe is empty, there is no need to repartition it
                return parts

            row_quot = row_len // row_size
            col_quot = col_len // col_size if not col_len == None else None
            if row_quot == 0 and (col_quot == 0 or col_quot is None):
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

            def slice_task(df, i, j, row_slice, col_slice, is_series=False):
                if is_series:
                    return Partition.put(df.iloc[row_slice].copy(), (i, j), container_type=pandas.Series)
                elif type(df) == list:
                    return Partition.put(df[row_slice].copy(), (i, j))
                elif col_slice is None:
                    return Partition.put(df.iloc[row_slice].copy(), (i, j))
                elif row_slice is None:
                    return Partition.put(df.iloc[:, col_slice].copy(), (i, j))
                else:
                    return Partition.put(df.iloc[row_slice, col_slice].copy(), (i, j))

            output_parts = np.ndarray((row_size, col_size), dtype=object)
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_parts = {}
                if is_series or col_quot == 0:
                    for rs, i in zip(row_slices, range(row_size)):
                        future_parts[executor.submit(slice_task, df, i, 0, rs, None, is_series)] = (i, 0)
                elif row_quot == 0:
                    for cs, j in zip(col_slices, range(col_size)):
                        future_parts[executor.submit(slice_task, df, 0, j, None, cs)] = (0, j)
                else:
                    for rs, i in zip(row_slices, range(row_size)):
                        for cs, j in zip(col_slices, range(col_size)):
                            future_parts[executor.submit(slice_task, df, i, j, rs, cs)] = (i, j)

                for future in concurrent.futures.as_completed(future_parts):
                    coord = future_parts[future]
                    output_parts[coord] = future.result()
            return output_parts
        else:
            cur_rp, cur_cp = parts.shape
            if cur_rp != row_size:
                parts = cls.axis_repartition(parts, axis=0, mblock_size=mblock_size, by_data=output_shape[0])
            if cur_cp != col_size:
                parts = cls.axis_repartition(parts, axis=1, mblock_size=mblock_size, by_data=output_shape[1])
            return parts

    @classmethod
    def axis_repartition(cls, parts, axis=0, mblock_size=32, by='size', by_data=None):
        def task(p_array, t_size, tid):
            t_res = np.ndarray(t_size, dtype=object)
            if axis == 0:
                for i, d in repart_range_dict.items():
                    segments = []
                    for m, s in d.items():
                        segments.append(p_array[m].data.iloc[s])
                    data = pandas.concat(segments, axis=axis)
                    t_res[i] = Partition(data, (i, tid), *data.shape)
            else:
                for j, d in repart_range_dict.items():
                    segments = []
                    for m, s in d.items():
                        segments.append(p_array[m].data.iloc[:, s])
                    data = pandas.concat(segments, axis=axis)
                    t_res[j] = Partition(data, (tid, j), *data.shape)
            return t_res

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
        with concurrent.futures.ThreadPoolExecutor() as executor:
            if axis == 0:
                future_parts = {executor.submit(task, parts[:, j], new_shape_row, j): j for j in range(new_shape_col)}
                for future in concurrent.futures.as_completed(future_parts):
                    idx = future_parts[future]
                    result[:, idx] = future.result()
            else:
                future_parts = {executor.submit(task, parts[i, :], new_shape_col, i): i for i in range(new_shape_row)}
                for future in concurrent.futures.as_completed(future_parts):
                    idx = future_parts[future]
                    result[idx, :] = future.result()
        return result

    @classmethod
    def set_index(cls, partitions, labels):
        def set_index_1d():
            if labels is None:
                sub_new_labels = pandas.RangeIndex(0)
            else:
                sub_new_labels = labels

            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_parts = {}
                for row_parts in partitions:
                    for part in row_parts:
                        future_parts[executor.submit(part.set_index, sub_new_labels)] = part
                for future in concurrent.futures.as_completed(future_parts):
                    continue  # loop through all futures make sure all parts have set their index

        def set_index_2d():
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_parts = {}
                start = 0
                for row_parts in partitions:
                    end = start + row_parts[0].num_rows
                    if labels is None:
                        sub_new_labels = pandas.RangeIndex(start, end)
                    else:
                        sub_new_labels = labels[start:end]
                    for part in row_parts:
                        future_parts[executor.submit(part.set_index, sub_new_labels)] = part
                    start = end
                for future in concurrent.futures.as_completed(future_parts):
                    continue  # loop through all futures make sure all parts have set their index

        set_index_1d() if partitions.shape[0] == 1 else set_index_2d()

    @classmethod
    def update(cls, partitions, new_partitions):
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_parts = {executor.submit(part.update, new_part): part
                            for row_parts, new_row_parts in zip(partitions, new_partitions) for part, new_part in
                            zip(row_parts, new_row_parts)}
            for future in concurrent.futures.as_completed(future_parts):
                continue

    @classmethod
    def flush(cls, partitions):
        return partitions
