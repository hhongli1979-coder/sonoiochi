import concurrent.futures
import numpy as np
import pandas
from functools import partial

from .ds_partition import DSPartition as Partition
from .partition_operators import SinglethreadOperator

import mindspore.pandas as mpd
if mpd.config.concurrency == "multiprocess":
    import mindspore.pandas.backend.eager.datasystem.remote_functions as rf
    from .datasystem.scheduler import Scheduler
elif mpd.config.concurrency == "plasma":
    import mindspore.pandas.backend.eager.plasma.plasma_remote_functions as rf
    from .plasma.plasma_scheduler import PlasmaScheduler as Scheduler
elif mpd.config.concurrency == "ray":
    import mindspore.pandas.backend.eager.ray.ray_remote_functions as rf
    from .ray.ray_scheduler import RayScheduler as Scheduler
elif mpd.config.concurrency == "yr":
    import mindspore.pandas.backend.eager.yuanrong.yr_remote_functions as rf
    from .yuanrong.yr_scheduler import YrScheduler as Scheduler


class MultiprocessOperator(SinglethreadOperator):
    @classmethod
    def append_func_queue(cls, partitions, func):
        func_id = Scheduler.put(func)
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        for row_parts in partitions:
            for part in row_parts:
                output_part = part.append_func(func_id)
                output_partitions[output_part.coord] = output_part
        return output_partitions

    @classmethod
    def apply_func_queue(cls, partitions, pass_coord=False, **kwargs):
        # return immediately if there is no work to do
        if not partitions[0,0].func_queue:
            return partitions
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        input_futures = {}
        for row_parts in partitions:
            for part in row_parts:
                if part.func_queue:
                    input_futures[part.data_id] = part
                else:
                    output_partitions[part.coord] = part

        pending_ids = list(input_futures.keys())
        while len(pending_ids) > 0:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if fid in input_futures:
                    output_part = input_futures[fid].apply_queue(pass_coord, **kwargs)
                    output_partitions[output_part.coord] = output_part
        return output_partitions

    @classmethod
    def map(cls, partitions, map_func, fuse=False, pass_coord=False, **kwargs):
        partitions = cls.append_func_queue(partitions, map_func)
        if not fuse:
            partitions = cls.apply_func_queue(partitions, pass_coord, **kwargs)
        return partitions

    @classmethod
    def injective_map(cls, partitions, cond_partitions, other, inj_func, is_scalar):
        inj_func_id = Scheduler.put(inj_func)
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        if cond_partitions is None:
            input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}
            pending_ids = list(input_futures.keys())
            while pending_ids:
                ready_ids, pending_ids = Scheduler.wait(pending_ids)
                for fid in ready_ids:
                    if fid in input_futures:
                        part = input_futures[fid]
                        if is_scalar:
                            # Use case: partitions = df or series, other = scalar
                            output_part = part.apply(inj_func_id, other)
                        elif partitions.shape == other.shape:
                            # Use case: partitions = df or series, other = same data type
                            coord = part.coord
                            output_part = part.apply(inj_func_id, other[coord].data_id)
                        elif partitions.shape[0] == other.shape[0] and len(other.shape) > 1 and other.shape[1] == 1:
                            # Use case: partitions = df, other = series
                            # Broadcasts series across columns of dataframe
                            coord = (part.coord[1], 0)
                            output_part = part.apply(inj_func_id, other[coord].data_id)
                        else:
                            raise ValueError("There are too many partitions or the partitions are misaligned.")
                        output_partitions[output_part.coord] = output_part
            return output_partitions

        if cond_partitions.shape [1] ==1 and partitions.shape[1] > 0:
            # When series pass same cond_partitions to each column partition of partitions
            is_broadcast = True
        else:
            is_broadcast = False
        input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}
        pending_ids = list(input_futures.keys())
        while pending_ids:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if fid in input_futures:
                    part = input_futures[fid]
                    if is_broadcast:
                        coord = (part.coord[0], 0)
                    else:
                        coord = part.coord
                    if is_scalar:
                        output_part = part.apply(inj_func_id, cond_partitions[coord].data_id, other)
                    else:
                        output_part = part.apply(inj_func_id, cond_partitions[coord].data_id, other[coord].data_id)
                    output_partitions[output_part.coord] = output_part
        return output_partitions

    # TODO: Should repartition to multiple axis partition so that concat and reduction is distributed
    @classmethod
    def reduce(cls, partitions, reduce_func, axis=0, concat_axis=None):
        partitions = cls.apply_func_queue(partitions)

        if concat_axis is None:
            concat_axis = axis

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
                if fid in input_futures:
                    coord = input_futures[fid].coord
                    pending_ids_mask[coord] = 1
                    if axis == 0:
                        idx = coord[1]
                        # start reduction as soon as whole column of partitions are ready
                        if pending_ids_mask[:, idx].all():
                            axis_id_list = [part.data_id for part in partitions[:, idx]]
                            future_id, meta_data_id = Scheduler.remote(rf._remote_map_axis, axis_id_list,
                                                                       reduce_func_id, axis, concat_axis)
                            output_part = Partition(future_id, meta_data_id, coord=(0, idx))
                            output_partitions[output_part.coord] = output_part
                    elif axis == 1:
                        idx = coord[0]
                        if pending_ids_mask[idx, :].all():
                            axis_id_list = [part.data_id for part in partitions[idx, :]]
                            future_id, meta_data_id = Scheduler.remote(rf._remote_map_axis, axis_id_list,
                                                                       reduce_func_id, axis, concat_axis)
                            output_part = Partition(future_id, meta_data_id, coord=(idx, 0))
                            output_partitions[output_part.coord] = output_part

        return output_partitions

    @classmethod
    def combine_reduce(cls, partitions, other_df_partitions, orig_df_cols, orig_other_cols, reduce_func):
        def merge_rows(parts):
            num_cols = parts.shape[1]
            return cls.repartition(parts, (1, num_cols), 0)

        def combine_cols(cols, other_cols, _other):
            return reduce_func(cols, other_cols, orig_df_cols, orig_other_cols)

        cols = merge_rows(partitions)
        other_cols = merge_rows(other_df_partitions)

        return cls.injective_map(cols, other_cols, None, combine_cols, is_scalar=True)

    @classmethod
    def repartition(cls, parts, output_shape, mblock_size):
        """Perform repartition on partitions.

        Args:
            parts (np.ndarray): numpy array of Partition objects.
            output_shape (tuple(int, int)): the expected output partition shape.
            mblock_size (int): the minimum block size.

        Returns:
            result (np.ndarray): numpy array of Partition objects.
        """
        row_size, col_size = output_shape
        if parts.shape == (1, 1):
            input_part = parts[0, 0]
            pending_ids = [input_part.data_id]
            while pending_ids:
                ready_ids, pending_ids = Scheduler.wait(pending_ids)
            is_series = input_part.container_type is pandas.Series
            if is_series:
                row_len = input_part.num_rows
                col_len = None
            else:
                row_len = input_part.num_rows
                col_len = input_part.num_cols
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
                    row_slices = [slice(start, start + part_row_size) for start in [i * part_row_size for i in range(row_size)]]
                else:
                    row_slices = [slice(start, start + part_row_size) for start in [i * part_row_size for i in range(row_size-1)]]
                    row_slices.append(slice(part_row_size*(row_size-1), part_row_size*(row_size-1)+last_part_row_size))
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
                    col_slices = [slice(start, start + part_col_size) for start in [j * part_col_size for j in range(col_size)]]
                else:
                    col_slices = [slice(start, start + part_col_size) for start in [j * part_col_size for j in range(col_size-1)]]
                    col_slices.append(slice(part_col_size*(col_size-1), part_col_size*(col_size-1)+last_part_col_size))
            else:
                col_size = mblock_size
                col_slices = [slice(0, col_len)]

            if row_size == 1 and col_size == 1:
                #No need to repartition if output size will be the same
                return parts

            if input_part.container_type == list:
                ## round robin selection instead of getting a block to prevent skiew issues... order doesn't matter in rdd
                row_slices = [slice(i, row_len, row_size) for i in range(row_size)]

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

            df = input_part.get()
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
            '''
            output_partitions = np.ndarray((row_size, col_size), dtype=object)
            if is_series:
                for rs, i in zip(row_slices, range(row_size)):
                    future_id, meta_data_id = Scheduler.remote(rf._remote_mask, input_part.data_id, rs, None)
                    output_part = Partition(future_id, meta_data_id, coord=(i, 0))
                    output_partitions[output_part.coord] = output_part
            else:
                for rs, i in zip(row_slices, range(row_size)):
                    for cs, j in zip(col_slices, range(col_size)):
                        future_id, meta_data_id = Scheduler.remote(rf._remote_mask, input_part.data_id, rs, cs)
                        output_part = Partition(future_id, meta_data_id, coord=(i, j))
                        output_partitions[output_part.coord] = output_part
            return output_partitions
            '''
        else:
            cur_rp, cur_cp = parts.shape
            if cur_rp != row_size:
                parts = cls.axis_repartition(parts, axis=0, mblock_size=mblock_size, by_data=output_shape[0])
            if cur_cp != col_size:
                parts = cls.axis_repartition(parts, axis=1, mblock_size=mblock_size, by_data=output_shape[1])
            return parts

    @classmethod
    def axis_repartition(cls, partitions, axis=0, mblock_size=32, by='size', by_data=None):
        repart_range_dict, axis_size = cls.get_axis_repart_range(partitions, axis, mblock_size, by=by, by_data=by_data)
        if axis == 0:
            new_shape_row = axis_size
            new_shape_col = partitions.shape[1]
        else:
            new_shape_row = partitions.shape[0]
            new_shape_col = axis_size
        output_partitions = np.ndarray((new_shape_row, new_shape_col), dtype=object)
        input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}
        pending_ids_mask = np.zeros(partitions.shape)
        pending_ids = list(input_futures.keys())
        while len(pending_ids) > 0:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if fid in input_futures:
                    coord = input_futures[fid].coord
                    pending_ids_mask[coord] = 1
                    if axis == 0:
                        idx = coord[1]
                        # start concat as soon as whole column of partitions are ready
                        # TODO: start concat as soon as a segment is ready
                        if pending_ids_mask[:, idx].all():
                            for output_row, input_row_ranges in repart_range_dict.items():
                                input_rows = list(input_row_ranges.keys())
                                segment_id_list = [part.data_id for part in partitions[input_rows, idx]]
                                future_id, meta_data_id = Scheduler.remote(rf._remote_concat_segments, segment_id_list, axis, input_row_ranges)
                                output_part = Partition(future_id, meta_data_id, coord=(output_row, idx))
                                output_partitions[output_part.coord] = output_part
                    elif axis == 1:
                        idx = coord[0]
                        if pending_ids_mask[idx, :].all():
                            for output_col, input_col_ranges in repart_range_dict.items():
                                input_cols = list(input_col_ranges.keys())
                                segment_id_list = [part.data_id for part in partitions[idx, input_cols]]
                                future_id, meta_data_id = Scheduler.remote(rf._remote_concat_segments, segment_id_list, axis, input_col_ranges)
                                output_part = Partition(future_id, meta_data_id, coord=(idx, output_col))
                                output_partitions[output_part.coord] = output_part
        return output_partitions

    @classmethod
    def axis_partition(cls, partitions, axis):
        # similar to reduce, except no apply_func
        partitions = cls.apply_func_queue(partitions)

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
                if fid in input_futures:
                    coord = input_futures[fid].coord
                    pending_ids_mask[coord] = 1
                    if axis == 0:
                        idx = coord[1]
                        # start concat as soon as whole column of partitions are ready
                        if pending_ids_mask[:, idx].all():
                            axis_id_list = [part.data_id for part in partitions[:, idx]]
                            future_id, meta_data_id = Scheduler.remote(rf._remote_concat_axis, axis_id_list, axis)
                            output_part = Partition(future_id, meta_data_id, coord=(0, idx))
                            output_partitions[output_part.coord] = output_part
                    elif axis == 1:
                        idx = coord[0]
                        if pending_ids_mask[idx, :].all():
                            axis_id_list = [part.data_id for part in partitions[idx, :]]
                            future_id, meta_data_id = Scheduler.remote(rf._remote_concat_axis, axis_id_list, axis)
                            output_part = Partition(future_id, meta_data_id, coord=(idx, 0))
                            output_partitions[output_part.coord] = output_part

        return output_partitions

    @classmethod
    def mask(cls, partitions, rows_index, columns_index, rows_partition_index_dict, columns_partition_index_dict, is_series=False):
        partitions = cls.apply_func_queue(partitions)

        num_rows, num_cols = partitions.shape
        if rows_index is not None:
            num_rows = len(rows_partition_index_dict)

        if columns_index is not None:
            num_cols = len(columns_partition_index_dict)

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
                if fid in input_futures:
                    coord = input_futures[fid].coord
                    row_internal_indices = rows_partition_index_dict[coord[0]]
                    col_internal_indices = columns_partition_index_dict[coord[1]]
                    output_part = input_futures[fid].mask(row_internal_indices, col_internal_indices, is_series)
                    output_part.coord = row_id_mapping.get(output_part.coord[0]), col_id_mapping.get(output_part.coord[1])
                    output_partitions[output_part.coord] = output_part

        return output_partitions

    @classmethod
    def groupby_map(cls, partitions, axis, keys_partitions, map_func):
        partitions = cls.apply_func_queue(partitions)

        map_func_id = Scheduler.put(map_func)

        # TODO: stream down finished axis_partition instead of waiting for all axis_partitions
        keys_partitions = cls.axis_partition(keys_partitions, axis ^ 1)
        keys_futures = {part.data_id: part for row_parts in keys_partitions for part in row_parts}

        output_partitions = np.ndarray(partitions.shape, dtype=object)
        input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}

        input_pending_mask = np.zeros(partitions.shape)
        key_pending_mask = np.zeros(keys_partitions.shape)
        pending_ids = list(input_futures.keys()) + list(keys_futures.keys())
        while len(pending_ids) > 0:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if fid in input_futures or fid in keys_futures:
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

    @classmethod
    def set_index(cls, partitions, labels):
        partitions = cls.apply_func_queue(partitions)

        def set_index_1d():
            if labels is None:
                sub_labels = pandas.RangeIndex()
            else:
                sub_labels = labels

            input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}
            pending_ids = list(input_futures.keys())
            while len(pending_ids) > 0:
                ready_ids, pending_ids = Scheduler.wait(pending_ids)
                for fid in ready_ids:
                    if fid in input_futures:
                        input_futures[fid].set_index(sub_labels)

        def set_index_2d():
            sub_labels = []
            start = 0
            for row_parts in partitions:
                end = start + row_parts[0].num_rows
                if labels is None:
                    sub_labels.append(pandas.RangeIndex(start, end))
                else:
                    sub_labels.append(labels[start:end])
                start = end

            input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}
            pending_ids = list(input_futures.keys())
            while len(pending_ids) > 0:
                ready_ids, pending_ids = Scheduler.wait(pending_ids)
                for fid in ready_ids:
                    if fid in input_futures:
                        input_row, _ = input_futures[fid].coord
                        input_futures[fid].set_index(sub_labels[input_row])

        set_index_1d() if partitions.shape[0] == 1 else set_index_2d()

    @classmethod
    def squeeze(cls, partitions, axis):
        partitions = cls.apply_func_queue(partitions)
        output_partitions = np.ndarray(partitions.shape, dtype=object)
        input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}

        pending_ids = list(input_futures.keys())
        while len(pending_ids) > 0:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if fid in input_futures:
                    output_part = input_futures[fid].squeeze(axis)
                    output_partitions[output_part.coord] = output_part

        return output_partitions

    @classmethod
    def to_pandas(cls, partitions, force_series=False):
        partitions = cls.apply_func_queue(partitions)
        if partitions.shape[1] == 1:
            output_df = pandas.concat([row_part[0].get() for row_part in partitions])
        elif (isinstance(partitions[0,0].get(), pandas.Series) or force_series) and partitions.shape[0] == 1:
            output_df = pandas.concat([col_part.get() for col_part in partitions[0]])
        else:
            row_dfs = [pandas.concat([part.get() for part in row_parts], axis=1) for row_parts in partitions]
            output_df = pandas.concat(row_dfs)
        if force_series and isinstance(output_df, pandas.DataFrame):
            output_df = output_df.squeeze()
            if not isinstance(output_df, pandas.Series):
                return pandas.Series(output_df)
        return output_df

    @classmethod
    def to_numpy(cls, partitions, dtype, copy, na_value):
        # if know container type, can add to_numpy to function queue and then apply all to improve performance
        if partitions[0,0].container_type is None:
            # if not sure what the container type is, apply all functions first to get the type
            # TODO: can remove this case by creating to_numpy() in function factory
            partitions = cls.apply_func_queue(partitions)
            if partitions[0,0].container_type is pandas.Series:
                return np.block([part.get().to_numpy(dtype, copy, na_value) for part in partitions[:, 0]])
            else:
                return np.block([[part.get().to_numpy(dtype, copy, na_value) for part in row_parts] for row_parts in partitions])
        elif partitions[0,0].container_type is pandas.Series:
            to_numpy_partial = partial(pandas.Series.to_numpy, dtype=dtype, copy=copy, na_value=na_value)
            partitions = cls.append_func_queue(partitions, to_numpy_partial)
            partitions = cls.apply_func_queue(partitions)
            return np.block([part.get() for part in partitions[:, 0]])
        else:
            to_numpy_partial = partial(pandas.DataFrame.to_numpy, dtype=dtype, copy=copy, na_value=na_value)
            partitions = cls.append_func_queue(partitions, to_numpy_partial)
            partitions = cls.apply_func_queue(partitions)
            return np.block([[part.get() for part in row_parts] for row_parts in partitions])

    @classmethod
    def update(cls, partitions, new_partitions):
        for rowpart, newrowpart in zip(partitions, new_partitions):
            for part, new_part in zip(rowpart, newrowpart):
                part.update(new_part)

    @classmethod
    def flush(cls, partitions):
        partitions = cls.apply_func_queue(partitions)

        input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}
        pending_ids = list(input_futures.keys())
        while len(pending_ids) > 0:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
        return partitions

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

        func_id = Scheduler.put(func)
        if not keep_reminding:
            output_partitions = np.ndarray((len(applied_partitions), 1), dtype=object)
            input_futures = {part.data_id: (part, j, indices[i]) for i, j, part in zip(indices, range(len(indices)), applied_partitions)}
        else:
            output_partitions = np.ndarray((len(reminded_partitions), 1), dtype=object)
            input_futures = {part.data_id: (part, i, indices[i]) for i, part in zip(indices, applied_partitions[list(indices)])}

        pending_ids = list(input_futures.keys())
        while len(pending_ids) > 0:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if fid in input_futures:
                    input_part, input_part_id, input_internal_indices = input_futures[fid][0], input_futures[fid][1], input_futures[fid][2]
                    output_part = input_part.apply(func_id, internal_indices=input_internal_indices)
                    output_partitions[input_part_id] = output_part

        if keep_reminding:
            ##fill up the output_partitions with the reminded_partitions
            for i in range(len(reminded_partitions)):
                if i not in indices:
                    output_partitions[i] = reminded_partitions[i]
        result = output_partitions if axis else output_partitions.T
        return result

    @classmethod
    def reduceByKey(cls, partitions, keyby_func, reduce_func):
        partitions = cls.apply_func_queue(partitions)

        keyby_func_id = Scheduler.put(keyby_func)
        reduce_func_id = Scheduler.put(reduce_func)
        op_actors = Scheduler.get_op_actors()
        num_actors = len(op_actors)
        rr_actor_idx = 0
        input_futures = {part.data_id: part for row_parts in partitions for part in row_parts}
        pending_ids = list(input_futures.keys())
        shuffle_pending_ids = []
        while pending_ids:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if mpd.config.concurrency == "yr":
                    shuffle_fid = op_actors[rr_actor_idx].shuffle.invoke(fid, keyby_func_id)
                else:
                    shuffle_fid = op_actors[rr_actor_idx].shuffle.remote(fid, keyby_func_id)
                shuffle_pending_ids.append(shuffle_fid)
                rr_actor_idx += 1
                if rr_actor_idx >= num_actors:
                    rr_actor_idx = 0

        while shuffle_pending_ids:
            ready_ids, shuffle_pending_ids = Scheduler.wait(shuffle_pending_ids)

        output_partitions = np.ndarray((num_actors, 1), dtype=object)
        for i in range(num_actors):
            if mpd.config.concurrency == "yr":
                future_id = op_actors[i].keyed_apply.invoke(reduce_func_id)
                output_part = Partition(future_id, future_id, coord=(i, 0))
            else:
                future_id, meta_data_id = op_actors[i].keyed_apply.remote(reduce_func_id)
                output_part = Partition(future_id, meta_data_id, coord=(i, 0))
            output_partitions[output_part.coord] = output_part
        return output_partitions

    @classmethod
    def remove_empty_rows(cls, partitions):
        partitions = cls.apply_func_queue(partitions)
        del_list = []
        for i, row_part in enumerate(partitions):
            if row_part[0].num_rows == 0:
                del_list.append(i)
        output_partitions = np.delete(partitions, del_list, axis=0)

        input_futures = {part.data_id: (part, i, j) for i, row_parts in enumerate(output_partitions)
            for j, part in enumerate(row_parts)}
        pending_ids = list(input_futures.keys())
        while len(pending_ids) > 0:
            ready_ids, pending_ids = Scheduler.wait(pending_ids)
            for fid in ready_ids:
                if fid in input_futures:
                    input_part, input_row_id, input_col_id = input_futures[fid][0], input_futures[fid][1], input_futures[fid][2]
                    input_part.coord = (input_row_id, input_col_id)

        return output_partitions
