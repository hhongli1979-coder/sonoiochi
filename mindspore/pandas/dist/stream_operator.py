import pandas
import concurrent.futures
import numpy as np
import mindspore.pandas as mpd



class MapOp:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, data):
        #print('MapOp input', data)
        output = self.fn(data)
        #print('MapOp output', output)
        return output


class ReduceOp:
    def __init__(self, fn):
        self.fn = fn
        self.reduced_data = None

    def __call__(self, data):
        #print('ReduceOp input', data)
        #print('ReduceOp reduced_data', self.reduced_data)
        if self.reduced_data is None:
            self.reduced_data = data
        else:
            #self.reduced_data = self.fn(self.reduced_data, data)
            
            if isinstance(self.reduced_data, list):
                self.reduced_data = [self.reduced_data, data]
            elif isinstance(self.reduced_data, tuple):
                self.reduced_data = [self.reduced_data, data]
            else: ##pandas
                self.reduced_data = pandas.concat([self.reduced_data, data])
            self.reduced_data = self.fn(self.reduced_data)
            
        #print('ReduceOp output', self.reduced_data)
        return self.reduced_data

class ReduceMathOp:
    def __init__(self, fn):
        self.fn = fn
        self.reduced_data = None

    def __call__(self, data):
        if self.reduced_data is None:
            self.reduced_data = data
        else:
            self.reduced_data = self.fn(self.reduced_data, data)
        return self.reduced_data


class SourceOp:
    def __init__(self, fn, is_row=True):
        self.fn = fn
        self.is_row = is_row

    def __iter__(self):
        return self

    def __next__(self):
        data = next(self.fn)
        if isinstance(data, pandas.DataFrame) or isinstance(data, pandas.Series):
            return data
        ##send as a partition
        if self.is_row:
            return [data]
        return data

class KeyedData:
    def __init__(self, key, value):
        self.key = key
        self.value = value


class KeyByOp:
    def __init__(self, keyby_fn, dest_list, local_executor=None):
        self.keyby_fn = keyby_fn
        self.dest_list = dest_list
        self.dest_list.sort(key=self.sort_by_chain_id)
        self.num_dests = len(dest_list)
        self.local_executor = local_executor

    def sort_by_chain_id(self, dest):
        return dest.chain_id

    def key_to_dest(self, key):
        if isinstance(key, str):
            hashed_key = int.from_bytes(hashlib.new("md5", key.encode()).digest(), 'big') % self.num_dests
        elif isinstance(key, int):
            hashed_key = key % self.num_dests
        else:
            print('hashing key type', type(key), 'not supported')
            hashed_key = 1
        return self.dest_list[hashed_key]

    def __call__(self, data):
        keyed_data = self.keyby_fn(data)
        for key, value in keyed_data:
            kdata = KeyedData(key, value)
            dest = self.key_to_dest(key)
            #print('keyby from', self.local_executor.exid,' dest',dest)
            if self.local_executor is not None and dest.executor_id == self.local_executor.exid:
                self.local_executor.op_chains[dest.chain_id].put(kdata)
            else:
                dest.executor_handle.put.remote(dest.chain_id, kdata)
        return None

class KeyReduceOp:
    def __init__(self, fn):
        self.fn = fn
        self.reduced_data_map = {}

    def __call__(self, data):
        key = data.key
        value = data.value
        #print('KeyReduceOp input key=', key, ' value=',value)
        #print('KeyReduceOp reduced_data_map', self.reduced_data_map)
        if key in self.reduced_data_map:
            reduced_value = self.reduced_data_map[key]
            reduced_value = self.fn(reduced_value, value)
        else:
            reduced_value = value
        self.reduced_data_map[key] = reduced_value
        #print('KeyReduceOp output', self.reduced_data_map)
        return self.reduced_data_map

class SourceRepOp:
    def __init__(self, fn, colocation):
        self.fn = fn
        self.colocation = colocation
        self.partition_shape = mpd.config.partition_shape
        self.mblock_size = mpd.config.mblock_size

    def __iter__(self):
        return self

    def __next__(self):
        data = next(self.fn)
        df = data
        if isinstance(data, pandas.DataFrame) or isinstance(data, pandas.Series):
            output_df = self.get_slice(data)
            return output_df
        return [data]

    def get_slice(self, df):
        row_size, col_size = self.partition_shape
        mblock_size = self.mblock_size
        
        is_series = isinstance(df, pandas.Series)
        if is_series:
            row_len = len(df.index)
            col_len = None
        else:
            row_len = len(df.index)
            col_len = len(df.columns)
        if row_len == 0:
            # If dataframe is empty, there is no need to repartition it
            return df

        row_quot = row_len // row_size
        col_quot = col_len // col_size if not col_len == None else None
        if row_quot == 0 and (col_quot == 0 or col_quot is None):
            # small dataframe, there is no need to repartition it
            return df

        if row_quot != 0:
            row_remain = row_len % row_size
            row_block_size = row_quot

            last_row_block_size = row_quot if row_remain == 0 else row_quot + row_remain
            part_row_size = max(row_block_size, mblock_size)
            last_part_row_size = max(last_row_block_size, mblock_size)
            if part_row_size < mblock_size:
                row_size = row_len // part_row_size if row_len % part_row_size == 0 else row_len // part_row_size + 1
                # row_slices = [slice(start, start + part_row_size) for start in [i * part_row_size for i in range(row_size)]]
                row_slices = [list(range(start, start + part_row_size)) for start in [i * part_row_size for i in range(row_size)]]
            else:
                # row_slices = [slice(start, start + part_row_size) for start in [i * part_row_size for i in range(row_size-1)]]
                row_slices = [list(range(start, start + part_row_size)) for start in [i * part_row_size for i in range(row_size-1)]]
                # row_slices.append(slice(part_row_size*(row_size-1), part_row_size*(row_size-1)+last_part_row_size))
                row_slices.append(list(range(part_row_size*(row_size-1), part_row_size*(row_size-1)+last_part_row_size)))
        else:
            row_size = mblock_size
            # row_slices = [slice(0, row_len)]
            row_slices = [list(range(0, row_len))]

        if col_quot is not None and col_quot != 0:
            col_remain = col_len % col_size
            col_block_size = col_quot
            last_col_block_size = col_quot if col_remain == 0 else col_quot + col_remain
            part_col_size = max(col_block_size, mblock_size)
            last_part_col_size = max(last_col_block_size, mblock_size)
            if part_col_size < mblock_size:
                col_size = col_len // part_col_size if col_len % part_col_size == 0 else col_len // part_col_size + 1
                # col_slices = [slice(start, start + part_col_size) for start in [j * part_col_size for j in range(col_size)]]
                col_slices = [list(range(start, start + part_col_size)) for start in [j * part_col_size for j in range(col_size)]]
            else:
                col_slices = [list(range(start, start + part_col_size)) for start in [j * part_col_size for j in range(col_size-1)]]
                # col_slices = [slice(start, start + part_col_size) for start in [j * part_col_size for j in range(col_size-1)]]
                # col_slices.append(slice(part_col_size*(col_size-1), part_col_size*(col_size-1)+last_part_col_size))
                col_slices.append(list(range(part_col_size*(col_size-1), part_col_size*(col_size-1)+last_part_col_size)))
        else:
            col_size = mblock_size
            col_slices = [list(range(0, col_len))]
            # col_slices = [slice(0, col_len)]

        if row_size == 1 and col_size == 1:
            #No need to repartition if output size will be the same
            return df

        # add the constraints based on colocation
        # first convert the labels to indices
        # TODO: check for integer case
        location_index = []
        for constraint in self.colocation:
            if constraint:
                for col in constraint:
                    if col in df.columns:
                        index = df.columns.get_loc(col)
                        location_index.append(index)
        
        # check the column indices and make a dict to swap the columns later
        swap = {}
        num = -1
        if location_index:
            for i in range(len(col_slices)):
                part = col_slices[i]
                if location_index[0] in part:
                    # we look for overlaps of the constraints with one of the column slices
                    overlap = list(set(part) & set(location_index))
                    part_ = [x for x in part if x not in overlap]
                    location_ = [x for x in location_index if x not in overlap]
                    for index in location_:
                        if part_:
                            val = part_.pop()
                            swap[index] = val
                            swap[val] = index
                        else:
                            col_slices[i].append(num)
                            swap[index] = num
                            swap[num] = index
                            num = num - 1
                    break

            # swap the columns
            new_col_slices = []
            for j in col_slices:
                part = []
                for i in j:
                    col = swap.get(i, i)
                    if col >= 0:
                        part.append(col)
                new_col_slices.append(part)
            col_slices = new_col_slices
                


        def slice_task(df, i, j, row_slice, col_slice, is_series=False):
                if is_series:
                    raise NotImplementedError
                elif type(df) == list:
                    raise NotImplementedError
                    # return Partition.put(data=df[row_slice].copy(), coord=(i, j))
                elif row_slice is None:
                    return df.iloc[:, col_slice].copy()
        output_parts = np.ndarray((col_size), dtype=object)
        with concurrent.futures.ThreadPoolExecutor() as executor:
                future_parts = {}
                for cs, j in zip(col_slices, range(col_size)):
                    future_parts[executor.submit(slice_task, df, 0, j, None, cs)] = j
             
                for future in concurrent.futures.as_completed(future_parts):
                    coord = future_parts[future]
                    output_parts[coord] = future.result()

        return output_parts

class SetItemOp:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, data):
        if data[0] is None:
            return data[1]
        df = self.fn(data[1], data[0])
        return df

class AuxOp:
    def __init__(self):
        pass
    def __call__(self, data):
        return data
