import pandas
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
    def __init__(self, keyby_fn, dest_executors):
        self.keyby_fn = keyby_fn
        self.dest_executors = dest_executors
        self.dest_executors.sort(key=self.sort_by_exid)
        self.num_dests = len(dest_executors)

    def sort_by_exid(self, dest):
        return dest[0]

    def key_to_dest(self, key):
        if isinstance(key, str):
            hashed_key = int.from_bytes(hashlib.new("md5", key.encode()).digest(), 'big') % self.num_dests
        elif isinstance(key, int):
            hashed_key = key % self.num_dests
        else:
            print('hashing key type', type(key), 'not supported')
            hashed_key = 1
        return self.dest_executors[hashed_key]

    def __call__(self, data):
        #print('keyby input', data)
        keyed_data = self.keyby_fn(data)
        #print('keyby keyed_data', keyed_data)
        for key, value in keyed_data:
            dest_id, dest = self.key_to_dest(key)
            #print(' dest=', dest, 'key= ', key, ' value=', value)
            kdata = KeyedData(key, value)
            dest.put.remote(kdata)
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
