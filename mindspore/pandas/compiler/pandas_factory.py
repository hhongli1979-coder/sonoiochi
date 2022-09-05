import pandas
import numpy as np
from pandas.core.dtypes.missing import isna as missing_type_isna
from pandas.core.dtypes.cast import (
    find_common_type,
    maybe_downcast_to_dtype,
)


class SumCount:
    def __init__(self, axis=0, skipna=True, numeric_only=False, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.numeric_only = numeric_only

    def __call__(self, df):
        result = pandas.DataFrame(
            {
                "sum": df.sum(axis=self.axis, skipna=self.skipna, numeric_only=self.numeric_only),
                "count": df.count(axis=self.axis, numeric_only=self.numeric_only),
            }
        )
        result = result if self.axis else result.T
        return result


class isna:
    def __init__(self, **kwargs):
        pass

    def __call__(self, df):
        return pandas.DataFrame(df.isna())


def dtypes():
    return (lambda df: df.dtypes)


def dtypes_post():
    def out_fn(df):
        out_df = pandas.DataFrame()
        ls_len = None

        for col in df:
            ser = df[col].value_counts()
            ls = []
            for t in ser.index:
                temp_ser = pandas.Series(0).astype(t)
                ls.append(temp_ser)
            ls_len = max(ls_len, len(ls)) if ls_len else len(ls)
            if len(ls) != ls_len:
                ls += [ls[0]] * (ls_len - len(ls))
            out_df[col] = pandas.Series(pandas.concat(ls))

        return out_df.dtypes
    return lambda df: out_fn(df)

    # def out_fn(df):
    #     cols = []
    #     out_df = pandas.DataFrame()
    #     ls_len = len(df.loc[[df.index[0]]])
    #     for i in df.index:
    #         if i in cols:
    #             break
    #         else:
    #             cols.append(i)
    #             ser = df.loc[[i]].value_counts()    # ser.index gives dtypes of df.loc[[i]]
    #             ls = []
    #             for t in ser.index:
    #                 temp_ser = pandas.Series(0).astype(t)
    #                 ls.append(temp_ser)
    #             if (ls_len is not len(ls)):
    #                 ls += [ls[0]] * (ls_len - len(ls))
    #             temp_df = pandas.DataFrame(np.array(ls), columns=[i])
    #             out_df = pandas.concat([out_df, temp_df], axis=1)
    #     return out_df.dtypes
    # return (lambda df: out_fn(df))


class isin:
    def __init__(self, **kwargs):
        self.values = kwargs["values"]

    def __call__(self, df):
        return pandas.DataFrame(df.isin(values=self.values))


class Dropna:
    def __init__(self, axis, how, thresh, subset, inplace):
        self.axis = axis
        self.how = how
        self.thresh = thresh
        self.subset = subset
        self.inplace = inplace

    def __call__(self, df):
        df = df.dropna(axis=self.axis, how=self.how, thresh=self.thresh,
                       subset=self.subset, inplace=self.inplace)
        return df


class ReduceMean:
    def __init__(self, axis=0, skipna=True, numeric_only=False, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.numeric_only = numeric_only

    def __call__(self, df):
        if self.axis:
            sum_val = df["sum"]
            count_val = df["count"]
        else:
            sum_val = df.loc["sum"]
            count_val = df.loc["count"]

        if not isinstance(sum_val, pandas.Series):
            sum_val = sum_val.sum(axis=self.axis, skipna=self.skipna)
            count_val = count_val.sum(axis=self.axis)
        return sum_val / count_val


class RollingMap:
    def __init__(self, method_name, **kwargs):
        self.method_name = method_name
        self.kwargs = kwargs

    def __call__(self, df, window=None, min_periods=None, center=False,
                 win_type=None, on=None, axis=0, closed=None, method="single"):
        result = getattr(df.rolling(window=window, min_periods=min_periods,
                         center=center, win_type=win_type, axis=axis), self.method_name)(**self.kwargs)
        return pandas.DataFrame(result)


class GroupbyMap:
    def __init__(self, method_name, **kwargs):
        self.method_name = method_name
        self.kwargs = kwargs

    def __call__(self, df, by):
        if isinstance(by, pandas.DataFrame):
            by_cols = list(by.columns)
            if len(by_cols) == 1:
                by = by[by_cols[0]]  # converting single column DataFrame by to Series
            else:
                df = pandas.concat([df] + [by[[b for b in by_cols if b not in df]]], axis=1)
                by = list(by.columns)
        result = getattr(df.groupby(by), self.method_name)(**self.kwargs)
        return pandas.DataFrame(result)


class GroupbyReduce:
    def __init__(self, method_name, by_names, **kwargs):
        self.method_name = method_name
        self.by_names = by_names
        self.kwargs = kwargs

    def __call__(self, df):
        output_index_names = df.index.names
        output_df = getattr(df.groupby(df.index), self.method_name)(**self.kwargs)
        if len(output_index_names) == 1:
            return pandas.DataFrame(output_df)
        else:
            output_df_index = pandas.MultiIndex.from_tuples(output_df.index, name=output_index_names)
            output = pandas.DataFrame(output_df, index=output_df_index)
            output = output.reorder_levels(self.by_names).sort_index()
            return output


class Fillna:
    def __init__(self, **kwargs):
        self.value = kwargs.pop("value")
        self.kwargs = kwargs
        self.is_series = kwargs.pop("is_series", False)

    def __call__(self, df):
        if self.is_series:
            res = df.fillna(value=self.value.to_frame(name='__unsqueeze_series__'), **self.kwargs)
        else:
            res = df.fillna(value=self.value, **self.kwargs)
        if self.kwargs['inplace']:
            return df
        else:
            return res


class Sum:
    def __init__(self, axis=0, skipna=True, numeric_only=False, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.numeric_only = numeric_only

    def __call__(self, df):
        result = pandas.DataFrame(
            {
                "sum": df.sum(axis=self.axis, skipna=self.skipna, numeric_only=self.numeric_only)
            }
        )
        result = result if self.axis else result.T
        return result


class Count:
    def __init__(self, axis=0, numeric_only=False, **kwargs):
        self.axis = axis
        self.numeric_only = numeric_only

    def __call__(self, df):
        result = pandas.DataFrame(
            {
                "count": df.count(axis=self.axis, numeric_only=self.numeric_only)
            }
        )
        result = result if self.axis else result.T
        return result


class BasicSum:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df):
        result = df.sum(**self.kwargs)
        return result


class ReduceSum:
    def __init__(self, axis=0, skipna=True, numeric_only=False, min_count=0, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.numeric_only = numeric_only
        self.min_count = min_count

    def __call__(self, df):
        sum_val = df["sum"] if self.axis else df.loc["sum"]
        if not isinstance(sum_val, pandas.Series):
            sum_val = sum_val.sum(axis=self.axis, skipna=self.skipna)
        if self.min_count > 0:
            count_val = df["count"] if self.axis else df.loc["count"]
            if not isinstance(count_val, pandas.Series):
                count_val = count_val.sum(axis=self.axis)
            sum_val = sum_val.where(count_val >= self.min_count)
        return sum_val


class Mean:
    def __init__(self, axis=0, skipna=True, numeric_only=None, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.numeric_only = numeric_only

    def __call__(self, df):
        result = pandas.DataFrame(
            {
                "mean": df.mean(axis=self.axis, skipna=self.skipna, numeric_only=self.numeric_only)
            }
        )
        result = result if self.axis else result.T
        return result


class Std:
    def __init__(self, axis=0, skipna=True, level=None, ddof=1, numeric_only=None, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.level = level
        self.ddof = ddof
        self.numeric_only = numeric_only
        self.is_series = kwargs.pop('is_series')
        self.kwargs = kwargs

    def __call__(self, df):
        result = pandas.DataFrame.std(df, axis=self.axis, skipna=self.skipna, level=self.level,
                                      ddof=self.ddof, numeric_only=self.numeric_only, **self.kwargs)
        if self.is_series is True:
            if self.level is None:
                return result.squeeze()
            else:
                return result.squeeze(1)
        return result


class Rename:
    def __init__(self, mapper=None, *, index=None, columns=None, axis=None, copy=True, inplace=False, level=None,
                 errors='ignore'):
        self.mapper = mapper
        self.index = index
        self.columns = columns
        self.axis = axis
        self.copy = copy
        self.inplace = inplace
        self.level = level
        self.errors = errors

    def __call__(self, df):
        return pandas.DataFrame.rename(df, mapper=self.mapper, index=self.index, columns=self.columns, axis=self.axis,
                                         copy=self.copy,
                                         inplace=self.inplace, level=self.level, errors=self.errors)


class Merge:
    def __init__(self, other, **kwargs):
        self.kwargs = kwargs
        self.how = kwargs.get('how')
        self.other = other.backend_frame.to_pandas()

    def __call__(self, df):
        if self.how in ['inner', 'left']:
            return pandas.merge(left=df, right=self.other, **self.kwargs)
        elif self.how == 'right':
            return pandas.merge(left=self.other, right=df, **self.kwargs)


class CumSum:
    def __init__(self, axis=0, skipna=True, *args, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.args = args
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame.cumsum(df, axis=self.axis, skipna=self.skipna, *self.args, **self.kwargs)


class All:
    def __init__(self, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        self.axis = axis
        self.bool_only = bool_only
        self.skipna = skipna
        self.level = level
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame.all(df,
                                    axis=self.axis,
                                    bool_only=self.bool_only,
                                    skipna=self.skipna,
                                    level=self.level,
                                    **self.kwargs)


class Any:
    def __init__(self, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        self.axis = axis
        self.bool_only = bool_only
        self.skipna = skipna
        self.level = level
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame.any(df,
                                    axis=self.axis,
                                    bool_only=self.bool_only,
                                    skipna=self.skipna,
                                    level=self.level,
                                    **self.kwargs)


class Max:
    def __init__(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.level = level
        self.numeric_only = numeric_only
        self.kwargs = kwargs

    def __call__(self, df):
        result = pandas.DataFrame(
            {
                "max": df.max(axis=self.axis, skipna=self.skipna, level=self.level, numeric_only=self.numeric_only)
            }
        )
        result = result if self.axis else result.T
        return result


class Min:
    def __init__(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.level = level
        self.numeric_only = numeric_only
        self.kwargs = kwargs

    def __call__(self, df):
        result = pandas.DataFrame(
            {
                "min": df.min(axis=self.axis, skipna=self.skipna, level=self.level, numeric_only=self.numeric_only)
            }
        )
        result = result if self.axis else result.T
        return result


class MathOp:
    def __init__(self, op, axis='columns', level=None, fill_value=None):
        self.axis = axis
        self.level = level
        self.fill_value = fill_value
        if op == 'add':
            self.func = pandas.DataFrame.add
            self.series_func = pandas.Series.add
        elif op == 'sub':
            self.func = pandas.DataFrame.sub
            self.series_func = pandas.Series.sub
        elif op == 'mul':
            self.func = pandas.DataFrame.mul
            self.series_func = pandas.Series.mul
        elif op == 'div':
            self.func = pandas.DataFrame.div
            self.series_func = pandas.Series.div
        elif op == 'truediv':
            self.func = pandas.DataFrame.truediv
            self.series_func = pandas.Series.truediv
        elif op == 'floordiv':
            self.func = pandas.DataFrame.floordiv
            self.series_func = pandas.Series.floordiv
        elif op == 'mod':
            self.func = pandas.DataFrame.mod
            self.series_func = pandas.Series.mod
        elif op == 'pow':
            self.func = pandas.DataFrame.pow
            self.series_func = pandas.Series.pow

    def __call__(self, df, other):
        if isinstance(df, pandas.Series):
            return self.series_func(df, other, fill_value=self.fill_value)
        return self.func(df, other, axis=self.axis, level=self.level, fill_value=self.fill_value)


class SeriesComparison:
    def __init__(self, func, level, fill_value, axis, *args, **kwargs):
        if func == 'eq':
            self.func = np.equal
        elif func == 'le':
            self.func = np.less_equal
        elif func == 'lt':
            self.func = np.less
        elif func == 'ge':
            self.func = np.greater_equal
        elif func == 'gt':
            self.func = np.greater
        elif func == 'ne':
            self.func = np.not_equal

        self.level = level
        self.fill_value = fill_value
        self.axis = axis
        self.args = args
        self.kwargs = kwargs

    def __call__(self, series, other):
        return self.func(series, other)


class DataFrameComparison:
    def __init__(self, func, level, axis, *args, **kwargs):
        if func == 'eq':
            self.func = np.equal
        elif func == 'le':
            self.func = np.less_equal
        elif func == 'lt':
            self.func = np.less
        elif func == 'ge':
            self.func = np.greater_equal
        elif func == 'gt':
            self.func = np.greater
        elif func == 'ne':
            self.func = np.not_equal

        self.level = level
        self.axis = axis
        self.args = args
        self.kwargs = kwargs
        self.series_other = kwargs.get('series_other')

    def __call__(self, df, other):
        if self.series_other:
            other = other.squeeze(1)
        return self.func(df, other)


class Combine:
    def __init__(self, func, fill_value=None, overwrite=True, **kwargs):
        self.func = func
        self.fill_value = fill_value
        self.overwrite = overwrite
        self.kwargs = kwargs

    def __call__(self, df, other, orig_df_cols, orig_other_cols):
        '''
        Custom Combine call based on Pandas API's Combine

        Removes redundant calls such as align and union from the Pandas version
        '''

        # df is a populated DataFrame while other may be empty
        if other.empty:
            return df.copy()

        # Due to earlier align and repartitioning, df will contain itself and other's columns
        new_columns = df.columns
        do_fill = self.fill_value is not None

        result = {}
        for col in new_columns:
            series = df[col]
            otherSeries = other[col]

            this_dtype = series.dtype
            other_dtype = otherSeries.dtype

            this_mask = missing_type_isna(series)
            other_mask = missing_type_isna(otherSeries)

            if not self.overwrite and other_mask.all():
                result[col] = df[col].copy()
                continue

            if do_fill:
                series = series.copy()
                otherSeries = otherSeries.copy()
                series[this_mask] = self.fill_value
                otherSeries[other_mask] = self.fill_value

            if col not in orig_df_cols:
                new_dtype = other_dtype
                try:
                    series = series.astype(new_dtype, copy=False)
                except ValueError:
                    pass
            else:
                new_dtype = find_common_type([this_dtype, other_dtype])
                series = series.astype(new_dtype, copy=False)
                otherSeries = otherSeries.astype(new_dtype, copy=False)

            arr = self.func(series, otherSeries)

            if isinstance(new_dtype, np.dtype):
                arr = maybe_downcast_to_dtype(arr, new_dtype)

            result[col] = arr

        return pandas.DataFrame.from_dict(result)


class CumMin:
    def __init__(self, axis=0, skipna=True, *args, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.args = args
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame.cummin(df, axis=self.axis, skipna=self.skipna, *self.args, **self.kwargs)


class CumMax:
    def __init__(self, axis=0, skipna=True, *args, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.args = args
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame.cummax(df, axis=self.axis, skipna=self.skipna, *self.args, **self.kwargs)


class CumProd:
    def __init__(self, axis=0, skipna=True, *args, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.args = args
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame.cumprod(df, axis=self.axis, skipna=self.skipna, *self.args, **self.kwargs)


class Apply:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.convert_dtype = kwargs.pop('convert_dtype', None)
        self.apply_to_series = True if self.convert_dtype is not None else False
        # rename argument fn to func
        fn = self.kwargs.pop('fn', None)
        if fn is not None:
            self.func = fn

    def __call__(self, df):
        if self.apply_to_series:
            return df.squeeze(axis=1).apply(self.func, convert_dtype=self.convert_dtype, **self.kwargs)
        else:
            return df.apply(self.func, **self.kwargs)


class Insert:
    def __init__(self, **kwargs):
        self.loc = kwargs.get('loc')
        self.column = kwargs.get('column')
        self.value = kwargs.get('value')
        self.allow_duplicates = kwargs.get('allow_duplicates')

    def __call__(self, df):
        return df.insert(loc=self.loc,
                         column=self.column,
                         value=self.value,
                         allow_duplicates=self.allow_duplicates)


class Rank:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame(df.rank(**self.kwargs))


class ToDateTime:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.to_datetime(df.squeeze(axis=1), **self.kwargs)


class Reindex:
    def __init__(self, **kwargs):
        self.labels = kwargs.pop('labels')
        self.axis = kwargs.pop('axis')
        self.kwargs = kwargs

    def __call__(self, df):
        return pandas.DataFrame(df.reindex(labels=self.labels, axis=self.axis, **self.kwargs))


class ApplyMap:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        # rename argument fn to func
        fn = self.kwargs.pop('fn', None)
        if fn is not None:
            self.kwargs['func'] = fn

    def __call__(self, df):
        return df.applymap(**self.kwargs)


class Transpose:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df):
        return df.transpose(**self.kwargs)


class AsType:
    def __init__(self, **kwargs):
        self.dtype = kwargs.get('dtype')
        self.copy = kwargs.get('copy')
        self.errors = kwargs.get('errors')

    def __call__(self, df):
        if isinstance(self.dtype, dict):
            return df.astype({k: v for k, v in self.dtype.items() if k in df}, self.copy, self.errors)
        else:
            return df.astype(self.dtype, self.copy, self.errors)


class SetItemPartition:
    def __init__(self, axis, value, **kwargs):
        self.axis = axis
        self.value = value
        self.kwargs = kwargs

    def __call__(self, df, internal_indices=[]):
        df = df.copy()
        if len(internal_indices) == 1:
            if self.axis == 0:
                df[df.columns[internal_indices[0]]] = self.value
            else:
                df.iloc[internal_indices[0]] = self.value
        else:
            if self.axis == 0:
                df[df.columns[internal_indices]] = self.value
            else:
                df.iloc[internal_indices] = self.value
        return df


class Duplicated:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df):
        return df.duplicated(**self.kwargs)


class Where:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df, cond, other):
        return df.where(cond=cond, other=other, **self.kwargs)


class Mask:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df, cond, other):
        return df.mask(cond=cond, other=other, **self.kwargs)


class Median:
    def __init__(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        self.axis = axis
        self.skipna = skipna
        self.level = level
        self.numeric_only = numeric_only
        self.kwargs = kwargs

    def __call__(self, df):
        result = pandas.DataFrame(
            {
                "median": df.median(axis=self.axis, skipna=self.skipna, level=self.level, numeric_only=self.numeric_only)
            }
        )
        result = result if self.axis else result.T
        return result


class Replace:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, data):
        return data.replace(**self.kwargs)


def to_list():
    return (lambda df: df.values.tolist())


class SetItem:
    def __init__(self, columns, val=None, axis=None):
        self.val = val
        self.columns = columns
        if isinstance(columns, list):
            self.columns = columns[0]
            print("Warning Setitem expects only one column, not list")

    def __call__(self, df, other=None, const=None):
        df = df.copy()
        if other is None:
            other = self.val
        if isinstance(other, pandas.DataFrame):
            other = other.squeeze(1)
        if self.columns in df.columns:
            df[self.columns] = other
        
        return df


class SetItemElement:
    def __init__(self, method_name, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.method_name = method_name

    def __call__(self, df, is_seires=False):
        df = pandas.concat([df])
        if not is_seires:
            getattr(df, self.method_name)[self.args[1], self.args[0]] = self.args[2]
        else:
            key = self.kwargs['key']
            value = self.kwargs['value']
            df['__unsqueeze_series__'][key] = value
        return df


class GetItem:
    def __init__(self, **kwargs):
        self.is_scalar = kwargs.get('is_scalar', False)
        self.kwargs = kwargs

    def __call__(self, df, key=None, other=None):   
        if key is None:
            if 'column' in self.kwargs:
                key = [self.kwargs['column']]
            elif 'columns' in self.kwargs:
                key = self.kwargs['columns']
                
        if self.is_scalar:
            key = key.squeeze(1)
        
        cols_ = df.columns.intersection(key)
        if len(cols_) > 0:
            return df[cols_]
        else:
            return None

class Invert:
    def __init__(self, **kwargs):
        pass

    def __call__(self, df):
        return df.__invert__()


class Concat:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, data, axis=0):
        return pandas.concat(data, axis)


class ResetIndex:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, df, **kwargs):
        df = df.reset_index(**kwargs)
        return df

def _task_chain_helper(graph, multi_input, df_list):
    import mindspore.pandas.dist.local_executor as ex
    executor = ex.Executor(graph, multi_input)
    return executor.run(df_list) 

def task_chain(graph,  multi_input=False, **kwargs):
    ##todo... tbd if it is better to create executor once or create inside the function... 
    if multi_input:
        return (lambda df_input_list, df2: _task_chain_helper(graph, multi_input, [df_input_list, df2]))
    else:
        return (lambda df_input_list: _task_chain_helper(graph, multi_input, [df_input_list]))


class CSVIterator:
    def __init__(self, file_path, chunksize, **kwargs):
        self.reader = None
        self.file_path = file_path
        self.chunksize = chunksize

    def __iter__(self):
        return self

    def __next__(self):
        if self.reader is None:
            self.reader = pandas.read_csv(self.file_path, chunksize=self.chunksize)
        chunk = self.reader.get_chunk()
        return chunk


class KeyBy:
    def __init__(self, key_field):
        self.key_field = key_field

    def __call__(self, data):
        #return a list of (group key, grouped df)
        result = []
        gb = data.groupby(self.key_field)
        for key, df in gb:
            output = (key, df.set_index(self.key_field))
            result.append(output)
        return result

import time
class ToCSV:
    def __init__(self, filepath, chunksize, **kwargs):
        self.timestemp_in_name = kwargs.get('timestamp_in_name', False)
        self.filepath = filepath
        self.chunksize = chunksize
        self.kwargs = kwargs
        self.buffer_df = None

    def __call__(self, data):
        if isinstance(data, dict):
            for key, df in data.items():
                if self.buffer_df is None:
                    self.buffer_df = df
                else:
                    self.buffer_df = self.buffer_df.append(df)

            #TODO: How to write the last chunk?
            if len(self.buffer_df) > self.chunksize:
                self.buffer_df.to_csv(self.filepath, mode='a')
                self.buffer_df = None
            return
        t = time.time()
        filename = self.filepath + str(t) 
        data.to_csv(filename)
        return pandas.DataFrame([filename])

def noop():
    return (lambda x: x)

