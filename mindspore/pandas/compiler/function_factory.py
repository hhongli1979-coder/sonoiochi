import mindspore.pandas as mpd


class FunctionFactory:
    ff_: None
    if mpd.config.functions == "pandas":
        import mindspore.pandas.compiler.pandas_factory as pf
        ff_ = pf
    else:
        print("function factory type not implemented")

    @classmethod
    def sum_count(cls, axis=0, skipna=True, numeric_only=False, **kwargs):
        return cls.ff_.SumCount(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    @classmethod
    def count(cls, axis=0, numeric_only=False, **kwargs):
        return cls.ff_.Count(axis=axis, numeric_only=numeric_only, **kwargs)

    @classmethod
    def reduce_mean(cls, axis=0, skipna=True, numeric_only=False, **kwargs):
        return cls.ff_.ReduceMean(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    @classmethod
    def groupby_map(cls, method_name, **kwargs):
        return cls.ff_.GroupbyMap(method_name, **kwargs)

    @classmethod
    def rolling_map(cls, method_name, **kwargs):
        return cls.ff_.RollingMap(method_name, **kwargs)

    @classmethod
    def groupby_reduce(cls, method_name, by_names, **kwargs):
        return cls.ff_.GroupbyReduce(method_name, by_names, **kwargs)

    @classmethod
    def fill_na(cls, **kwargs):
        return cls.ff_.Fillna(**kwargs)

    @classmethod
    def isna(cls, **kwargs):
        return cls.ff_.isna(**kwargs)

    @classmethod
    def dtypes(cls, **kwargs):
        return cls.ff_.dtypes(**kwargs)

    @classmethod
    def dtypes_post(cls, **kwargs):
        return cls.ff_.dtypes_post(**kwargs)

    @classmethod
    def isin(cls, **kwargs):
        return cls.ff_.isin(**kwargs)

    @classmethod
    def dropna(cls, axis, how, thresh, subset, inplace):
        return cls.ff_.Dropna(axis, how, thresh, subset, inplace)

    @classmethod
    def sum(cls, axis=0, skipna=True, numeric_only=False, **kwargs):
        return cls.ff_.Sum(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)


    @classmethod
    def basic_sum(cls, **kwargs):
        return cls.ff_.BasicSum(**kwargs)


    @classmethod
    def reduce_sum(cls, axis=0, skipna=True, numeric_only=False, min_count=0, **kwargs):
        return cls.ff_.ReduceSum(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)

    @classmethod
    def sum_reduce(cls, axis=0, skipna=True, numeric_only=False, min_count=0, **kwargs):
        return cls.ff_.ReduceSum(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)

    @classmethod
    def mean(cls, axis=None, skipna=True, numeric_only=None, **kwargs):
        return cls.ff_.Mean(axis=axis, skipna=skipna,  numeric_only=numeric_only, **kwargs)

    @classmethod
    def std(cls, axis=None, skipna=True, level=None, ddof=1, numeric_only=None, **kwargs):
        return cls.ff_.Std(axis=axis, skipna=skipna, level=level, ddof=ddof, numeric_only=numeric_only, **kwargs)

    @classmethod
    def rename(cls, mapper=None, *, index=None, columns=None, axis=None, copy=True, inplace=False, level=None,
               errors='ignore'):
        return cls.ff_.Rename(mapper=mapper, index=index, columns=columns, axis=axis, copy=copy, inplace=inplace,
                              level=level, errors=errors)

    @classmethod
    def merge(cls, other, **kwargs):
        return cls.ff_.Merge(other, **kwargs)

    @classmethod
    def combine(cls, func, fill_value=None, overwrite=True, **kwargs):
        return cls.ff_.Combine(func=func,
                               fill_value=fill_value,
                               overwrite=overwrite,
                               **kwargs)

    @classmethod
    def series_comparison(cls, func, level, fill_value, axis, *args, **kwargs):
        return cls.ff_.SeriesComparison(func=func, level=level, fill_value=fill_value, axis=axis, *args, **kwargs)

    @classmethod
    def df_comparison(cls, func, level, axis, *args, **kwargs):
        return cls.ff_.DataFrameComparison(func=func, level=level, axis=axis, *args, **kwargs)

    @classmethod
    def cumsum(cls, axis=0, skipna=True, *args, **kwargs):
        return cls.ff_.CumSum(axis=axis, skipna=skipna, *args, **kwargs)

    @classmethod
    def cummin(cls, axis=0, skipna=True, *args, **kwargs):
        return cls.ff_.CumMin(axis=axis, skipna=skipna, *args, **kwargs)

    @classmethod
    def cummax(cls, axis=0, skipna=True, *args, **kwargs):
        return cls.ff_.CumMax(axis=axis, skipna=skipna, *args, **kwargs)

    @classmethod
    def cumprod(cls, axis=0, skipna=True, *args, **kwargs):
        return cls.ff_.CumProd(axis=axis, skipna=skipna, *args, **kwargs)

    @classmethod
    def apply(cls, **kwargs):
        return cls.ff_.Apply(**kwargs)

    @classmethod
    def all(cls, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        return cls.ff_.All(axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

    @classmethod
    def any(cls, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        return cls.ff_.Any(axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

    @classmethod
    def max(cls, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        return cls.ff_.Max(axis=axis, skipna=skipna, level=level, numeric_only=numeric_only, **kwargs)

    @classmethod
    def min(cls, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        return cls.ff_.Min(axis=axis, skipna=skipna, level=level, numeric_only=numeric_only, **kwargs)

    @classmethod
    def math_op(cls, op, axis='columns', level=None, fill_value=None):
        return cls.ff_.MathOp(op=op, axis=axis, level=level, fill_value=fill_value)

    @classmethod
    def insert(cls, **kwargs):
        return cls.ff_.Insert(**kwargs)

    @classmethod
    def rank(cls, **kwargs):
        return cls.ff_.Rank(**kwargs)

    @classmethod
    def to_datetime(cls, **kwargs):
        return cls.ff_.ToDateTime(**kwargs)

    @classmethod
    def reindex(cls, **kwargs):
        return cls.ff_.Reindex(**kwargs)

    @classmethod
    def applymap(cls, **kwargs):
        return cls.ff_.ApplyMap(**kwargs)

    @classmethod
    def transpose(cls, **kwargs):
        return cls.ff_.Transpose(**kwargs)

    @classmethod
    def astype(cls, **kwargs):
        return cls.ff_.AsType(**kwargs)

    @classmethod
    def setitem_part_func(cls, axis, value, **kwargs):
        return cls.ff_.SetItemPartition(axis=axis, value=value, **kwargs)

    @classmethod
    def duplicated(cls, **kwargs):
        return cls.ff_.Duplicated(**kwargs)

    @classmethod
    def where(cls, **kwargs):
        return cls.ff_.Where(**kwargs)

    @classmethod
    def mask(cls, **kwargs):
        return cls.ff_.Mask(**kwargs)

    @classmethod
    def median(cls, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        return cls.ff_.Median(axis, skipna, level, numeric_only, **kwargs)

    @classmethod
    def replace(cls, **kwargs):
        return cls.ff_.Replace(**kwargs)

    @classmethod
    def to_list(cls):
        return cls.ff_.to_list()

    @classmethod
    def set_item(cls, columns, value=None, axis=None):
        return cls.ff_.SetItem(columns, value, axis)

    @classmethod
    def set_item_element(cls, method_name, *args, **kwargs):
        return cls.ff_.SetItemElement(method_name, *args, **kwargs)

    @classmethod
    def get_item(cls, **kwargs):
        return cls.ff_.GetItem(**kwargs)

    @classmethod
    def invert(cls):
        return cls.ff_.Invert()

    @classmethod
    def concat(cls):
        return cls.ff_.Concat()

    @classmethod
    def reset_index(cls):
        return cls.ff_.ResetIndex()

    @classmethod
    def task_chain(cls, graph, **kwargs):
        return cls.ff_.task_chain(graph, **kwargs)

    @classmethod
    def csv_iterator(cls, file_path, chunksize, **kwargs):
        return cls.ff_.CSVIterator(file_path, chunksize, **kwargs)

    @classmethod
    def keyby(cls, key_field):
        return cls.ff_.KeyBy(key_field)

    @classmethod
    def to_csv(cls, filepath, chunksize, **kwargs):
        return cls.ff_.ToCSV(filepath, chunksize, **kwargs)

    @classmethod
    def noop(cls, **kwargs):
        return cls.ff_.noop(**kwargs)

    @classmethod
    def drop(cls, **kwargs):
        return cls.ff_.drop(**kwargs)