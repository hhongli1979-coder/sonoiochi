import pandas
import inspect
import numpy as np
from pandas._libs.lib import no_default
from mindspore.pandas.backend.base_frame import BaseFrame
from mindspore.pandas.backend.eager import EagerFrame
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc


class DataFrame(object):
    def __init__(self, backend_frame=None):
        if backend_frame is None:
            self.backend_frame = BaseFrame.create()
        else:
            self.backend_frame = backend_frame

    @property
    def index(self):
        return self.backend_frame.index_from_partitions()

    @property
    def columns(self):
        return self.backend_frame.columns_from_partitions()


    def mean(self, axis=None, skipna=None, level=None, numeric_only=None, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if skipna is None:
            skipna = True

        if level is not None:
            raise NotImplementedError("mindspore.DataFrame.mean() does not support multiindex yet")

        if numeric_only is None:
            numeric_only = True

        output_dataframe = qc.mean(self, axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)
        return output_dataframe


    def fillna(self,
               value=None,
               method=None,
               axis=None,
               inplace=False,
               limit=None,
               downcast=None):
        output_dataframe = qc.fillna(
            input_dataframe=self,
            squeeze_self=False,
            squeeze_value=False,
            value=value,
            method=method,
            axis=axis,
            inplace=inplace,
            limit=limit,
            downcast=downcast,
        )
        return output_dataframe

    def __repr__(self):
        #print partitions for debugging
        for row_parts in self.backend_frame.partitions:
            for part in row_parts:
                print("partition data type: ", type(part.data))
                print('coord = ', part.coord)
                print(part.data)
                print('frame type = ', type(part.data))
                print("index = ", part.index)
                print("columns = ", part.columns)
        return self.backend_frame.to_pandas().__repr__()

    def apply(self, func, axis=0, raw=False, result_type=None, args=(), **kwargs):
        axis = self._get_axis_number(axis)
        if result_type not in [None, "reduce", "broadcast", "expand"]:
            raise ValueError(
                "invalid value for result_type, must be one of {None, 'reduce', 'broadcast', 'expand'}"
            )

        # TODO: See if we can get the arguments dictionary work
        if isinstance(func, str) and hasattr(self, func):
            df_method = getattr(self, func)
            params = inspect.signature(df_method).parameters
            if "axis" in params.keys():
                result = df_method(axis=axis, **kwargs)
            else:
                result = df_method(**kwargs)
            return result
        else:
            validated_func = self._validate_and_get_func(func)
            wrapped_func = self._wrap_apply_func(
                func=validated_func,
                axis=axis,
                raw=raw,
                result_type=result_type,
                args=args,
                **kwargs
            )
            result = self.backend_frame.apply_on_axis(wrapped_func, axis=axis)

            if isinstance(result, pandas.Series):
                return result

            return DataFrame(result)

    # print result for debugging
    def show(self):
        print(self.backend_frame.to_pandas())

    def _get_axis_number(self, axis):
        return pandas.DataFrame._get_axis_number(axis)

    def _validate_and_get_func(self, func):
        """Validate func type and get function reference if a string is given"""
        if isinstance(func, str):
            return self._validate_string_func(func)

        elif isinstance(func, list):
            return self._validate_list_func(func)

        elif isinstance(func, dict):
            raise NotImplementedError(f"dict type is not supported")

        elif callable(func):
            return func

        else:
            raise TypeError(f"function type {type(func)} not supported")

    def _validate_string_func(self, func):
        # Try get function by name from pandas.DataFrame
        f = getattr(pandas.DataFrame, func, None)
        if f is not None:
            return f

        # Try get function by name from numpy
        f = getattr(np, func, None)
        if f is not None:
            return f

        # Unknown function name
        raise AttributeError(f"{func} is not a valid function for {type(self)} object")

    def _validate_list_func(self, func):
        for i, fn in enumerate(func):
            if isinstance(fn, str):
                func[i] = self._validate_string_func(fn)
            elif not callable(fn):
                raise TypeError(f"function type {type(fn)} not supported, should be a str or callable object")
        return func

    def to_numpy(self):
        return self.backend_frame.to_numpy()

    def to_csv(self, 
               path_or_buf=None, 
               sep=',', 
               na_rep='', 
               float_format=None, 
               columns=None, 
               header=True, 
               index=True, 
               index_label=None, 
               mode='w', 
               encoding=None, 
               compression='infer', 
               quoting=None, 
               quotechar='"', 
               line_terminator=None, 
               chunksize=None, 
               date_format=None, 
               doublequote=True, 
               escapechar=None, 
               decimal='.', 
               errors='strict', 
               storage_options=None):
        
        if chunksize is not None:
            raise NotImplementedError("mindspore.EagerFrame.to_csv() does not implement chunksize yet")
        if storage_options is not None:
            raise NotImplementedError("mindspore.EagerFrame.to_csv() does not implement storage_options yet")
        
        return self.backend_frame.to_csv(path_or_buf=path_or_buf, sep=sep, na_rep=na_rep, float_format=float_format, columns=columns, header=header, index=index, index_label=index_label, mode=mode, encoding=encoding, compression=compression, quoting=quoting, quotechar=quotechar, line_terminator=line_terminator, chunksize=chunksize, date_format=date_format, doublequote=doublequote, escapechar=escapechar, decimal=decimal, errors=errors, storage_options=storage_options)

    def __array__(self):
        return self.to_numpy()

    def __array_wrap__(self, result, context=None):
        return qc.from_numpy(result)

    def groupby(
        self,
        by=None,
        axis=0,
        level=None,
        as_index=True,
        sort=True,
        group_keys=True,
        squeeze: bool = no_default,
        observed=False,
        dropna=True,
    ):
        from .groupby import DataFrameGroupBy

        if squeeze is not no_default:
            warnings.warn(
                (
                    "The `squeeze` parameter is deprecated and "
                    "will be removed in a future version."
                ),
                FutureWarning,
                stacklevel=2,
            )
        else:
            squeeze = False

        if level is None and by is None:
            raise TypeError("You have to supply one of 'by' and 'level'")

        axis = self._get_axis_number(axis)

        # error: Argument "squeeze" to "DataFrameGroupBy" has incompatible type
        # "Union[bool, NoDefault]"; expected "bool"
        return DataFrameGroupBy(
            obj=self,
            by=by,
            axis=axis,
            level=level,
            as_index=as_index,
            sort=sort,
            group_keys=group_keys,
            squeeze=squeeze,
            observed=observed,
            dropna=dropna,
        )


    def sum(self, axis=None, skipna=None, level=None, numeric_only=None, min_count=0, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if skipna is None:
            skipna = True

        if level is not None:
            raise NotImplementedError("mindspore.DataFrame.sum() does not support multiindex yet")

        if numeric_only is None:
            numeric_only = True

        output_dataframe = qc.sum(self, axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)
        return output_dataframe

    def drop(self,
             labels=None,
             axis=0,
             index=None,
             columns=None,
             level=None,
             inplace=False,
             errors="raise"):
        if level is not None:
            raise TypeError("You have to supply one of by and level")

        if labels is not None:
            if index is not None or columns is not None:
                raise ValueError("Cannot specify both labels and index/columns")
            axis = pandas.DataFrame()._get_axis_name(axis)
            axes = {axis: labels}
        elif index is not None or columns is not None:
            axes, _ = pandas.DataFrame()._construct_axes_from_arguments(
                (index, columns), {}
            )
        else:
            raise ValueError(
                "Need to specify at least one of 'labels', 'index', or 'columns'"
            )

        if "index" not in axes:
            axes["index"] = None
        if axes["index"] is not None:
            if not isinstance(axes["index"], list):
                axes["index"] = [axes["index"]]
            if errors == "raise":
                non_existant = [obj for obj in axes["index"] if obj not in self.index]
                if len(non_existant):
                    raise ValueError(
                        "labels {} not contained in axis".format(non_existant)
                    )
                else:
                    axes["index"] = [obj for obj in axes["index"] if obj in self.index]
                    if not len(axes["index"]):
                        axes["index"] = None

        if "columns" not in axes:
            axes["columns"] = None
        if axes["columns"] is not None:
            if not isinstance(axes["columns"], list):
                axes["columns"] = [axes["columns"]]
            if errors == "raise":
                non_existant = [obj for obj in axes["columns"] if obj not in self.columns]
                if len(non_existant):
                    raise ValueError(
                        "labels {} not contained in axis".format(non_existant)
                    )
            else:
                axes["columns"] = [obj for obj in axes["columns"] if obj in self.columns]
                if not len(axes["columns"]):
                    axes["columns"] = None

        masked_dataframe = qc.drop(self, index=axes["index"], columns=axes["columns"])
        return masked_dataframe

    def _wrap_apply_func(self, func, axis, raw, result_type, args, **kwargs):
        def wrapper(df):
            return df.apply(func, axis=axis, raw=raw, result_type=result_type, args=args, **kwargs)
        return wrapper