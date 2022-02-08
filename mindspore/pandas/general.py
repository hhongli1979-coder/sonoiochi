import pandas
from mindspore.pandas.dataframe import DataFrame
from mindspore.pandas.series import Series
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc


def to_datetime(
        arg,
        errors="raise",
        dayfirst=False,
        yearfirst=False,
        utc=None,
        format=None,
        exact=True,
        unit=None,
        infer_datetime_format=False,
        origin="unix",
        cache=True,
):
    if not isinstance(arg, (DataFrame, Series)):
        return pandas.to_datetime(
            arg,
            errors=errors,
            dayfirst=dayfirst,
            yearfirst=yearfirst,
            utc=utc,
            format=format,
            exact=exact,
            unit=unit,
            infer_datetime_format=infer_datetime_format,
            origin=origin,
            cache=cache,
        )
    output_dataframe = qc.to_datetime(arg,
                                      errors=errors,
                                      dayfirst=dayfirst,
                                      yearfirst=yearfirst,
                                      utc=utc,
                                      format=format,
                                      exact=exact,
                                      unit=unit,
                                      infer_datetime_format=infer_datetime_format,
                                      origin=origin,
                                      cache=cache)
    return output_dataframe

def date_range(start=None,
               end=None,
               periods=None,
               freq=None,
               tz=None,
               normalize: bool = False,
               name=None,
               closed=None,
               **kwargs
):
    output_daterange = qc.default_to_pandas_general(pandas_method="date_range",
                                                    start=start,
                                                    end=end,
                                                    periods=periods,
                                                    freq=freq,
                                                    tz=tz,
                                                    normalize=normalize,
                                                    name=name,
                                                    closed=closed,
                                                    **kwargs)
    return output_daterange

def concat(
    objs,
    axis=0,
    join='outer',
    ignore_index=False,
    verify_integrity=False,
    sort =False,
    keys=None,
    levels=None,
    names=None,
    copy=True,
):

    if objs is None:
        raise TypeError("missing input argument")
    elif not isinstance(objs, list):
        raise TypeError("input argument is not a list")
    else:
        for obj in objs:
            if not isinstance(obj, (DataFrame)):
                msg = (
                    f"cannot concatenate object of type '{type(obj)}'; "
                    "only Series and DataFrame objs are valid"
                )
                raise TypeError(msg)
        if not isinstance(axis, int):
            raise TypeError(f"axis has to be an integer, got {type(axis)}")
        elif axis is None:
            axis = 0
        axis = pandas.DataFrame._get_axis_number(axis)
        if join is None:
            join = 'outer'

        if not isinstance(ignore_index, bool):
            raise TypeError(f"ignore_index has to be a boolean value, got {type(ignore_index)}")
        elif ignore_index is None:
            ignore_index = False

        if verify_integrity is None:
            verify_integrity = False

        if not isinstance(sort, bool):
            raise TypeError(f"sort has to be a boolean value, got {type(sort)}")
        elif sort is None:
            sort = False

        if not isinstance(copy, bool):
            raise TypeError(f"copy has to be a boolean value, got {type(copy)}")
        if copy is None:
            copy = True

        output = qc.concat(objs=objs,
            axis=axis,
            join=join,
            ignore_index=ignore_index,
            verify_integrity=verify_integrity,
            sort =sort,
            keys=keys,
            levels=levels, 
            names=names,
            copy=copy,
        )

    return output
