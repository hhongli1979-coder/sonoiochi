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

def concat(
    objs,
    axis=0,
    join='outer',
    ignore_index=False,
    verify_integrity=False,
    sort =False,
    copy=True,
):

    if objs is None:
        raise TypeError("missing input argument")
    elif not isinstance(objs, list):
        raise TypeError("input argument is not a list")
    else:
        if axis is None:
            axis = 0
        axis = pandas.DataFrame._get_axis_number(axis)
        if join is None:
            join = 'outer'

        if ignore_index is None:
            ignore_index = False

        if verify_integrity is None:
            verify_integrity = False

        if sort is None:
            sort = False

        if copy is None:
            copy = True

        output = qc.concat(objs=objs,
            axis=axis,
            join=join,
            ignore_index=ignore_index,
            verify_integrity=verify_integrity,
            sort =sort,
            copy=copy,
        )

    return output
