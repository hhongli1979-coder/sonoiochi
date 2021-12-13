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
