import mindspore.pandas as mpd
import pandas as pd
from mindspore.pandas.dataframe import *
from mindspore.pandas.series import *
from . import config
from .compiler.query_plan import PlanOpMixin

class DataFrameRolling(PlanOpMixin):
    def __init__(
        self,
        dataframe,
        window=None,
        min_periods=None,
        center=False,
        win_type=None,
        on=None,
        axis=0,
        closed=None,
        method="single",
        **kwargs
    ):

        super(DataFrameRolling, self).__init__()
        #self._df = dataframe   
        self._window = window
        if config.mode == 'lazy':
            # In lazy mode, these attributes are not yet set
            from .compiler.logicalplan_builder import LogicalPlanBuilder as qc
            self._qc = qc
            self._backend_frame = self._index = self._columns = None
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc
            self._backend_frame = dataframe.backend_frame
        self._kwargs = {
            "window": window,
            "min_periods": min_periods,
            "center":  center,
            "win_type": win_type,
            "on": on,
            "axis": axis,
            "closed": closed,
            "method": method,
        }
        
    
    def func_wrapper(self, rolling_method_name, **kwargs):
        inner_kwargs = kwargs
        output_dataframe = self._qc.rolling_map(rolling_method_name, self, inner_kwargs, **self._kwargs)
        return output_dataframe
    
    def mean(self, **kwargs):
        return self.func_wrapper('mean', **kwargs)

class SeriesRolling(DataFrameRolling):
    def __init__(
        self,
        dataframe,
        window=None,
        min_periods=None,
        center=False,
        win_type=None,
        on=None,
        axis=0,
        closed=None,
        method="single",
        **kwargs
    ):
        super(SeriesRolling, self).__init__(dataframe, window, min_periods, center, win_type, on, axis, closed, method, **kwargs)
