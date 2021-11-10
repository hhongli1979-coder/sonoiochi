import mindspore.pandas as mpd
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
from mindspore.pandas.backend.base_io import BaseIO

class QueryCompiler:
    @classmethod
    def read_csv(cls, filepath):
        frame = BaseIO.read_csv(filepath)
        return mpd.DataFrame(backend_frame=frame)

    @classmethod
    def mean(cls, input_dataframe):
        map_func = ff.sum_count()
        reduce_func = ff.reduce_mean()
        frame = input_dataframe.backend_frame.map_reduce(map_func, reduce_func)
        return mpd.Series(backend_frame=frame)


    @classmethod
    def from_numpy(cls, input_array):
        frame = BaseIO.from_numpy(input_array)
        return mpd.DataFrame(backend_frame=frame)
