
import mindspore.pandas.backend.eager.eager_io as io_ops
import mindspore.pandas as mpd
import mindspore.pandas.compiler.function_factory as ff


def read_csv(filepath):
    frame = io_ops.read_csv(filepath)
    return mpd.DataFrame(backend_frame=frame)

def mean(input_dataframe):
    map_func = ff.sum_count()
    reduce_func = ff.reduce_mean()
    frame = input_dataframe.backend_frame.map_reduce(map_func, reduce_func)
    return mpd.DataFrame(backend_frame=frame)
