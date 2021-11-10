import pandas
from mindspore.pandas.backend.base_frame import BaseFrame
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc

class DataFrame(object):
    def __init__(self, backend_frame=None):
        if backend_frame is None:
            self.backend_frame = BaseFrame.create()
        else:
            self.backend_frame = backend_frame
    
    def mean(self):
        output_dataframe = qc.mean(self)
        return output_dataframe
    
    def __repr__(self):
        #print partitions for debugging
        for row_parts in self.backend_frame.partitions:
            for part in row_parts:
                print('coord = ', part.coord)
                print(part.data)
                print('frame type = ', type(part.data))
        return self.backend_frame.to_pandas().__repr__()

    def apply(self, func, axis=0, raw=False, result_type=None, args=(), **kwargs):
        axis = self._get_axis_number(axis)
        if callable(func):
            result = self.backend_frame.apply(func, axis=axis, raw=raw, result_type=result_type, args=args, **kwargs)
        else:
            raise NotImplementedError("DataFrame.apply() only supports callable function for now")

        if isinstance(result, pandas.Series):
            return result

        return DataFrame(result)

    # print result for debugging
    def show(self):
        print(self.backend_frame.to_pandas())

    def _get_axis_number(self, axis):
        return pandas.DataFrame._get_axis_number(axis)

    def to_numpy(self):
        return self.backend_frame.to_numpy()

    def __array__(self):
        return self.to_numpy()

    def __array_wrap__(self, result, context=None):
        return qc.from_numpy(result)
