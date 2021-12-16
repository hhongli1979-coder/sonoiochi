from mindspore.pandas.backend.base_frame import BaseFrame
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc

class Series(object):
    def __init__(self, backend_frame=None):
        if backend_frame is None:
            self.backend_frame = BaseFrame.create()
        else:
            self.backend_frame = backend_frame

    def __repr__(self):
        #print partitions for debugging
        '''
        for row_parts in self.backend_frame.partitions:
            for part in row_parts:
                print('coord = ', part.coord)
                print(part.data)
                print('frame type = ', type(part.data))
        '''
        return self.backend_frame.to_pandas().__repr__()

    def to_numpy(self):
        return self.backend_frame.to_pandas().to_numpy().flatten()

    def to_pandas(self):
        return self.backend_frame.to_pandas()
