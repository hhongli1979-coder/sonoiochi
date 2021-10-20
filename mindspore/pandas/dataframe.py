from mindspore.pandas.backend.eager import EagerFrame
import mindspore.pandas.compiler.query_compiler as qc

class DataFrame(object):
    def __init__(self, backend_frame=None):
        if backend_frame is None:
            self.backend_frame = EagerFrame()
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
        return self.backend_frame.to_pandas().__repr__()
