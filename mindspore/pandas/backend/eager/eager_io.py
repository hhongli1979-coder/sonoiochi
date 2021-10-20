import numpy as np
import pandas
from .eager_frame import EagerFrame
from .partition import Partition

def read_csv(filepath):
    pandas_df = pandas.read_csv(filepath)
    partition = Partition(pandas_df, (0,0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
    output_frame = EagerFrame(np.array([[partition]])) #single partition
    
    #TODO: add code to figureout repartition shape
    output_frame = output_frame.repartition((5,5))
    return output_frame