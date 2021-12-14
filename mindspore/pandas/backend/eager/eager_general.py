import numpy as np
import pandas
import mindspore.pandas as mpd
from .eager_frame import EagerFrame
from .partition import Partition

def concat(objs, axis=0, **kwargs):
    pd_df_list = []
    for obj in objs:
        pd_df = obj.to_pandas()
        pd_df_list.append(pd_df)
    pd_concated_df = pandas.concat(pd_df_list, axis=axis, **kwargs)
    partition = Partition(pd_concated_df, (0,0), num_rows=len(pd_concated_df), num_cols=len(pd_concated_df.columns))
    output_frame = EagerFrame(np.array([[partition]]))
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame
