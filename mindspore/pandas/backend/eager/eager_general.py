import numpy as np
import pandas
import mindspore.pandas as mpd
from .eager_frame import EagerFrame

if mpd.config.concurrency == "multiprocess" or mpd.config.concurrency == "plasma" or mpd.config.concurrency == "ray":
    from .ds_partition import DSPartition as Partition
else:
    from .partition import Partition

def concat(objs, axis=0,  join='outer', ignore_index=False, verify_integrity=False, sort=False, keys=None, names=None, levels=None, **kwargs):
    pd_df_list = []
    for obj in objs:
        pd_df = obj.to_pandas()
        pd_df_list.append(pd_df)
    pd_concated_df = pandas.concat(pd_df_list, axis=axis, join=join, ignore_index=ignore_index, verify_integrity=verify_integrity, sort=sort, keys=keys, names=names, levels=levels, **kwargs)
    partition = Partition.put(pd_concated_df, (0,0), num_rows=len(pd_concated_df), num_cols=len(pd_concated_df.columns))
    output_frame = EagerFrame(np.array([[partition]]))
    output_frame = output_frame.repartition(mpd.config.partition_shape)
    return output_frame
