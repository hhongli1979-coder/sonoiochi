import mindspore.pandas as pd
import pandas
import numpy as np
from mindspore.pandas.backend.eager import EagerFrame
from mindspore.pandas.backend.eager import Partition

pandas_df = pandas.DataFrame([[np.nan, 2, np.nan, 0],
                          [3, 4, np.nan, 1],
                          [np.nan, np.nan, np.nan, 5],
                          [np.nan, 3, np.nan, 4]],
                         columns=list("ABCD"))
partition = Partition(pandas_df, (0, 0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
output_frame = EagerFrame(np.array([[partition]]))
backend_frame = output_frame.repartition((5, 5))
df = pd.DataFrame(backend_frame=backend_frame)

new_df = df.fillna(0)
print(new_df.backend_frame.to_pandas())
