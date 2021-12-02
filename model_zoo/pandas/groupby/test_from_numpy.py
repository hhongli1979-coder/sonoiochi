import os
os.environ["MODIN_ENGINE"] = "python"
import time
import pandas
import numpy as np
import modin.pandas as mopd
import mindspore.pandas as pd

np_data = np.array([[1,2,1,2,1,2], [3,3,4,4,5,5], [3,6,9,2,4,8]])
df = pandas.DataFrame(np_data)
#res = df.groupby(0).sum()
#res = df.groupby([0]).sum()
res = df.groupby([0,1]).sum()
print(res)

df = mopd.DataFrame(np_data)
#res = df.groupby(0).sum()
#res = df.groupby([0]).sum()
res = df.groupby([0,1]).sum()
print(res)

df = pd.from_numpy(np_data)
#res = df.groupby(0).sum()
#res = df.groupby([0]).sum()
res = df.groupby([0,1]).sum()
print(res)
