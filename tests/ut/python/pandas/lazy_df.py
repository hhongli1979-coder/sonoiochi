import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator
import pandas as pd
import numpy as np


def println():
    print('\n')


def read_csv_udf(name):
    df = pd.read_csv(name).values
    return df
def myreduce(r1, r2):
    ##jsut return first variable... this is fist lnie of file
    return r1

files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']

mpd.config.mode = 'lazy'
mpd.config.concurrency = 'multithread'
mpd.config.runtime = 'notdist'
mpd.config.partition_shape = (2, 2)

data = np.arange(16, dtype=float).reshape(4,4)
data[0, 0] = np.NaN
df1 = mpd.DataFrame(data)
df2 = df1.sum(axis=0, skipna=True, numeric_only=False, min_count=4)

df = pd.DataFrame(data).sum(skipna=True, numeric_only=False, min_count=4)

#mpd.explain(pp)
f = mpd.run(df2)
#f = mpd.debug(df2, pr_details=True)
#f = mpd.run(pp, debug=True)
#print(f)
print(type(f))
print('df after reduce *******', f)
#par3 = mpd.run(par2)
#par3 = mpd.run(par2)
#mpd.explain_detail(par2)
#print("part3" , par3)

