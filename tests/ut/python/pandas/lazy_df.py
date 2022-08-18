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

df1 = mpd.DataFrame(np.arange(20).reshape(4,5))
df2 = df1.sum()

#mpd.explain(pp)
f = mpd.debug(df2, pr_details=True)
#f = mpd.run(pp, debug=True)
#print(f)
print('df after reduce *******', f)
#par3 = mpd.run(par2)
#par3 = mpd.run(par2)
#mpd.explain_detail(par2)
#print("part3" , par3)

