import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator
import pandas as pd
import numpy as np


def read_csv_udf(name):
    df = pd.read_csv(name).values
    return df
def myreduce(r1, r2):
    ##jsut return first variable... this is fist lnie of file
    return r1
def f(r):
    return r+100
def ff(r):
    return r
class myFn:
    def __init__(self):
        pass
    def __call__(self, r):
        return r

files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']

mpd.config.mode = 'lazy'
#Test runs in both batch and stream
#mpd.config.process_mode = "batch"
#mpd.config.process_mode = "stream"
#test currently gas to be run with parallelism 1
#mpd.config.stream_parallelism = 1
## Need to run in dist mode.. failing.. will loook inti it in next PR
#mpd.config.runtime = 'notdist'
#mpd.config.concurrency = 'multithread'
import time
start =time.time()
size = 10000
if mpd.config.process_mode == 'stream':
    df = mpd.read_csv("test.txt", chunksize=size)
else:
    #df = mpd.read_csv("test.txt")
    df = mpd.DataFrame(np.arange(20).reshape(4,5), columns=["a","b","c","rand1","rand2"])
ser = df['rand2']
df['rand1'] = ser
df = df.fillna(1)
df = df.applymap(ff)
#df = df.min()
df = df.file_sink("output",size, True )

f = mpd.debug(df, pr_details=True)
end =time.time()
print("mpd runtime", end-start,"start", start, end)
print("compare start time with first file to to see 1st chunk time")
#f = mpd.run(pp, debug=True)
#print(f)
print('df after reduce *******', f)
start =time.time()
df = pd.read_csv("test.txt")
ser = df['rand2']
df['rand1'] = ser
df = df.applymap(ff)
df = df.to_csv("output_pandas.csv")
#df = df.apply(ff)
#df = df.apply(ff)
#ser = df['b']
#df2 = df1.sum()
print('expected result******* is in file output_pandas.csv', df)
end =time.time()
print("pd runtime", end-start, "start", start)
#par3 = mpd.run(par2)
#par3 = mpd.run(par2)
#mpd.explain_detail(par2)
#print("part3" , par3)


