import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator
import pandas as pd


def println():
    print('\n')


def read_csv_udf(name):
    df = pd.read_csv(name).values.tolist()
    return df
def myreduce(r1, r2):
    for i in range(len(r1)):
        if (isinstance(r1[i], (float, int))):
           r1[i] += r2[i]
    return r1
def ff(r):
    return True

files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']

print("============ case 1, map and reduce ops ========")
par1 = mpd.Parallel(files)
par2 = par1.flat_map(read_csv_udf)
pp = par2.reduce(myreduce)
f = mpd.debug(pp, pr_details=True, pr_stats=True)
print('df case 1 output *************', f)
import time
print(time.time())
if mpd.config.process_mode != 'stream':
    ##reduceByKey not supported in stream yet
    print("============ case 2, map and reduceByKey and filter ops ========")
    par1 = mpd.Parallel(files)
    par2 = par1.flat_map(read_csv_udf)
    pp = par2.reduceByKey(myreduce)
    pp = pp.filter(ff)

    f = mpd.debug(pp, pr_details=True, pr_stats=True)
    print('df case 2 output *************', f)

