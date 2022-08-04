import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator
import pandas as pd


def println():
    print('\n')


def read_csv_udf(name):
    df = pd.read_csv(name).values.tolist()
    return df
def myreduce(r1, r2):
    ##jsut return first variable... this is fist lnie of file
    return r1
def ff(r):
    return True

files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']

mpd.config.mode = 'lazy'
#mpd.config.mode = 'eager'
mpd.config.runtime = 'notdist'
print("============ case 1, map and reduce ops ========")
par1 = mpd.Parallel(files)
par2 = par1.flat_map(read_csv_udf)
pp = par2.reduce(myreduce)
f = mpd.debug(pp, pr_details=True, pr_stats=True)
print('df case 1 output *************', f)

print("============ case 2, map and reduceByKey and filter ops ========")
par1 = mpd.Parallel(files)
par2 = par1.flat_map(read_csv_udf)
pp = par2.reduceByKey(myreduce)
pp = pp.filter(ff)

f = mpd.debug(pp, pr_details=True, pr_stats=True)
print('df case 2 output *************', f)

