""" Temp - Test mindspore pandas Parallel in lazy mode """
import time
import pandas as pd
import mindspore.pandas as mpd


def println():
    print('\n')


def read_csv_udf(name):
    df = pd.read_csv(name).values.tolist()
    return df


def myreduce(r1, r2):
    for i in range(len(r1)):
        if isinstance(r1[i], (float, int)):
            r1[i] += r2[i]
    return r1


def ff(r):
    return True


files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']

print("============ case 1, map and reduce ops ========")
par1 = mpd.Parallel(files)
par2 = par1.flat_map(read_csv_udf)
pp = par2.reduce(myreduce)
print('=== after reduce')
# NOTE: debug and run "hang", hence commented out for now
### f = mpd.debug(pp, pr_details=True, pr_stats=True)
### f = mpd.run(pp)
### print('=== parallel case 1 output *************\n', f)

print(time.time())
mpd.config.process_mode = 'batch'
print("=== mpd.config.process_mode = ", mpd.config.process_mode)
if mpd.config.process_mode != 'stream':
    ##reduceByKey not supported in stream yet
    print("============ case 2, map and reduceByKey and filter ops ========")
    par1 = mpd.Parallel(files)
    par2 = par1.flat_map(read_csv_udf)
    pp = par2.reduceByKey(myreduce)
    print('=== after reduceByKey')
    pp = pp.filter(ff)
    print('=== after filter')
    f = mpd.debug(pp, pr_details=True, pr_stats=True)
    # print('=== parallel case 2 output *************\n', f)
