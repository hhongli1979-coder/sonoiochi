""" Temp - Test mindspore pandas DataFrame in lazy mode """
import numpy as np
import pandas as pd
import mindspore.pandas as mpd


def println():
    print('\n')


def read_csv_udf(name):
    df = pd.read_csv(name).values
    return df


def myreduce(r1):
    ## just return first variable... this is first line of file
    return r1


files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']

mpd.config.process_mode = "batch"
mpd.config.mode = 'lazy'
## Need to run in dist mode.. failing.. will look into in near future
mpd.config.runtime = 'notdist'
# mpd.config.concurrency = 'multithread'

df1 = mpd.DataFrame(np.arange(20).reshape(4, 5))
df2 = df1.sum()

# mpd.explain(df2)
f = mpd.debug(df2, pr_details=True)
# f = mpd.run(df2, debug=True)
print('=== df2 after debug or run *******\n', f)

df1 = pd.DataFrame(np.arange(20).reshape(4, 5))
df2 = df1.sum()
print('=== expected result *******\n', df2)
