import random
import string
import numpy as np
import mindspore.pandas as mpd
from collections.abc import Iterable
import time



df = mpd.read_csv('test_gb.csv', chunksize=1)
g = df.groupby('a')
df = g.sum()
df = df.file_sink('output_gb.csv', chunksize=1)
t1 = time.time()
result = mpd.debug(df, pr_details=True, pr_stats=True)
t2 = time.time()
print('total time', t2-t1)
#time.sleep(5)
#print('result', result)
#last = result.backend_frame.values()[0]
#for key, value in last.items():
#    print(value)

