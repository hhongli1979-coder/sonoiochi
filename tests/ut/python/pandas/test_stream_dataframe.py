import random
import string
import numpy as np
import mindspore.pandas as mpd
from collections.abc import Iterable




df = mpd.read_csv('test.txt', chunksize=1)
df = df.sum()
result = mpd.debug(df, pr_details=True, pr_stats=True)
print('result', result)

