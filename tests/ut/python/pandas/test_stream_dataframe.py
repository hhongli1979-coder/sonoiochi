import random
import string
import numpy as np
import mindspore.pandas as mpd
from collections.abc import Iterable
import time


def test_gb():
    df = mpd.read_csv('test_gb.csv', chunksize=1)
    g = df.groupby('a')
    df = g.sum(parallelism=2)
    df = df.file_sink('output_gb.csv', chunksize=1)
    t1 = time.time()
    result = mpd.debug(df, pr_details=True, pr_stats=True)
    t2 = time.time()
    print('total time', t2-t1)

def test_gb_large():
    df = mpd.read_csv('test_gb_large.csv', chunksize=1000000)
    g = df.groupby('a')
    df = g.sum(parallelism=5)
    df = df.file_sink('output_gb_large2.csv', chunksize=1000)
    t1 = time.time()
    result = mpd.debug(df, pr_details=True, pr_stats=True)
    t2 = time.time()
    print('total time', t2-t1)

#test_gb()
test_gb_large()
