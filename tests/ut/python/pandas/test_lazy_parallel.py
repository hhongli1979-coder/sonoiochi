# Copyright 2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" Test mindpandas Parallel in lazy mode """
import pandas as pd
import mindspore.pandas as mpd

# files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']
"""
DATA_ROOT_PATH = "../data/dataset/testGloVe/"
file1 = DATA_ROOT_PATH + "words.txt"
file2 = DATA_ROOT_PATH + "glove.6B.test.txt"
files = [file1, file2]
"""
DATA_ROOT_PATH = "../data/dataset/testTextFileDataset/"
file1 = DATA_ROOT_PATH + "1.txt"
file2 = DATA_ROOT_PATH + "2.txt"
files = [file1, file2]


def read_csv_udf(name):
    df = pd.read_csv(name).values.tolist()
    return df


def myreduce(r1, r2):
    for i, my_r1 in enumerate(r1):
        if isinstance(my_r1, (float, int)):
            my_r1 += r2[i]
    return r1


def ff():
    return True


def test_parallel_map_reduce():
    """ Test map and reduce ops """

    print('xxx test_parallel_map_reduce')
    print('xxx files\n', files)
    # Setup configuration
    mpd.config.mode = 'lazy'
    mpd.config.process_mode = 'stream'
    mpd.config.concurrency = 'ray'
    mpd.config.runtime = 'dist'

    para1 = mpd.Parallel(files)
    para2 = para1.flat_map(read_csv_udf)
    para3 = para2.reduce(myreduce)
    print('xxx after reduce')
    # NOTE: debug and run "hang", hence commented out for now
    ### final = mpd.debug(para3, pr_details=True, pr_stats=True)
    ### final = mpd.run(para3)
    ### print('xxx final output\n', final)


def test_parallel_map_reducebykey():
    """ Test map and reduce ops """

    print('xxx test_parallel_map_reducebykey')
    print('xxx files\n', files)
    # Setup configuration
    mpd.config.mode = 'lazy'
    mpd.config.process_mode = 'batch'  # Set to batch until stream support for reduceByKey works
    mpd.config.concurrency = 'ray'
    mpd.config.runtime = 'dist'

    para1 = mpd.Parallel(files)
    para2 = para1.flat_map(read_csv_udf)
    para3 = para2.reduceByKey(myreduce)
    print('xxx after reduceByKey')
    para4 = para3.filter(ff)
    print('xxx after filter')
    # NOTE: debug and run "hang", hence commented out for now
    ### final = mpd.debug(para4, pr_details=True, pr_stats=True)
    ### final = mpd.run(para4)
    ### print('xxx final output\n', final)


if __name__ == '__main__':
    test_parallel_map_reduce()
    test_parallel_map_reducebykey()
