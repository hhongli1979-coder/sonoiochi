""" Temp - Test mindspore pandas Parallel in lazy mode """
import numpy as np
import pandas as pd
import mindspore.pandas as mpd


def readFile(name):
    df = pd.read_csv(name).values.tolist()
    return df


##function that is mostly true
def filterFn(row):
    if row[0] != 0:
        return True
    return False


def add_column_count(row):
    row.append(len(row))
    return row


def filter_counts(row):
    col_count = row[-1]
    if col_count > 3:
        return True
    else:
        return False


def sum_val(row1, row2):
    for i in range(len(row1)):
        row1[i] += row2[i]
    return row1


class CSVIterator:
    def __init__(self, file_path, chunksize, **kwargs):
        self.reader = None
        self.file_path = file_path
        self.chunksize = chunksize

    def __iter__(self):
        return self

    def __next__(self):
        if self.reader is None:
            self.reader = pd.read_csv(self.file_path, chunksize=self.chunksize)
        chunk = self.reader.get_chunk().values.tolist()
        return chunk


files = []
for i in range(100):
    files.append('test.txt')

##when using chunks we create chunks from one file
use_chunks = True
if use_chunks:
    ## set is_row to false to show we are outputting whole partition and not just a row
    d = mpd.stream_source(CSVIterator('test.txt', chunksize=1), is_row=False)
else:
    d = mpd.Parallel(files)
    d = d.flat_map(readFile)
d = d.filter(filterFn)
d = d.map(add_column_count)
d = d.filter(filter_counts)
d = d.reduce(sum_val)
print('=== after reduce')
# NOTE: debug and run "hang", hence commented out for now
# result = mpd.debug(d, pr_details=True, pr_stats=True)
# result = mpd.run(d)
# print('=== result after debug or run\n', result)
# print(d.values)
## output debug graph stuff
## d = mpd.debug(d)

# d.values will trigger d.run() internally
