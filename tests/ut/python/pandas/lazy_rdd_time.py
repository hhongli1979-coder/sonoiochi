import mindspore.pandas as mpd
import pandas as pd
import numpy as np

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
files = ['test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt',
         'test.txt']
d = mpd.Parallel(files)
d = d.flat_map(readFile)
d = d.filter(filterFn)
d = d.map(add_column_count)
d = d.filter(filter_counts)
d = d.reduce(sum_val)
result = mpd.debug(d, pr_details=True, pr_stats=True)
print(result)
#print(d.values)
## output debug graph stuff
## d = mpd.debug(d)

#d.values will trigger d.run() internally

