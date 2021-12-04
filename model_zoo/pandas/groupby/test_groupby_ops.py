import os
import time
import pandas
import numpy as np
import mindspore.pandas as pd
import modin.pandas as modin

os.environ["MODIN_ENGINE"] = "python"

'''
Test ops: all, any
'''
pandas_df = pandas.DataFrame({'A': ['a', 'b', 'c', 'a', 'b', 'c'],
                              'B': [1, 1, 0, 1, 0, 0]})
modin_df = modin.DataFrame(pandas_df)
partition = pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                 num_rows=len(pandas_df),
                                                 num_cols=len(pandas_df.columns))
output_frame = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
df = pd.DataFrame(backend_frame=output_frame)

start_time = time.time()
g = pandas_df.groupby(by='A').all()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby all time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').all()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby all time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').all()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby all time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='A').any()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby any time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').any()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby any time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').any()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby any time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

'''
Test ops: nunique
'''
pandas_df = pandas.DataFrame({'id': ['spam', 'egg', 'egg', 'spam',
                                     'ham', 'ham'],
                              'value1': [1, 5, 5, 2, 5, 5],
                              'value2': list('abbaxy')})
modin_df = modin.DataFrame(pandas_df)
partition = pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                 num_rows=len(pandas_df),
                                                 num_cols=len(pandas_df.columns))
output_frame = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
df = pd.DataFrame(backend_frame=output_frame)

start_time = time.time()
g = pandas_df.groupby(by='id').nunique()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby nunique time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='id').nunique()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby nunique time : ", modin_time)
start_time = time.time()
g = df.groupby(by='id').nunique()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby nunique time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

'''
Test ops: fillna, bfill, backfill, ffill, pad
'''
pandas_df = pandas.DataFrame({'A': ['a', 'a', 'a', 'a', 'a', 'a', 'b', 'b', 'b', 'b', 'b'],
                              'B': [np.nan, np.nan, 1, np.nan, 2, np.nan, 3, np.nan, np.nan, np.nan, 4]})
modin_df = modin.DataFrame(pandas_df)
partition = pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                 num_rows=len(pandas_df),
                                                 num_cols=len(pandas_df.columns))
output_frame = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
df = pd.DataFrame(backend_frame=output_frame)

start_time = time.time()
g = pandas_df.groupby(by='A').fillna(value=0)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby fillna time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').fillna(value=0)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby fillna time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').fillna(value=0)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby fillna time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='A').bfill()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby bfill time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').bfill()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby bfill time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').bfill()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby bfill time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='A').backfill(limit=2)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby backfill time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').backfill(limit=2)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby backfill time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').backfill(limit=2)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby backfill time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='A').ffill()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby ffill time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').ffill()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby ffill time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').ffill()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby ffill time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='A').pad(limit=1)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby pad time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').pad(limit=1)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby pad time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').pad(limit=1)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby pad time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

'''
Test ops: corrwith, filter
'''
pandas_df = pandas.DataFrame({'A' : ['a', 'b', 'a', 'b', 'a', 'b'],
                              'B' : [4, 8, 2, 6, 1, 3],
                              'C' : [7.0, 5., 2., 2., 0., 9.]})
modin_df = modin.DataFrame(pandas_df)
partition = pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                 num_rows=len(pandas_df),
                                                 num_cols=len(pandas_df.columns))
output_frame = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
df = pd.DataFrame(backend_frame=output_frame)

pandas_df_2 = pandas.DataFrame({'A' : ['a', 'b', 'a', 'b', 'a', 'b'],
                                'B' : [5, 7, 3, 5, 2, 4],
                                'C' : [3.6, 2.6, 7.5, 4.9, 8.8, 0.9]})
partition_2 = pd.backend.eager.partition.Partition(pandas_df_2, (0, 0),
                                                   num_rows=len(pandas_df_2),
                                                   num_cols=len(pandas_df_2.columns))
output_frame_2 = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition_2]]))
df_2 = pd.DataFrame(backend_frame=output_frame_2)

start_time = time.time()
g = pandas_df.groupby(by='A').corrwith(other=pandas_df_2)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby corrwith time : ", pandas_time)
print("modin groupby corrwith not implemented with correct argument passing")
start_time = time.time()
g = df.groupby(by='A').corrwith(other=df_2)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby corrwith time : ", mindspore_pandas_time)
print("Ratio of times pandas:mindspore = 1 : %.6f" % (1. / pandas_time * mindspore_pandas_time))
print("")

start_time = time.time()
g = pandas_df.groupby(by='A').filter(func=lambda x: x['B'].mean() > 3.)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby filter time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='A').filter(func=lambda x: x['B'].mean() > 3.)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby filter time : ", modin_time)
start_time = time.time()
g = df.groupby(by='A').filter(func=lambda x: x['B'].mean() > 3.)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby filter time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

'''
Test ops: diff, ohlc, prod, rank, size, pct_change
'''
pandas_df = pandas.read_csv('test_ohlc.csv')
modin_df = modin.DataFrame(pandas_df)
df = pd.read_csv('test_ohlc.csv')

start_time = time.time()
g = pandas_df.groupby(by='key').diff()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby diff time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='key').diff()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby diff time : ", modin_time)
start_time = time.time()
g = df.groupby(by='key').diff()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby diff time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='key').ohlc()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby ohlc time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='key').ohlc()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby ohlc time : ", modin_time)
start_time = time.time()
g = df.groupby(by='key').ohlc()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby ohlc time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='key').prod(numeric_only=False)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby prod time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='key').prod(numeric_only=False)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby prod time : ", modin_time)
start_time = time.time()
g = df.groupby(by='key').prod(numeric_only=False)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby prod time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='key').rank()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby rank time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='key').rank()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby rank time : ", modin_time)
start_time = time.time()
g = df.groupby(by='key').rank()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby rank time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='key').size()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby size time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='key').size()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby size time : ", modin_time)
start_time = time.time()
g = df.groupby(by='key').size()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby size time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='key').pct_change()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby pct_change time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='key').pct_change()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby pct_change time : ", modin_time)
start_time = time.time()
g = df.groupby(by='key').pct_change()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby pct_change time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

'''
Test ops: boxplot, cumcount, cummax, cummin, cumprod, cumsum, first,
head, last, mean, median, ngroup, nth, sem, std, var, tail, corr, cov,
describe, hist, idxmax, idxmin, mad, plot, quantile, skew
'''
pandas_df = pandas.read_csv('esea_master_dmg_demos.part1.csv')
modin_df = modin.DataFrame(pandas_df)
df = pd.read_csv('esea_master_dmg_demos.part1.csv')

start_time = time.time()
g = pandas_df.groupby(by='wp_type').boxplot()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby boxplot time : ", pandas_time)
print("modin groupby boxplot not implemented with correct argument passing")
start_time = time.time()
g = df.groupby(by='wp_type').boxplot()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby boxplot time : ", mindspore_pandas_time)
print("Ratio of times pandas:mindspore = 1 : %.6f" % (1. / pandas_time * mindspore_pandas_time))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').cumcount()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby cumcount time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').cumcount()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby cumcount time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').cumcount()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby cumcount time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').cummax()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby cummax time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').cummax()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby cummax time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').cummax()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby cummax time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').cummin()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby cummin time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').cummin()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby cummin time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').cummin()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby cummin time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').cumprod()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby cumprod time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').cumprod()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby cumprod time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').cumprod()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby cumprod time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').cumsum()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby cumsum time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').cumsum()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby cumsum time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').cumsum()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby cumsum time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').first(numeric_only=False, min_count=50)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby first time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').first(numeric_only=False, min_count=50)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby first time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').first(numeric_only=False, min_count=50)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby first time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').head(n=5)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby head time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').head(n=5)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby head time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').head(n=5)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby head time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').last(numeric_only=False, min_count=50)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby last time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').last(numeric_only=False, min_count=50)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby last time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').last(numeric_only=False, min_count=50)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby last time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').mean()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby mean time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').mean()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby mean time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').mean()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby mean time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').median()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby median time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').median()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby median time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').median()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby median time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').ngroup()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby ngroup time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').ngroup()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby ngroup time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').ngroup()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby ngroup time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').nth(n=[12, 6, 2, 11, 5, 10, 1, 8])
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby nth time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').nth(n=[12, 6, 2, 11, 5, 10, 1, 8])
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby nth time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').nth(n=[12, 6, 2, 11, 5, 10, 1, 8])
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby nth time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').sem()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby sem time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').sem()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby sem time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').sem()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby sem time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').std()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby std time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').std()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby std time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').std()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby std time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').var()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby var time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').var()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby var time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').var()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby var time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').tail()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby tail time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').tail()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby tail time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').tail()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby tail time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').corr(method='pearson')
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby corr time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').corr(method='pearson')
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby corr time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').corr(method='pearson')
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby corr time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').cov()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby cov time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').cov()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby cov time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').cov()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby cov time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').describe()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby describe time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').describe()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby describe time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').describe()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby describe time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').hist()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby hist time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').hist()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby hist time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').hist()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby hist time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').idxmax()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby idxmax time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').idxmax()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby idxmax time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').idxmax()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby idxmax time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').idxmin()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby idxmin time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').idxmin()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby idxmin time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').idxmin()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby idxmin time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').mad(axis=0)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby mad time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').mad(axis=0)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby mad time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').mad(axis=0)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby mad time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').plot()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby plot time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').plot()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby plot time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').plot()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby plot time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').quantile(q=0.5, interpolation='linear')
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby quantile time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').quantile(q=0.5, interpolation='linear')
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby quantile time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').quantile(q=0.5, interpolation='linear')
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby quantile time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='wp_type').skew(axis=0)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby skew time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='wp_type').skew(axis=0)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby skew time : ", modin_time)
start_time = time.time()
g = df.groupby(by='wp_type').skew(axis=0)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore_pandas groupby skew time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

'''
Test ops: resample, shift, tshift
'''
idx = pandas.date_range('1/1/2000', periods=4, freq='T')
pandas_df = pandas.DataFrame(data=4 * [range(2)],
                             index=idx,
                             columns=['a', 'b'])
pandas_df.iloc[2, 0] = 5
modin_df = modin.DataFrame(pandas_df)
partition = pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                 num_rows=len(pandas_df),
                                                 num_cols=len(pandas_df.columns))
output_frame = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
df = pd.DataFrame(backend_frame=output_frame)

start_time = time.time()
g = pandas_df.groupby('a').resample(rule='3T').sum()
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby resample time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby('a').resample(rule='3T').sum()
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby resample time : ", modin_time)
start_time = time.time()
g = df.groupby('a').resample(rule='3T').sum()
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby resample time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

start_time = time.time()
g = pandas_df.groupby(by='a').shift(periods=1)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby shift time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby(by='a').shift(periods=1)
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby shift time : ", modin_time)
start_time = time.time()
g = df.groupby('a').shift(periods=1)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby shift time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")

print("pandas groupby tshift is deprecated")
print("modin groupby tshift is deprecated")
start_time = time.time()
g = df.groupby('a').tshift(periods=1, freq=None)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby tshift time : ", mindspore_pandas_time)
print("")

'''
Test ops: sample
'''
pandas_df = pandas.DataFrame({"a": ["red"] * 2 + ["blue"] * 2 + ["black"] * 2, "b": range(6)})
modin_df = modin.DataFrame(pandas_df)
partition = pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                 num_rows=len(pandas_df),
                                                 num_cols=len(pandas_df.columns))
output_frame = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
df = pd.DataFrame(backend_frame=output_frame)

start_time = time.time()
g = pandas_df.groupby("a").sample(n=1, random_state=1)
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby sample time : ", pandas_time)
print("modin groupby sample not implemented")
start_time = time.time()
g = df.groupby("a").sample(n=1, random_state=1)
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby sample time : ", mindspore_pandas_time)
print("Ratio of times pandas:mindspore = 1 : %.6f" % (1. / pandas_time * mindspore_pandas_time))
print("")

'''
Test ops: take
'''
pandas_df = pandas.DataFrame([('falcon', 'bird', 389.0),
                              ('parrot', 'bird', 24.0),
                              ('lion', 'mammal', 80.5),
                              ('monkey', 'mammal', np.nan)],
                             columns=['name', 'class', 'max_speed'],
                             index=[0, 2, 3, 1])
modin_df = modin.DataFrame(pandas_df)
partition = pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                 num_rows=len(pandas_df),
                                                 num_cols=len(pandas_df.columns))
output_frame = pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
df = pd.DataFrame(backend_frame=output_frame)

start_time = time.time()
g = pandas_df.groupby("name").take(indices=[0])
end_time = time.time()
pandas_time = end_time - start_time
print("pandas groupby take time : ", pandas_time)
start_time = time.time()
g = modin_df.groupby("name").take(indices=[0])
end_time = time.time()
modin_time = end_time - start_time
print("modin groupby take time : ", modin_time)
start_time = time.time()
g = df.groupby("name").take(indices=[0])
end_time = time.time()
mindspore_pandas_time = end_time - start_time
print("mindspore groupby take time : ", mindspore_pandas_time)
print("Ratio of times pandas : modin : mindspore = 1 : %.6f : %.6f" % ((1. / pandas_time * modin_time,
                                                                        1. / pandas_time * mindspore_pandas_time)))
print("")
