import mindspore.pandas as mpd
import pandas as pd
# import numpy as np

def println():
    print('\n')

print("Run in original Pandas:")
df1 = pd.read_csv("../data/dataset/testCSV/mpd-01.csv", delimiter=",")
df2 = df1.groupby('A')
df3 = df2.count()
df4 = df2.sum()
df5 = df3.merge(df4, on='B')
df_sum = df1.sum()
df6 = df2.agg(["sum", "count"])

print(df5)
println()
print(df4)
println()
print(df_sum)
println()
print(df6)
println()

print("Run with mindspore pandas eager mode:")
mdf1 = mpd.read_csv("../data/dataset/testCSV/mpd-01.csv", delimiter=",")
print(f"mdf1.index = {mdf1.index}")
mdf2 = mdf1.groupby('A')
print(f"mdf2.groups = {mdf2.groups}")
mdf3 = mdf2.count()
print(f"mdf3.columns = {mdf3.columns}")
mdf4 = mdf2.sum()
mdf5 = mdf3.merge(mdf4, on='B')
mdf_sum = mdf1.sum()
print(mdf5)
println()
print(mdf4)
println()
print(mdf_sum)
println()

print("Run with mindspore pandas lazy mode:")
mpd.config.mode = 'lazy'

mdf1 = mpd.read_csv("../data/dataset/testCSV/mpd-01.csv", delimiter=",")
mdf2 = mdf1.groupby('A')
mdf3 = mdf2.count()
mdf4 = mdf2.sum()
mdf5 = mdf3.merge(mdf4, on='B')
# just add another consumer but no relation to mdf5
mdf_sum = mdf1.sum()

# print(f"mdf2.groups = {mdf2.groups}")
# print(f"mdf1.index = {mdf1.index}")
# print(f"mdf3.columns = {mdf3.columns}")

mpd.explain_detail(mdf5)
mpd.explain(mdf5)
result = mpd.run(mdf5)
print(result)
println()

mpd.explain(mdf4)
result = mpd.run(mdf4)
print(result)
println()

mdf_sum = mdf1.sum()
mpd.explain_detail(mdf_sum)
result = mpd.run(mdf_sum)
print(result)

mdf6 = mpd.DataFrame({'2016': [100, 120], '2017': [110, 215], '2018': [120, 135],
                      '2019': [150, 180], '2020': [200, 240]},
                     index=['cost', 'revenue'])
res = mpd.run(mdf6)
print(res)

mdf7 = mdf6.sum(axis=0, by='a')
mpd.explain(mdf7)
mdf7 = mpd.run(mdf7)
print(mdf7)

mdf8 = mdf6.sum(axis=1)
mpd.explain(mdf8)
mdf8 = mpd.run(mdf8)
print(mdf8)

s1 = mpd.Series([100, 110, 120, 150, 200, 225])
s2 = s1
mpd.explain_detail(s2)
s2 = mpd.run(s2)
print(s2)

# Test Groupby checker
# Expected result: Error in check_groupby()
mdf9 = mdf6.groupby(by='a')
mdf9 = mpd.run(mdf9)
