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

print(f"mdf2.groups = {mdf2.groups}")
print(f"mdf1.index = {mdf1.index}")
print(f"mdf3.columns = {mdf3.columns}")

mpd.explain_detail(mdf5)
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

