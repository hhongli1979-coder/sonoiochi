import mindspore.pandas as mpd
import pandas as pd

def println():
    print('\n')

def print_title(title):
    for _ in range(len(title)):
        print('=', end='')
    print('')
    print(title)
    for _ in range(len(title)):
        print('=', end='')
    print('')


print_title("Run in original Pandas:")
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

print_title("Run in eager mode:")
mdf1 = mpd.read_csv("../data/dataset/testCSV/mpd-01.csv", delimiter=",")
print(f"mdf1.index = {mdf1.index}")
mdf2 = mdf1.groupby('A')
print(f"mdf2.groups = {mdf2.groups}")
mdf3 = mdf2.count()
print(f"mdf3.columns = {mdf3.columns}")
mdf4 = mdf2.sum()
mdf5 = mdf3.merge(mdf4, on='B')
mdf_sum = mdf1.sum()
# mdf6 = mdf1.agg(["sum", "count"])

print(mdf5)
println()
print(mdf4)
println()
print(mdf_sum)
println()
# print(mdf6)
# println()

print_title("Run in lazy mode:")
mpd.config.mode = 'lazy'

mdf1 = mpd.read_csv("../data/dataset/testCSV/mpd-01.csv", delimiter=",")
mdf2 = mdf1.groupby('A')
mdf3 = mdf2.count()
mdf4 = mdf2.sum()
mdf5 = mdf3.merge(mdf4, on='B')
# just add another consumer but no relation to mdf5
mdf_sum = mdf1.sum()
# future test case, not yet supported in lazy mode
# mdf6 = mdf2.agg(["sum", "count"])

# print(f"mdf2.groups = {mdf2.groups}")
# print(f"mdf1.index = {mdf1.index}")
# print(f"mdf3.columns = {mdf3.columns}")

print_title("TC#1: Show the original plan without the detailed info")
mpd.explain(mdf5)
print_title("TC#2: Show the original plan with the detailed info")
mpd.explain_detail(mdf5)
print_title("TC#3: Run the plan with debug mode showing the logical and physical plans")
# result = mpd.run(mdf5)
result = mpd.debug(mdf5)
print_title("mdf5 is ")
print(result)

print_title("TC#4: Show the original plan of a node in the middle (without the detailed info)")
mpd.explain(mdf4)
result = mpd.run(mdf4)
print_title("mdf4 is ")
print(result)

print_title("TC#5: Show the plan of sum(df)")
mpd.explain_detail(mdf_sum)
result = mpd.run(mdf_sum)
print_title("mdf_sum is ")
print(result)

print_title("TC#6: Create a DataFrame from a dict of data")
mdf6 = mpd.DataFrame({'2016': [100, 120], '2017': [110, 215], '2018': [120, 135],
                      '2019': [150, 180], '2020': [200, 240]},
                     index=['cost', 'revenue'])
res = mpd.run(mdf6)
print_title("mdf6 is ")
print(res)

print_title("TC#7: Sum on columns and show the inferred cardinality from a rewrite rule")
mdf7 = mdf6.sum(axis=0, by='a')
mdf7 = mpd.debug(mdf7)
print_title("mdf7 is ")
print(mdf7)

print_title("TC#8: Sum on rows and show the inferred cardinality from a rewrite rule")
mdf8 = mdf6.sum(axis=1)
mdf8 = mpd.debug(mdf8)
print_title("mdf8 is ")
print(mdf8)

print_title("TC#9: Create a Series from a list of data")
s1 = mpd.Series([100, 110, 120, 150, 200, 225])
s2 = s1
mpd.explain_detail(s2)
s2 = mpd.run(s2)
print(s2)

# Test Groupby checker
# Expected result: Error in check_groupby()
print_title("TC#10: Test one of the checker rule on invalid groupby's \"by\" column")
mdf9 = mdf6.groupby(by='a')
try:
    mdf9 = mpd.run(mdf9)
except RuntimeError as err:
    print("Error msg: {0}".format(err))
