import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator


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
result = mpd.debug(mdf5, pr_stats=True)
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
mdf7 = mpd.debug(mdf7, pr_stats=True)
print_title("mdf7 is ")
print(mdf7)

print_title("TC#8: Sum on rows and show the inferred cardinality from a rewrite rule")
mdf8 = mdf6.sum(axis=1)
mdf8 = mpd.debug(mdf8, pr_stats=True)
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
except AttributeError as err:
    print("Error msg: {0}".format(err))


# Test Select/Project operators
df = mpd.DataFrame({
    'col1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'col2': [21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
    'col3': [41, 42, 43, 44, 45, 46, 47, 48, 49, 50],
    'col4': [61, 62, 63, 64, 65, 66, 67, 68, 69, 70],
    'col5': [81, 82, 83, 84, 85, 86, 87, 88, 89, 90]
})

s = mpd.Series([True, True, True, True, True, True, False, False, False, False])

print_title("TC#20: Test comparison operator on Series")
r1 = s == False
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#21: Test comparison operator on DataFrame")
r1 = df.col2 > 22
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#22: Test projection using a comparison op as a predicate")
r1 = df[df.col2 > 22]
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#23: Test selection with one column, returning a Series")
r1 = df.col2
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#24: Test selection with a list of columns, returning a DataFrame")
r1 = df[s][['col3', 'col2']]
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#25: Test a projection followed by a selection")
r1 = df[df.col2 > 22][['col1', 'col5']]
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#26: Test a selection followed by a projection")
r1 = df[['col4', 'col2']][df.col2 != 22]
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#27: Test a selection of one column followed by a projection")
r1 = df.col4[df.col5 == 90]
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#28: Test a projection followed by a selection and another projection")
r0 = df[df.col5 <= 88]
r1 = r0[['col1']][r0.col1 > 4]
mpd.explain_detail(r1)
res = mpd.run(r1)
print(res)

print_title("TC#29: Show detailed steps")
r0 = df[df.col5 <= 88]
r1 = r0[['col1']][r0.col1 > 4]
mpd.explain_detail(r1)
res = mpd.debug(r1, pr_stats=False, pr_details=True)
print(res)

print_title("TC#30: Disable a rewrite on PROJECT")
mpd.disable("rwr", Operator.PROJECT, "merge_sel_proj")
r0 = df[df.col5 <= 88]
r1 = r0[['col1']][r0.col1 > 4]
mpd.explain_detail(r1)
res = mpd.debug(r1, pr_stats=False, pr_details=True)
print(res)

print_title("TC#31: Disable a rewrite on SELECT")
mpd.enable("rwr", Operator.PROJECT, "merge_sel_proj")
mpd.disable("rwr", Operator.SELECT, "merge_sel_proj")
r0 = df[df.col5 <= 88]
r1 = r0[['col1']][r0.col1 > 4]
mpd.explain_detail(r1)
res = mpd.debug(r1, pr_stats=False, pr_details=True)
print(res)

print_title("TC#32: Disable a rewrite on both SELECT and PROJECT")
mpd.disable("rwr", Operator.PROJECT, "merge_sel_proj")
mpd.disable("rwr", Operator.SELECT, "merge_sel_proj")
r0 = df[df.col5 <= 88]
r1 = r0[['col1']][r0.col1 > 4]
mpd.explain_detail(r1)
res = mpd.debug(r1, pr_stats=False, pr_details=True, pr_runtime=True)
print(res)

