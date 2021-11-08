import time
import pandas
import mindspore.pandas as pd

df = pd.read_csv('esea_master_dmg_demos.part1.csv')
s1 = time.time()
g = df.groupby(by='wp_type')
print("number of groups: ", g.ngroups)
print("mindspore groupby time :", time.time()-s1)
# s11 = time.time()
# c = g.count()
# print("mindspore groupby.count time :", time.time()-s11)
print("-------------------------------------")

df = pandas.read_csv('esea_master_dmg_demos.part1.csv')
s2 = time.time()
g = df.groupby(by='wp_type')
print("number of groups: ", g.groups)
print("pandas groupby time :", time.time()-s2)
s22 = time.time()
c = g.count()
print("pandas groupby.count time :", time.time()-s22)
