import os
os.environ["MODIN_ENGINE"] = "python"
import time
import pandas
import modin.pandas as mopd
import mindspore.pandas as pd

s0 = time.time()
df = pd.read_csv('../esea_master_dmg_demos.part1.csv')
print("mindspore read_csv time: ", time.time()-s0)
s1 = time.time()
# g = df.groupby(by='wp_type')
# g = df.groupby(by=['wp_type'])
g = df.groupby(by=['round', 'wp_type'])
print("number of groups: ", g.ngroups)
print("mindspore groupby time :", time.time()-s1)
s11 = time.time()
c = g.count()
print("mindspore groupby.count time :", time.time()-s11)
print(c)

s0 = time.time()
df = pandas.read_csv('../esea_master_dmg_demos.part1.csv')
print("pandas read_csv time: ", time.time()-s0)
s2 = time.time()
# g = df.groupby(by='wp_type')
# g = df.groupby(by=['wp_type'])
g = df.groupby(by=['round', 'wp_type'])
print("number of groups: ", g.ngroups)
print("pandas groupby time :", time.time()-s2)
s22 = time.time()
c = g.count()
print("pandas groupby.count time :", time.time()-s22)
print(c)

s0 = time.time()
df = mopd.read_csv('../esea_master_dmg_demos.part1.csv')
print("modin read_csv time: ", time.time()-s0)
s2 = time.time()
# g = df.groupby(by='wp_type')
# g = df.groupby(by=['wp_type'])
g = df.groupby(by=['round', 'wp_type'])
print("number of groups: ", g.ngroups)
print("modin[pandas backend] groupby time :", time.time()-s2)
s22 = time.time()
c = g.count()
print("modin[pandas backend] groupby.count time :", time.time()-s22)
print(c)
