#%%
import numpy as np

#%%
channels = 1280
batch = 16
spatial = 49
yt = np.fromfile('yt.bin', dtype=np.float32)
ytv = yt.reshape((batch*spatial,channels))

dbias = ytv.sum(axis=0)
ytv_split=yt.reshape(2,batch*spatial//2,channels)
ytv_s1 = ytv_split[0]
ytv_s2= ytv_split[1]

dbias_s1 = ytv_s1.sum(axis=0)
dbias_s2 = ytv_s2.sum(axis=0)

#%%
dbias_as1 = np.fromfile("dbias.bin", dtype=np.float32)
dbias_as2 = np.fromfile("dbias_tmp.bin",dtype=np.float32)

# %%
print(np.array_equal(dbias_s1, dbias_as1))
print(np.array_equal(dbias_s2, dbias_as2))
print(np.array_equal(dbias,dbias_s1+dbias_s2))

# %%
dbias_asum = dbias_s1 + dbias_s2
for i, x in enumerate(dbias):
    if x != dbias_asum[i]:
        print(i,x,dbias_asum[i])
# %%
ytd = ytv.astype(np.float)
dbiasd=ytd.sum(axis=0)
# %%
dbiasd[0]

#%%
err = np.sum((dbiasd - dbias) ** 2)
print(err)
err = np.sum((dbiasd - dbias_asum)** 2)
print(err)
#%%
dx_1 = np.fromfile('dx_1.bin', dtype=np.float32)
dx_4 = np.fromfile('dx_4.bin', dtype=np.float32)
for i, x in enumerate(dx_1):
    if x != dx_4[i]:
        print(i,x,dx_4[i])


# %%
