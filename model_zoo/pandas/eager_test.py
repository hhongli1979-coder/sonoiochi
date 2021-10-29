import mindspore.pandas as pd

df = pd.read_csv('big1-1-1.csv')
df = df.mean()
print(df)

