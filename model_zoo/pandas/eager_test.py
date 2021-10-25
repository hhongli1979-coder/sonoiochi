import mindspore.pandas as pd

df = pd.read_csv('test.csv')
print(df)
df = df.mean()
print(df)