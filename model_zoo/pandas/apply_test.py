import pandas
import time
import numpy as np

import mindspore.pandas as pd
from mindspore.pandas.backend.eager import EagerFrame, Partition

# Initialize a dataframe for testing
pandas_df = pandas.DataFrame(np.random.randint(0, 100, (10, 10)))
partition = Partition(pandas_df, (0, 0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
output_frame = EagerFrame(np.array([[partition]]))
backend_frame = output_frame.repartition((5, 5))
df = pd.DataFrame(backend_frame=backend_frame)

"""Test np.sqrt on axis 0"""
sqrt_df = df.apply(np.sqrt, axis=0)
assert pandas_df.apply(np.sqrt, axis=0).equals(sqrt_df.backend_frame.to_pandas()), "Assertion Failed: np.sqrt, axis=0"

"""Test np.sum on axis 0"""
sum_df_0 = df.apply(np.sum, axis=0)
assert pandas_df.apply(np.sum, axis=0).equals(sum_df_0), "Assertion Failed: np.sum, axis=0"

"""Test np.sum on axis 1"""
sum_df_1 = df.apply(np.sum, axis=1)
assert pandas_df.apply(np.sum, axis=1).equals(sum_df_1), "Assertion Failed: np.sum, axis=1"

"""Speed Test"""
print("Speed Test")
num_rows, num_cols = 20000000, 20
pandas_df = pandas.DataFrame(np.random.randint(0, 100, (10, 10)))
partition = Partition(pandas_df, (0, 0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
output_frame = EagerFrame(np.array([[partition]]))
backend_frame = output_frame.repartition((5, 5))
df = pd.DataFrame(backend_frame=backend_frame)

print(f"Test np.sqrt(axis=1) on dataframe of size ({num_rows}, {num_cols}")
s1 = time.perf_counter()
sqrt_df = df.apply(np.sqrt, axis=1)
e1 = time.perf_counter()
s2 = time.perf_counter()
sqrt_df_pandas = pandas_df.apply(np.sqrt, axis=1)
e2 = time.perf_counter()
assert sqrt_df_pandas.equals(sqrt_df.backend_frame.to_pandas())
print(f"ms pandas: {e1-s1}")
print(f"original pandas: {e2-s2}")

print(f"Test np.sqrt(axis=0) on dataframe of size ({num_rows}, {num_cols})")
s1 = time.perf_counter()
sqrt_df = df.apply(np.sqrt, axis=0)
e1 = time.perf_counter()
s2 = time.perf_counter()
sqrt_df_pandas = pandas_df.apply(np.sqrt, axis=0)
e2 = time.perf_counter()
assert sqrt_df_pandas.equals(sqrt_df.backend_frame.to_pandas())
print(f"ms pandas: {e1-s1}")
print(f"original pandas: {e2-s2}")
