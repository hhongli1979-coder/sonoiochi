import sys

import pandas as pd

csv_file = sys.argv[1]

df = pd.read_csv(csv_file)

print(df[['Op Name', 'OP Type', 'Task Duration(us)']])
