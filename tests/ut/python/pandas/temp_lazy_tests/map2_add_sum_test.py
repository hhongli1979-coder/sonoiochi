import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator
import pandas as pd
import numpy as np

def run_pandas(np_df1, np_df2):
    pd_df1 = pd.DataFrame(np_df1)
    pd_df2 = pd.DataFrame(np_df2)
    pd_df3 = pd_df1 + pd_df2
    pd_result = pd_df3.sum()
    return pd_result.to_numpy()

def run_ms_pandas(np_df1, np_df2):
    mpd_df1 = mpd.DataFrame(np_df1)
    mpd_df2 = mpd.DataFrame(np_df2)
    mpd_df3 = mpd_df1 + mpd_df2
    mpd_df4 = mpd_df3.sum()
    mpd_result = mpd.run(mpd_df4)
    return mpd_result.to_numpy()

np_data_1 = np.arange(20).reshape(4,5)
np_data_2 = np.arange(20, 40).reshape(4,5)

# test 1 - RUNNING NON_DIST MODE
mpd.config.process_mode = "batch"
mpd.config.mode = 'lazy'
mpd.config.runtime = 'local'
mpd.config.concurrency = 'multithread'

print(' *********** RUNNING NON-DIST TEST')
np.testing.assert_array_equal(run_pandas(np_data_1, np_data_2), 
                              run_ms_pandas(np_data_1, np_data_2))
print(' *********** TEST1: NON-DIST PASS')


# test 2 - RUNNING DIST MODE
mpd.config.process_mode = "batch"
mpd.config.mode = 'lazy'
mpd.config.runtime = 'dist'
mpd.config.concurrency = 'ray'

print(' *********** RUNNING DIST RAY TEST')
np.testing.assert_array_equal(run_pandas(np_data_1, np_data_2), 
                              run_ms_pandas(np_data_1, np_data_2))
print(' *********** TEST2: RAY TEST PASS')
