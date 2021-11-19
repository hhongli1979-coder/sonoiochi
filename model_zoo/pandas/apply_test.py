import pandas
import time
import numpy as np
import unittest

import mindspore.pandas as pd
from mindspore.pandas.backend.eager import EagerFrame, Partition


class TestApply(unittest.TestCase):
    def setUp(self) -> None:
        pandas_df = pandas.DataFrame([[1, 2, 3, 4],
                                      [2, 4, 6, 8],
                                      [3, 6, 9, 12],
                                      [4, 8, 12, 16],
                                      [5, 10, 15, 20],
                                      [6, 12, 18, 24]], columns=['A', 'B', 'C', 'D'])
        partition = Partition(pandas_df, (0, 0), num_rows=len(pandas_df), num_cols=len(pandas_df.columns))
        output_frame = EagerFrame(np.array([[partition]]))
        backend_frame = output_frame.repartition((2, 2))
        self.pandas_df = pandas_df
        self.df = pd.DataFrame(backend_frame=backend_frame)

    def tearDown(self) -> None:
        return None

    def test_numpy_universal(self):
        """Test np.sqrt"""
        new_df = self.df.apply(np.sqrt)
        self.assertTrue(self.pandas_df.apply(np.sqrt).equals(new_df.backend_frame.to_pandas()))

    def test_numpy_reduce(self):
        """Test reducing function of either axis"""
        result = self.df.apply(np.sum, axis=0)
        self.assertTrue(self.pandas_df.apply(np.sum, axis=0).equals(result))

        result = self.df.apply(np.sum, axis=1)
        self.assertTrue(self.pandas_df.apply(np.sum, axis=1).equals(result))

    def test_lambda_listlike(self):
        """Test lambda function with result in Series"""
        result = self.df.apply(lambda x: [1, 2], axis=1)
        self.assertTrue(self.pandas_df.apply(lambda x: [1, 2], axis=1).equals(result))

    def test_result_type_expand(self):
        """Test result_type='expand'"""
        new_df = self.df.apply(lambda x: [1, 2], axis=1, result_type="expand")
        self.assertTrue(self.pandas_df.apply(lambda x: [1, 2], axis=1, result_type="expand").
                        equals(new_df.backend_frame.to_pandas()))

    def test_lambda_series_with_index(self):
        new_df = self.df.apply(lambda x: pandas.Series([1, 2], index=['foo', 'bar']), axis=1)
        self.assertTrue(self.pandas_df.apply(lambda x: pandas.Series([1, 2], index=['foo', 'bar']), axis=1).
                        equals(new_df.backend_frame.to_pandas()))

    def test_string_function(self):
        result = self.df.apply("sum", axis=0)
        self.assertTrue(self.pandas_df.apply("sum", axis=0).to_frame().equals(result.backend_frame.to_pandas()))

    def test_list_function(self):
        new_df = self.df.apply(["cumsum", np.sqrt], axis=0)
        self.assertTrue(self.pandas_df.apply(["cumsum", np.sqrt], axis=0).equals(new_df.backend_frame.to_pandas()))


if __name__ == "__main__":
    unittest.main()
