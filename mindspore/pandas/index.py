import numpy as np
from pandas.api.types import is_list_like, is_bool, is_scalar, is_integer

from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc


class _BaseIndex:
    """
    The base class for indexing operations, e.g. loc and iloc.
    """

    def __init__(self, obj):
        self._df = obj
        self._backend_frame = obj.backend_frame

    def get_index_results(self, row_ids, col_ids, dataframe_result=False):
        """
        Get the indexing results.

        Args:
            row_ids (np.ndarray): The array of row ids.
            col_ids (np.ndarray): The array of column ids.

        Returns:
            EagerFrame, the dataframe results.
        """
        result = qc.view(self, row_ids, col_ids, dataframe_result)
        return result

    def _get_row_and_column_loc(self, key):
        """
        Parse the key to get the row and column index separately.

        Args:
            key (Union[scalar, tuple, callable]): The index key for the dataframe.

        Returns:
            Tuple, the row and column locator.
        """
        row_loc, col_loc = slice(None), slice(None)

        if isinstance(key, tuple):
            if len(key) > 2:
                raise IndexError(f'Too many indexers, expected 1 or 2, got {len(key)}.')

            row_loc = key[0]
            if len(key) == 2:
                col_loc = key[1]
        else:
            row_loc = key

        if callable(row_loc):
            row_loc = row_loc(self._df)
        if callable(col_loc):
            col_loc = col_loc(self._df)
        return row_loc, col_loc

    def _is_boolean_array(self, x):
        """
        Check whether the input is a boolean array.

        Args:
            x (Union[scalar, list, slice]): The input to check.

        Returns:
            Boolean, whether the input is a boolean array or not.
        """
        return is_list_like(x) and all(map(is_bool, x))

    def _is_integer_slice(self, x):
        """Check if x is an integer slice

        Args:
            x (object): The object to check

        Returns:
            boolean: True if x is a slice object of int, else False
        """
        if not isinstance(x, slice):
            return False
        for val in [x.start, x.stop, x.step]:
            if not (is_integer(val) or val is None):
                return False
        return True

    def _is_integer_array(self, x):
        """Check if x is an array-like object with all elements are integer

        Args:
            x (object): The object to check

        Returns:
            boolean: True if x is an array-like object with all elements are integer, otherwise False
        """
        if not is_list_like(x):
            return False
        if not all([is_integer(i) for i in x]):
            return False
        return True

    def _get_qc_axis(self, axis):
        if axis == 0:
            return self._df.index
        elif axis == 1:
            return self._df.columns
        else:
            raise ValueError("The axis should be 0 or 1.")


class _Loc(_BaseIndex):
    """
    The class for the loc function.

    For loc, the index for row and column can be one of the following types:
        - A single label, e.g. 'a'
        - A list or array of labels, e.g. ['a', 'b', 'c'] or [True, False, True]
        - A slice object with labels, e.g. 'a':'f'
        - A callable function
    """

    def __getitem__(self, key):
        """
        Access a group of rows and columns by label(s) or boolean array.

        Args:
            key (Union[scalar, tuple, callable]): The row and column index.

        Returns:
            EagerFrame, the dataframe results.
        """
        row_loc, col_loc = self._get_row_and_column_loc(key)
        row_ids, col_ids = self._get_row_and_column_ids(row_loc, col_loc)
        if isinstance(key, list):
            dataframe_output = True
        else:
            dataframe_output = False
        result = self.get_index_results(row_ids, col_ids, dataframe_output)

        return result

    def _get_row_and_column_ids(self, row_loc, col_loc):
        """
        Convert the row/column index to a list of row/column numeric ids.
        Args:
            row_loc: The row locator.
            col_loc: The column locator.

        Returns:
            Tuple, the row and column indexing ids.
        """
        row_ids = self._get_ids_from_loc(axis=0, loc=row_loc)
        col_ids = self._get_ids_from_loc(axis=1, loc=col_loc)

        return row_ids, col_ids

    def _get_ids_from_loc(self, axis, loc):
        """
        Get the indexing ids from the loc index.

        Args:
            axis (int): The index axis.
            loc (scalar, list, slice, array): The index value.

        Returns:
            np.ndarray, the loc indexing ids.
        """
        axis = self._get_qc_axis(axis)
        if is_scalar(loc):
            loc = [loc]
        if self._is_boolean_array(loc):
            ids = np.flatnonzero(loc)
        elif isinstance(loc, slice):
            # If the index is a slice, get all the index ids for the slice
            indexer = axis.slice_indexer(
                loc.start, loc.stop, loc.step
            )
            ids = np.arange(max(indexer.start, indexer.stop))[indexer]
        else:
            ids = axis.get_indexer_for(loc)
            for i in range(len(ids)):
                if ids[i] == -1:
                    raise KeyError(f"label {loc[i]} not found in index")

        return ids


class _ILoc(_BaseIndex):
    """
    The class for the iloc function.

    For iloc, the index for row and column can be one of the following types:
        - An integer, e.g. 1
        - A list of integers, e.g. [1, 2, 3]
        - A slice object with integers, e.g. 1:3
        - A boolean array, e.g. [True, False, True]
        - A callable function
    """
    def __getitem__(self, key):
        """
        Access a group of rows and columns by integers or boolean array.

        Args:
            key (Union[int, tuple, callable]): The row and column index.

        Returns:
            EagerFrame, the dataframe results.
        """
        row_loc, col_loc = self._get_row_and_column_loc(key)
        row_ids, col_ids = self._get_row_and_column_ids(row_loc, col_loc)
        if isinstance(key, list):
            dataframe_output = True
        else:
            dataframe_output = False
        result = self.get_index_results(row_ids, col_ids, dataframe_output)

        return result

    def _get_row_and_column_ids(self, row_loc, col_loc):
        """
        Convert the row/column index to a list of row/column numeric ids.

        Args:
            row_loc (Union[int, list, slice]): The row index.
            col_loc (Union[int, list, slice]): The column index.

        Returns:
            Tuple, the iloc row and column indexing ids.
        """
        row_ids = self._get_ids_from_index(axis=0, loc=row_loc)
        col_ids = self._get_ids_from_index(axis=1, loc=col_loc)

        return row_ids, col_ids

    def _get_ids_from_index(self, axis, loc):
        """
        Get the indexing ids from the iloc index.

        Args:
            axis (int): The index axis.
            loc (int, List, slice, array): The index value.

        Returns:
            np.ndarray, the iloc index ids.
        """
        axis_len = len(self._get_qc_axis(axis))
        if is_integer(loc):
            loc = [loc]
        if self._is_boolean_array(loc):
            ids = np.flatnonzero(loc)
        elif self._is_integer_slice(loc):
            # If the index is a slice, get all the index ids for the slice
            ids = np.arange(axis_len)[loc]
        elif self._is_integer_array(loc):
            # If the index is scalar or array of integers, convert to ndarray
            ids = np.array(loc)
        else:
            raise TypeError("Cannot index by location index with a non-integer key")
        return ids
