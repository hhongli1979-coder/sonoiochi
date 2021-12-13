import numpy as np
from pandas.api.types import is_list_like, is_bool, is_scalar

from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc


class _BaseIndex:
    """
    The base class for indexing operations, e.g. loc and iloc.
    """

    def __init__(self, obj):
        self._backend_frame = obj.backend_frame

    def get_index_results(self, row_ids, col_ids):
        """
        Get the indexing results.

        Args:
            row_ids (np.array): The array of row ids.
            col_ids (np.array): The array of column ids.

        Returns:
            EagerFrame, the dataframe results.
        """
        result = qc.indexing(self, row_ids, col_ids)
        return result

    def _get_row_and_column_index(self, key):
        """
        Parse the key to get the row and column index separately.

        Args:
            key (Union[scalar, tuple, callable]): The index key for the dataframe.

        Returns:
            Tuple, the row and column index.
        """
        row_index, col_index = None, None

        if isinstance(key, tuple):
            if len(key) > 2:
                raise IndexError('The index key contains two many values.')

            row_index = key[0]
            if len(key) == 2:
                col_index = key[1]
        else:
            row_index = key

        return row_index, col_index

    def _is_boolean_array(self, x):
        """
        Check whether the input is a boolean array.

        Args:
            x (Union[scalar, list, slice]): The input to check.

        Returns:
            Boolean, whether the input is a boolean array or not.
        """
        return is_list_like(x) and all(map(is_bool, x))

    def _get_qc_axis(self, axis):
        if axis == 0:
            return self._backend_frame.index_from_partitions()
        elif axis == 1:
            return self._backend_frame.columns_from_partitions()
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
        row_index, col_index = self._get_row_and_column_index(key)
        if callable(row_index):
            row_index = row_index(self._backend_frame)
        if callable(col_index):
            col_index = col_index(self._backend_frame)

        row_ids, col_ids = self._get_row_and_column_ids(row_index, col_index)
        result = self.get_index_results(row_ids, col_ids)

        return result

    def _get_row_and_column_ids(self, row_index, col_index):
        """
        Convert the row/column index to a list of row/column numeric ids.
        Args:
            row_index: The row index.
            col_index: The column index.

        Returns:
            Tuple, the row and column indexing ids.
        """
        row_ids = self._get_ids_from_index(axis=0, index=row_index)
        col_ids = self._get_ids_from_index(axis=1, index=col_index)

        return row_ids, col_ids

    def _get_ids_from_index(self, axis, index):
        """
        Get the indexing ids from the loc index.

        Args:
            axis (int): The index axis.
            index (Union[scalar, list, slice]): The index value.

        Returns:
            Np.array, the loc indexing ids.
        """
        axis = self._get_qc_axis(axis)

        if self._is_boolean_array(index):
            # If the index is boolean array, Get all the ids with True labels
            ids = [x for x, val in enumerate(index) if val]
        elif isinstance(index, slice):
            # If the index is a slice, get all the index ids for the slice
            ids = axis.slice_indexer(
                index.start, index.stop, index.step
            )
            # FIXME: Reuse line 220-228 might be better
            ids = list(range(ids.stop))[ids]
        elif index is None:
            return index
        else:
            # If the index is scalar or array of labels, get corresponding index ids
            if is_scalar(index):
                index = np.array([index], dtype=axis.dtype)
            index = np.array(index, dtype=axis.dtype)
            ids = axis.get_indexer_for(index)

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
        row_index, col_index = self._get_row_and_column_index(key)
        if callable(row_index):
            row_index = row_index(self._backend_frame)
        if callable(col_index):
            col_index = col_index(self._backend_frame)

        row_ids, col_ids = self._get_row_and_column_ids(row_index, col_index)
        result = self.get_index_results(row_ids, col_ids)

        return result

    def _get_row_and_column_ids(self, row_index, col_index):
        """
        Convert the row/column index to a list of row/column numeric ids.

        Args:
            row_index (Union[int, list, slice]): The row index.
            col_index (Union[int, list, slice]): The column index.

        Returns:
            Tuple, the iloc row and column indexing ids.
        """
        row_ids = self._get_ids_from_index(axis=0, index=row_index)
        col_ids = self._get_ids_from_index(axis=1, index=col_index)

        return row_ids, col_ids

    def _get_ids_from_index(self, axis, index):
        """
        Get the indexing ids from the iloc index.

        Args:
            axis (int): The index axis.
            index (Union[int, list, slice]): The index value.

        Returns:
            Np.array, the iloc index ids.
        """
        axis = self._get_qc_axis(axis)

        if self._is_boolean_array(index):
            # If the index is boolean array, Get all the ids with True labels
            ids = [x for x, val in enumerate(index) if val]
        elif isinstance(index, slice):
            # If the index is a slice, get all the index ids for the slice
            start = index.start if index.start >= 0 else index.start + len(axis)
            end = index.stop if index.stop > 0 else index.stop + len(axis)
            step = index.step if index.step is not None else 1
            ids = []
            while start < end:
                ids.append(start)
                start += step
        elif index is None:
            return index
        else:
            # If the index is scalar or array of integers, return the integer list
            if is_scalar(index):
                index = np.array([index], dtype=axis.dtype)
            ids = list(index)

        return ids
