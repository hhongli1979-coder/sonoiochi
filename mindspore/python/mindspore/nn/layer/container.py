# Copyright 2020-2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""container"""
from __future__ import absolute_import

import logging
import operator
from collections import OrderedDict, abc
from collections.abc import Iterable, Iterator
from abc import abstractmethod
from typing import Any, Optional

from mindspore.nn.cell import Cell
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor

__all__ = ['SequentialCell', 'CellList', 'CellDict', 'ParameterList', 'ParameterDict']


def _valid_index(cell_num, index, op_name=None):
    """Internal function, used to detect the value and type of index."""
    msg_prefix = f"For '{op_name}', the" if op_name else "The"
    if not isinstance(index, int):
        raise TypeError(f"{msg_prefix} type of 'index' must be int, but got {type(index).__name__}.")
    if not -cell_num <= index < cell_num:
        raise IndexError(f"{msg_prefix} value of 'index' must be a number in range [{-cell_num}, {cell_num}), "
                         f"but got {index}.")
    return index % cell_num


def _valid_index_for_inserting(cell_num, index, op_name=None):
    """
    Internal function, used to detect the value and type of index for inserting Cell in
    SequentialCell or CellList.
    """
    msg_prefix = f"For '{op_name}', the" if op_name else "The"
    if not isinstance(index, int):
        raise TypeError(f"{msg_prefix} type of 'index' must be int, but got {type(index).__name__}.")
    if not -cell_num <= index <= cell_num:
        raise IndexError(f"{msg_prefix} value of 'index' must be a number in range [{-cell_num}, {cell_num}], "
                         f"but got {index}.")
    return index % cell_num if (cell_num != 0 and index != cell_num) else index


def _valid_cell(cell, op_name=None):
    """Internal function, used to check whether the input cell is a subclass of Cell."""
    if issubclass(cell.__class__, Cell):
        return True
    msg_prefix = f"For '{op_name}'," if op_name else ""
    raise TypeError(f'{msg_prefix} each cell must be subclass of Cell, but got {type(cell).__name__}.')


def _get_prefix_and_index(cells):
    """get prefix and index of parameter name in sequential cell or cell list."""
    prefix = ""
    index = 0
    if not cells:
        return prefix, index

    cell_list = list(cells.items())
    first_param, first_key = None, None
    second_param, second_key = None, None
    for key, cell in cell_list:
        try:
            _, param = next(cell.parameters_and_names())
        except StopIteration:
            continue
        if first_param is None:
            first_param = param
            first_key = key
            continue
        second_param = param
        second_key = key
        break

    if first_param is None:
        return prefix, index

    split_names = first_param.name.split(".")
    for idx, name in enumerate(split_names):
        if name == first_key:
            prefix = ".".join(split_names[:idx])
            prefix = prefix + "." if prefix else prefix
            index = idx
            if second_param is not None and second_param.name.split(".")[idx] == second_key:
                break
    return prefix, index


def _get_param_container_prefix(cell):
    """
    This method is used to get the prefix of an existing parameter in the parameter container.
    Ensure that subsequent parameters added to the container also have the same prefix as the existing
    parameters, otherwise the parameter.name will be inconsistent with the name returned by the
    parameters_and_names interface. However, this method cannot handle the scenario where the
    parameter container is empty.
    """
    prefix = ""
    if cell is None:
        return prefix

    first_param, first_key = None, None
    # pylint: disable=W0212
    for key, param in cell._params.items():
        if param is not None:
            first_param = param
            first_key = key
            break

    if first_param is None:
        return prefix

    split_names = first_param.name.split(".")
    for idx, name in enumerate(split_names):
        if name == first_key:
            prefix = ".".join(split_names[:idx])
            prefix = prefix + "." if prefix else prefix
    return prefix


class _CellListBase:
    """
    An interface for base the Cell as list.

    The sequential Cell may be iterated using the construct method using for-in statement.
    But there are some scenarios that the construct method built-in does not fit.
    For convenience, we provide an interface that indicates the sequential
    Cell may be interpreted as list of Cells, so it can be accessed using
    iterator or subscript when a sequential Cell instantiate is accessed
    by iterator or subscript, it will be interpreted as a list of Cells.
    """

    def __init__(self):
        """Initialize _CellListBase."""
        self.__cell_as_list__ = True

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, index):
        pass

    def construct(self):
        raise NotImplementedError


class SequentialCell(Cell):
    """
    Sequential Cell container. For more details about Cell, please refer to
    `Cell <https://www.mindspore.cn/docs/en/master/api_python/nn/mindspore.nn.Cell.html#mindspore.nn.Cell>`_.

    A list of Cells will be added to it in the order they are passed in the constructor.
    Alternatively, an ordered dict of cells can also be passed in.

    Args:
        args (list, OrderedDict): List or OrderedDict of subclass of Cell.

    Inputs:
        - **x** (Tensor) - Tensor with shape according to the first Cell in the sequence.

    Outputs:
        Tensor, the output Tensor with shape depending on the input `x` and defined sequence of Cells.

    Raises:
        TypeError: If the type of the `args` is not list or OrderedDict.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> from mindspore import Tensor, nn
        >>> import numpy as np
        >>>
        >>> conv = nn.Conv2d(3, 2, 3, pad_mode='valid', weight_init="ones")
        >>> relu = nn.ReLU()
        >>> seq = nn.SequentialCell([conv, relu])
        >>> x = Tensor(np.ones([1, 3, 4, 4]), dtype = mindspore.float32)
        >>> output = seq(x)
        >>> print(output)
        [[[[27. 27.]
           [27. 27.]]
          [[27. 27.]
           [27. 27.]]]]
        >>> from collections import OrderedDict
        >>> d = OrderedDict()
        >>> d["conv"] = conv
        >>> d["relu"] = relu
        >>> seq = nn.SequentialCell(d)
        >>> x = Tensor(np.ones([1, 3, 4, 4]), dtype=mindspore.float32)
        >>> output = seq(x)
        >>> print(output)
        [[[[27. 27.]
           [27. 27.]]
          [[27. 27.]
           [27. 27.]]]]
    """

    def __init__(self, *args):
        """Initialize SequentialCell."""
        super(SequentialCell, self).__init__()
        self._is_dynamic_name = []
        if len(args) == 1:
            cells = args[0]
            if isinstance(cells, Cell):
                cell = cells
                self.insert_child_to_cell(str(0), cell)
                cell.update_parameters_name(str(0) + ".")
                self._is_dynamic_name.append(True)
            elif isinstance(cells, list):
                for index, cell in enumerate(cells):
                    self.insert_child_to_cell(str(index), cell)
                    cell.update_parameters_name(str(index) + ".")
                    self._is_dynamic_name.append(True)
            elif isinstance(cells, OrderedDict):
                for name, cell in cells.items():
                    self.insert_child_to_cell(name, cell)
                    cell.update_parameters_name(name + ".")
                    self._is_dynamic_name.append(False)
            else:
                raise TypeError(f"For '{self.__class__.__name__}', the 'args[0]' must be Cell, list or orderedDict, "
                                f"but got {type(cells).__name__}")
        else:
            for index, cell in enumerate(args):
                self.insert_child_to_cell(str(index), cell)
                cell.update_parameters_name(str(index) + ".")
                self._is_dynamic_name.append(True)
        self.cell_list = list(self._cells.values())

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.__class__(
                OrderedDict(list(self._cells.items())[index]))
        index = _valid_index(len(self), index, self.__class__.__name__)
        return list(self._cells.values())[index]

    def __setitem__(self, index, cell):
        cls_name = self.__class__.__name__
        if _valid_cell(cell, cls_name):
            prefix, _ = _get_prefix_and_index(self._cells)
            index = _valid_index(len(self), index, cls_name)
            key = list(self._cells.keys())[index]
            self._cells[key] = cell
            cell.update_parameters_name(prefix + key + ".")
            self.cell_list = list(self._cells.values())

    # pylint: disable=E0203
    def __delitem__(self, index):
        cls_name = self.__class__.__name__
        if isinstance(index, int):
            index = _valid_index(len(self), index, cls_name)
            key = list(self._cells.keys())[index]
            del self._cells[key]
            del self._is_dynamic_name[index]
        elif isinstance(index, slice):
            keys = list(self._cells.keys())[index]
            for key in keys:
                del self._cells[key]
            del self._is_dynamic_name[index]
        else:
            raise TypeError(f"For '{cls_name}', the type of index must be int type or slice type, "
                            f"but got {type(index).__name__}")
        prefix, key_index = _get_prefix_and_index(self._cells)
        temp_dict = OrderedDict()
        for idx, key in enumerate(self._cells.keys()):
            cell = self._cells[key]
            if self._is_dynamic_name[idx]:
                for _, param in cell.parameters_and_names():
                    param.name = prefix + str(idx) + "." + ".".join(param.name.split(".")[key_index + 1:])
                temp_dict[str(idx)] = cell
            else:
                temp_dict[key] = cell
        self._cells = temp_dict
        self.cell_list = list(self._cells.values())

    def __setattr__(self, name, value):
        from mindspore.common.recompute import _RecomputeCell
        if isinstance(value, _RecomputeCell):
            # RecomputeCell should not be executed
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    def __bool__(self):
        return len(self._cells) != 0

    def __len__(self):
        return len(self._cells)

    def set_grad(self, flag=True):
        self.requires_grad = flag
        for cell in self._cells.values():
            cell.set_grad(flag)

    def append(self, cell):
        """
        Appends a given Cell to the end of the list.

        Args:
            cell(Cell): The Cell to be appended.

        Examples:
            >>> import mindspore
            >>> from mindspore import Tensor, nn
            >>> import numpy as np
            >>>
            >>> conv = nn.Conv2d(3, 2, 3, pad_mode='valid', weight_init="ones")
            >>> bn = nn.BatchNorm2d(2)
            >>> relu = nn.ReLU()
            >>> seq = nn.SequentialCell([conv, bn])
            >>> seq.append(relu)
            >>> x = Tensor(np.ones([1, 3, 4, 4]), dtype=mindspore.float32)
            >>> output = seq(x)
            >>> print(output)
            [[[[26.999863 26.999863]
               [26.999863 26.999863]]
              [[26.999863 26.999863]
               [26.999863 26.999863]]]]
        """
        if _valid_cell(cell, self.__class__.__name__):
            prefix, _ = _get_prefix_and_index(self._cells)
            cell.update_parameters_name(prefix + str(len(self)) + ".")
            self._is_dynamic_name.append(True)
            self._cells[str(len(self))] = cell
        self.cell_list = list(self._cells.values())

    def construct(self, input_data):
        for cell in self.cell_list:
            input_data = cell(input_data)
        return input_data

    def _insert(self, index, cell):
        """
        Inserts a given Cell before a given index in the list.

        Args:
            index(int): The Insert index in the CellList.
            cell(Cell): The Cell to be inserted.
        """
        cls_name = self.__class__.__name__
        idx = _valid_index_for_inserting(len(self), index, cls_name)
        _valid_cell(cell, cls_name)
        length = len(self)
        prefix, key_index = _get_prefix_and_index(self._cells)
        while length > idx:
            if self._auto_prefix:
                tmp_cell = self._cells[str(length - 1)]
                for _, param in tmp_cell.parameters_and_names():
                    param.name = f'{prefix}{str(length)}{"."}{".".join(param.name.split(".")[key_index + 1:])}'
            self._cells[str(length)] = self._cells[str(length - 1)]
            length -= 1
        self._cells[str(idx)] = cell
        if self._auto_prefix:
            cell.update_parameters_name(prefix + str(idx) + ".")
        self.cell_list = list(self._cells.values())
        self._is_dynamic_name.insert(index, True)


class CellList(_CellListBase, Cell):
    """
    Holds Cells in a list. For more details about Cell, please refer to
    `Cell <https://www.mindspore.cn/docs/en/master/api_python/nn/mindspore.nn.Cell.html#mindspore.nn.Cell>`_.

    CellList can be used like a regular Python list, the Cells it contains have been initialized and
    the types of Cells it contains can not be CellDict.
    Unlike the SequentialCell, the cells in CellList are not connected.

    Args:
        args (list, optional): List of subclass of Cell.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>>
        >>> conv = ms.nn.Conv2d(100, 20, 3)
        >>> bn = ms.nn.BatchNorm2d(20)
        >>> relu = ms.nn.ReLU()
        >>> cell_ls = ms.nn.CellList([bn])
        >>> cell_ls.insert(0, conv)
        >>> cell_ls.append(relu)
        >>> cell_ls.extend([relu, relu])
        >>> cell_ls_3 = cell_ls[3]
        >>> input1 = ms.Tensor(np.ones([2, 3]), ms.float32)
        >>> output = cell_ls_3(input1)
        >>> print(output)
        [[1. 1. 1.]
        [1. 1. 1.]]
    """

    def __init__(self, *args, **kwargs):
        """Initialize CellList."""
        auto_prefix = kwargs["auto_prefix"] if "auto_prefix" in kwargs.keys() else True
        _CellListBase.__init__(self)
        Cell.__init__(self, auto_prefix)
        if len(args) == 1:
            self.extend(args[0])

    def __getitem__(self, index):
        cls_name = self.__class__.__name__
        if isinstance(index, slice):
            return CellList(list(self._cells.values())[index])
        if isinstance(index, int):
            index = _valid_index(len(self), index, cls_name)
            return self._cells[str(index)]
        raise TypeError(f"For '{cls_name}', the type of 'index' must be int or slice, "
                        f"but got {type(index).__name__}.")

    def __setitem__(self, index, cell):
        cls_name = self.__class__.__name__
        if not isinstance(index, int) and _valid_cell(cell, cls_name):
            raise TypeError(f"For '{cls_name}', the type of 'index' must be int, "
                            f"but got {type(index).__name__}.")
        index = _valid_index(len(self), index, cls_name)
        if self._auto_prefix:
            prefix, _ = _get_prefix_and_index(self._cells)
            cell.update_parameters_name(prefix + str(index) + ".")
        self._cells[str(index)] = cell

    # pylint: disable=E0203
    def __delitem__(self, index):
        cls_name = self.__class__.__name__
        if isinstance(index, int):
            index = _valid_index(len(self), index, cls_name)
            del self._cells[str(index)]
        elif isinstance(index, slice):
            keys = list(self._cells.keys())[index]
            for key in keys:
                del self._cells[key]
        else:
            raise TypeError(f"For '{cls_name}', the type of 'index' must be int or slice, "
                            f"but got {type(index).__name__}.")
        # adjust orderedDict
        prefix, key_index = _get_prefix_and_index(self._cells)
        temp_dict = OrderedDict()
        for idx, cell in enumerate(self._cells.values()):
            if self._auto_prefix:
                for _, param in cell.parameters_and_names():
                    param.name = prefix + str(idx) + "." + ".".join(param.name.split(".")[key_index + 1:])
            temp_dict[str(idx)] = cell
        self._cells = temp_dict

    def __bool__(self):
        return len(self._cells) != 0

    def __len__(self):
        return len(self._cells)

    def __iter__(self):
        return iter(self._cells.values())

    def __iadd__(self, cells):
        self.extend(cells)
        return self

    def insert(self, index, cell):
        """
        Inserts a given Cell before a given index in the list.

        Args:
            index(int): The Insert index in the CellList.
            cell(Cell): The Cell to be inserted.
        """
        cls_name = self.__class__.__name__
        idx = _valid_index_for_inserting(len(self), index, cls_name)
        _valid_cell(cell, cls_name)
        length = len(self)
        prefix, key_index = _get_prefix_and_index(self._cells)
        while length > idx:
            if self._auto_prefix:
                tmp_cell = self._cells[str(length - 1)]
                for _, param in tmp_cell.parameters_and_names():
                    param.name = prefix + str(length) + "." + ".".join(param.name.split(".")[key_index + 1:])
            self._cells[str(length)] = self._cells[str(length - 1)]
            length -= 1
        self._cells[str(idx)] = cell
        if self._auto_prefix:
            cell.update_parameters_name(prefix + str(idx) + ".")

    def extend(self, cells):
        """
        Appends Cells from a Python iterable to the end of the list.

        Args:
            cells(list): The Cells to be extended, the types of Cells can not be CellDict.

        Raises:
            TypeError: If the argument cells are not a list of Cells.
        """
        cls_name = self.__class__.__name__
        if not isinstance(cells, list):
            raise TypeError(f"For '{cls_name}', the new cells wanted to append "
                            f"should be instance of list, but got {type(cells).__name__}.")
        prefix, _ = _get_prefix_and_index(self._cells)
        for cell in cells:
            if isinstance(cell, CellDict):
                raise TypeError(f"For '{cls_name}', the type of cell can not be CellDict, "
                                f"but got {type(cell).__name__}.")
            if _valid_cell(cell, cls_name):
                if self._auto_prefix:
                    cell.update_parameters_name(prefix + str(len(self)) + ".")
                self._cells[str(len(self))] = cell
        return self

    def append(self, cell):
        """
        Appends a given Cell to the end of the list.

        Args:
            cell(Cell): The subcell to be appended.
        """
        if _valid_cell(cell, self.__class__.__name__):
            if self._auto_prefix:
                prefix, _ = _get_prefix_and_index(self._cells)
                cell.update_parameters_name(prefix + str(len(self)) + ".")
            self._cells[str(len(self))] = cell

    def set_grad(self, flag=True):
        self.requires_grad = flag
        for cell in self._cells.values():
            cell.set_grad(flag)

    def construct(self, *inputs):
        raise NotImplementedError


class _CellDictBase:
    """
    An interface for base the Cell as dict.

    The sequential Cell may be iterated using the construct method using for-in statement.
    But there are some scenarios that the construct method built-in does not fit.
    For convenience, we provide an interface that indicates the sequential
    Cell may be interpreted as dict of Cells, so it can be accessed using
    key when a sequential Cell instantiate is accessed by key,
    it will be interpreted as a dict of Cells.
    """

    def __init__(self):
        """Initialize _CellDictBase."""
        self.__cell_as_dict__ = True

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, index):
        pass

    def construct(self):
        raise NotImplementedError


class CellDict(_CellDictBase, Cell):
    """
    Holds Cells in a dictionary. For more details about `Cell` , please refer to :class:`mindspore.nn.Cell` .

    `CellDict` can be used like a regular Python dictionary.

    Args:
        args (iterable, optional): An iterable of key-value pairs of (key, Cell), the type of key-value pairs is
                                   (string, Cell); Or a mapping(dictionary) from string to Cell.
                                   The type of Cell can not be CellDict, CellList or SequentialCell.
                                   The key can not be same with the attributes of class Cell, can not contain '.',
                                   can not be an empty string.
                                   The key of type string is used to search corresponding Cell in the CellDict.
        kwargs (dict): Reserved for keyword argument to be expanded.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import collections
        >>> from collections import OrderedDict
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, nn
        >>>
        >>> cell_dict = nn.CellDict({'conv': nn.Conv2d(10, 6, 5),
        ...                          'relu': nn.ReLU(),
        ...                          'max_pool2d': nn.MaxPool2d(kernel_size=4, stride=4)})
        >>> print(len(cell_dict))
        3
        >>> cell_dict.clear()
        >>> print(len(cell_dict))
        0
        >>> ordered_cells = OrderedDict([('conv', nn.Conv2d(10, 6, 5, pad_mode='valid')),
        ...                              ('relu', nn.ReLU()),
        ...                              ('max_pool2d', nn.MaxPool2d(kernel_size=2, stride=2))])
        >>> cell_dict.update(ordered_cells)
        >>> x = Tensor(np.ones([1, 10, 6, 10]), ms.float32)
        >>> for cell in cell_dict.values():
        ...     x = cell(x)
        >>> print(x.shape)
        (1, 6, 1, 3)
        >>> x = Tensor(np.ones([1, 10, 6, 10]), ms.float32)
        >>> for item in cell_dict.items():
        ...     x = item[1](x)
        >>> print(x.shape)
        (1, 6, 1, 3)
        >>> print(cell_dict.keys())
        odict_keys(['conv', 'relu', 'max_pool2d'])
        >>> pop_cell = cell_dict.pop('conv')
        >>> x = Tensor(np.ones([1, 10, 6, 5]), ms.float32)
        >>> x = pop_cell(x)
        >>> print(x.shape)
        (1, 6, 2, 1)
        >>> print(len(cell_dict))
        2
    """

    def __init__(self, *args, **kwargs):
        """Initialize CellDict."""
        auto_prefix = kwargs["auto_preifx"] if "auto_prefix" in kwargs.keys() else True
        _CellDictBase.__init__(self)
        Cell.__init__(self, auto_prefix)
        if len(args) == 1:
            self.update(args[0])

    def __getitem__(self, key):
        return self._cells[key]

    def __setitem__(self, key, cell):
        self._validate_key(key)
        self._validate_cell_type(cell)
        self._update_cell_para_name(key, cell)
        self._cells[key] = cell

    def __delitem__(self, key):
        del self._cells[key]

    def __setattr__(self, name, value):
        from mindspore.common.recompute import _RecomputeCell
        if isinstance(value, _RecomputeCell):
            # RecomputeCell should not be executed
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    def __len__(self):
        return len(self._cells)

    def __iter__(self):
        return iter(self._cells)

    def __contains__(self, key):
        return key in self._cells

    def _validate_key(self, key):
        """validate key."""
        cls_name = self.__class__.__name__
        if not isinstance(key, str):
            raise TypeError(f"For '{cls_name}', the type of key should be string "
                            f"but got {type(key).__name__}.")
        if hasattr(self, key) and key not in self._cells:
            raise KeyError(f"For '{cls_name}', the key can not be same with the attributes of Cell, "
                           f"but got key {key}.")
        if '.' in key:
            raise KeyError(f"For '{cls_name}', key can not contain \".\", "
                           f"but got key {key}")
        if key == '':
            raise KeyError(f"For '{cls_name}', key can not be empty string \"\", "
                           f"but got key {key}")

    def _validate_cell_type(self, cell):
        """validate cell type."""
        cls_name = self.__class__.__name__
        if cell is None:
            raise TypeError(f"For '{cls_name}', cell can not be None.")
        if not isinstance(cell, Cell):
            raise TypeError(f"For '{cls_name}', the type of cell should be Cell, "
                            f"but got {type(cell).__name__}.")
        if isinstance(cell, (CellDict, CellList, SequentialCell)):
            raise TypeError(f"For '{cls_name}', the type of cell can not be CellDict, CellList or SequentialCell, "
                            f"but got {type(cell).__name__}.")

    def _update_cell_para_name(self, key, cell):
        """update cell para name."""
        if self._auto_prefix:
            prefix, _ = _get_prefix_and_index(self._cells)
            cell.update_parameters_name(prefix + key + ".")

    def clear(self):
        """
        Remove all Cells from the CellDict.
        """
        return self._cells.clear()

    def pop(self, key):
        """
        Remove key from the CellDict and return its cell.

        Args:
            key (str): key to pop from the CellDict.

        Raises:
            KeyError: If `key` not exist in CellDict when attempt to access cell.
        """
        value = self[key]
        del self[key]
        return value

    def keys(self):
        """
        Return an iterable of the CellDict keys.

        Returns:
            An iterable object.
        """
        return self._cells.keys()

    def values(self):
        """
        Return an iterable of the CellDict values.

        Returns:
            An iterable object.
        """
        return self._cells.values()

    def items(self):
        """
        Return an iterable of the CellDict key-value pairs.

        Returns:
            An iterable object.
        """
        return self._cells.items()

    def update(self, cells):
        """
        Update the CellDict by overwriting the existing keys with the key-value pairs from a mapping or an iterable.

        Args:
            cells (iterable): An iterable of key-value pairs of (key, Cell), the type of key-value pairs is
                              (string, Cell); Or a mapping(dictionary) from string to Cell.
                              The type of Cell can not be CellDict, CellList or SequentialCell.
                              The key can not be same with the attributes of class Cell, can not contain '.',
                              can not be an empty string.

        Note:
            If the `cells` is a CellDict, an OrderedDict or an iterable containing key-value pairs,
            the order of newly added elements is maintained.

        Raises:
            TypeError: If `cells` is not an iterable object.
            TypeError: If key-value pairs in `cells` are not iterable objects.
            ValueError: If the length of key-value pairs in `cells` is not 2.
            TypeError: If the cell in `cells` is None.
            TypeError: If the type of cell in `cells` is not Cell.
            TypeError: If the type of cell in `cells` is CellDict, CellList or SequentialCell.
            TypeError: If the type of key in `cells` is not string.
            KeyError: If the key in `cells` is same with the attributes of class Cell.
            KeyError: If the key in `cells` contain ".".
            KeyError: If the key in `cells` is an empty string.
        """
        if not isinstance(cells, abc.Iterable):
            raise TypeError("CellDict.update() should be called with an "
                            "iterable of key-value pairs, but got " +
                            type(cells).__name__)
        if isinstance(cells, (OrderedDict, CellDict, abc.Mapping)):
            for key, cell in cells.items():
                self[key] = cell
        else:
            for id, k_v in enumerate(cells):
                if not isinstance(k_v, abc.Iterable):
                    raise TypeError("CellDict update sequence element "
                                    "#" + str(id) + " should be Iterable; but got " +
                                    type(k_v).__name__)
                if len(k_v) != 2:
                    raise ValueError("CellDict update sequence element "
                                     "#" + str(id) + ", length should be 2; but has length " +
                                     str(len(k_v)))
                self[k_v[0]] = k_v[1]

    def construct(self, *inputs):
        raise NotImplementedError


class ParameterList(Cell):
    r"""Holds parameters in a list.

    :class:`~mindspore.nn.ParameterList` can be used like a regular Python
    list, but Tensors that are :class:`~mindspore.Parameter` are properly registered,
    and will be visible by all :class:`~mindspore.nn.Cell` methods.

    Note that the constructor, assigning an element of the list, the
    :meth:`~mindspore.nn.ParameterList.append` method and the :meth:`~mindspore.nn.ParameterList.extend`
    method will convert any :class:`~mindspore.Tensor` into :class:`~mindspore.Parameter`.

    Args:
        Iterator[Parameter] (iterable, optional): an iterable of elements to add to the list.
    """

    def __init__(self, values: Optional[Iterable[Any]] = None):
        super().__init__()
        self._size = 0
        if values is None or not values:
            logging.warning("Initializing ParameterList with an empty iterable object may cause the parameter.name "
                            "attribute to be inconsistent with the name returned by the parameters_and_names "
                            "interface. It is recommended to put the parameter into a python list and then "
                            "initialize ParameterList with a non-empty list.")
        if values is not None:
            self += values

    def _get_abs_string_index(self, idx):
        """Get the absolute index for the list of modules."""
        idx = operator.index(idx)
        if not -len(self) <= idx < len(self):
            raise IndexError(f"index {idx} is out of range")
        if idx < 0:
            idx += len(self)
        return str(idx)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            start, stop, step = idx.indices(len(self))
            out = self.__class__()
            for i in range(start, stop, step):
                out.append(self[i])
            return out
        idx = self._get_abs_string_index(idx)
        return getattr(self, str(idx))

    def __setitem__(self, idx: int, param: Any):
        idx = self._get_abs_string_index(idx)
        if isinstance(param, Tensor) and not isinstance(param, Parameter):
            param = Parameter(param)
        # The parameters of mindspore have a name attribute, which is used as a key to save the weight.
        # To ensure that parameter.name and the name returned by the parameters_and_names interface are consistent,
        # use this internal method to obtain the prefix of the parameter.
        prefix = _get_param_container_prefix(self)
        if prefix and not param.name.startswith(prefix):
            param.name = prefix + str(idx)
        return setattr(self, str(idx), param)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[Any]:
        return iter(self[i] for i in range(len(self)))

    def __iadd__(self, parameters: Iterable[Any]):
        return self.extend(parameters)

    def __dir__(self):
        keys = super().__dir__()
        keys = [key for key in keys if not key.isdigit()]
        return keys

    def append(self, value: Any):
        """Append a given value at the end of the list.

        Args:
            value (Any): value to append
        """
        new_idx = len(self)
        self._size += 1
        self[new_idx] = value
        return self

    def extend(self, values: Iterable[Any]):
        """Append values from a Python iterable to the end of the list.

        Args:
            values (iterable): iterable of values to append
        """
        # Tensor is an iterable but we never want to unpack it here
        if not isinstance(values, abc.Iterable) or isinstance(
                values, Tensor
        ):
            raise TypeError(
                "ParameterList.extend should be called with an "
                "iterable, but got " + type(values).__name__
            )
        for value in values:
            self.append(value)
        return self

    def extend_repr(self):
        child_lines = []
        for k, p in enumerate(self):
            if isinstance(p, Parameter):
                size_str = "x".join(str(size) for size in p.shape)
                # TODO: We can get tensor device address after pynative team complete tensor device refactor.
                device_str = ""
                parastr = "Parameter containing: [{} of size {}{}]".format(
                    p.dtype,
                    size_str,
                    device_str,
                )
                child_lines.append("  (" + str(k) + "): " + parastr)
            else:
                child_lines.append(
                    "  (" + str(k) + "): Object of type: " + type(p).__name__
                )

        tmpstr = "\n".join(child_lines)
        return tmpstr

    def __call__(self, *args, **kwargs):
        raise RuntimeError("ParameterList should not be called.")


class ParameterDict(Cell):
    r"""Holds parameters in a dictionary.

    ParameterDict can be indexed like a regular Python dictionary, and parameters it
    contains can be properly registered, and will be visible by all Cell methods.
    Other objects are treated as would be done by a regular Python dictionary

    :class:`~mindspore.nn.ParameterDict` is an **ordered** dictionary.
    :meth:`~mindspore.nn.ParameterDict.update` with other unordered mapping
    types (e.g., Python's plain ``dict``) does not preserve the order of the
    merged mapping. On the other hand, ``OrderedDict`` or another :class:`~mindspore.nn.ParameterDict`
    will preserve their ordering.

    Note that the constructor, assigning an element of the dictionary and the
    :meth:`~mindspore.nn.ParameterDict.update` method will convert any :class:`~mindspore.Tensor` into
    :class:`~mindspore.Parameter`.

    Args:
        values (iterable, optional): a mapping (dictionary) of
            (string : Any) or an iterable of key-value pairs
            of type (string, Any)

    Example::
        import mindspore
        import mindspore.nn as nn

        class ExampleNet(nn.Cell):
            def __init__(self) -> None:
                super().__init__()
                self.params_dict = nn.ParameterDict(
                    {
                        "left": mindspore.Parameter([[1, 2], [3, 4]]),
                        "right": mindspore.Parameter([[3, 4], [5, 6]]),
                    }
                )

            def construct(self, x, choice):
                x = self.params_dict[choice].mm(x)
                return x
    """

    def __init__(self, parameters: Any = None):
        super().__init__()
        self._keys: dict[str, None] = {}
        if parameters is None or not parameters:
            logging.warning("Initializing ParameterDict with an empty iterable object may cause the parameter.name "
                            "attribute to be inconsistent with the name returned by the parameters_and_names "
                            "interface. It is recommended to put the parameter into a python dict and then "
                            "initialize ParameterDict with a non-empty dict.")
        if parameters is not None:
            self.update(parameters)

    def _check_key(self, key):
        if not isinstance(key, str):
            raise TypeError(
                "The key given to ParameterDict must be string type, but got type:"
                f" '{type(key).__name__}'. "
            )
        return key

    def __getitem__(self, key: str) -> Parameter:
        attr = self._check_key(key)
        return getattr(self, attr)

    def __setitem__(self, key: str, param: Any):
        self._keys[key] = None
        attr = self._check_key(key)
        if isinstance(param, Tensor) and not isinstance(param, Parameter):
            param = Parameter(param)
        # The parameters of mindspore have a name attribute, which is used as a key to save the weight.
        # To ensure that parameter.name and the name returned by the parameters_and_names interface are consistent,
        # use this internal method to obtain the prefix of the parameter.
        prefix = _get_param_container_prefix(self)
        if prefix and not param.name.startswith(prefix):
            param.name = prefix + str(attr)
        setattr(self, attr, param)

    def __delitem__(self, key: str):
        del self._keys[key]
        attr = self._check_key(key)
        delattr(self, attr)

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __reversed__(self) -> Iterator[str]:
        return reversed(self._keys.keys())

    def copy(self):
        """Return a deep copy of this :class:`~mindspore.nn.ParameterDict` instance."""
        return ParameterDict(OrderedDict((k, self[k]) for k in self._keys))

    def __contains__(self, key: str) -> bool:
        return key in self._keys

    def setdefault(self, key: str, default: Optional[Any] = None) -> Any:
        """Set the default for a key in the ParameterDict.

        If key is in the ParameterDict, return its value.
        If not, insert `key` with a parameter `default` and return `default`.
        `default` defaults to ``None``.

        Args:
            key (str): key to set default for
            default (Any): the parameter set to the key
        """
        if key not in self:
            self[key] = default
        return self[key]

    def clear(self):
        """Remove all items from the ParameterDict."""
        for k in self._keys.copy():
            del self[k]

    def pop(self, key: str) -> Parameter:
        r"""Remove key from the ParameterDict and return its parameter.

        Args:
            key (str): key to pop from the ParameterDict
        """
        v = self[key]
        del self[key]
        return v

    def popitem(self) -> tuple[str, Any]:
        """Remove and return the last inserted `(key, parameter)` pair from the ParameterDict."""
        k, _ = self._keys.popitem()
        # We need the key in the _keys to be able to access/del
        self._keys[k] = None
        val = self[k]
        del self[k]
        return k, val

    def get(self, key: str, default: Optional[Any] = None) -> Parameter:
        r"""Return the parameter associated with key if present. Otherwise return default if provided, None if not.

        Args:
            key (str): key to get from the ParameterDict
            default (Parameter, optional): value to return if key not present
        """
        return self[key] if key in self else default

    def fromkeys(self, keys: Iterable[str], default: Optional[Any] = None):
        r"""Return a new ParameterDict with the keys provided.

        Args:
            keys (iterable, string): keys to make the new ParameterDict from
            default (Parameter, optional): value to set for all keys
        """
        return ParameterDict((k, default) for k in keys)

    def keys(self):
        r"""Return an iterable of the ParameterDict keys."""
        return self._keys.keys()

    def items(self) -> Iterable[tuple[str, Any]]:
        r"""Return an iterable of the ParameterDict key/value pairs."""
        return ((k, self[k]) for k in self._keys)

    def values(self) -> Iterable[Any]:
        r"""Return an iterable of the ParameterDict values."""
        return (self[k] for k in self._keys)

    def update(self, parameters):
        r"""Update the :class:`~mindspore.nn.ParameterDict` with key-value pairs from ``parameters``, overwriting existing keys.

        .. note::
            If :attr:`parameters` is an ``OrderedDict``, a :class:`~mindspore.nn.ParameterDict`, or
            an iterable of key-value pairs, the order of new elements in it is preserved.

        Args:
            parameters (iterable): a mapping (dictionary) from string to
                :class:`~mindspore.Parameter`, or an iterable of
                key-value pairs of type (string, :class:`~mindspore.Parameter`)
        """
        if not isinstance(parameters, abc.Iterable):
            raise TypeError(
                "ParametersDict.update should be called with an "
                "iterable of key/value pairs, but got " + type(parameters).__name__
            )

        if isinstance(parameters, (OrderedDict, ParameterDict)):
            for key, parameter in parameters.items():
                self[key] = parameter
        elif isinstance(parameters, abc.Mapping):
            for key, parameter in sorted(parameters.items()):
                self[key] = parameter
        else:
            for j, p in enumerate(parameters):
                if not isinstance(p, abc.Iterable):
                    raise TypeError(
                        "ParameterDict update sequence element "
                        "#" + str(j) + " should be Iterable; is" + type(p).__name__
                    )
                if not len(p) == 2:
                    raise ValueError(
                        "ParameterDict update sequence element "
                        "#" + str(j) + " has length " + str(len(p)) + "; 2 is required"
                    )
                self[p[0]] = p[1]  # type: ignore[assignment]

    def extend_repr(self):
        child_lines = []
        for k, p in self.items():
            if isinstance(p, Tensor):
                size_str = "x".join(str(size) for size in p.shape)
                # TODO: We can get tensor device address after pynative team complete tensor device refactor.
                device_str = ""
                parastr = "Parameter containing: [{} of size {}{}]".format(
                    p.dtype,
                    size_str,
                    device_str,
                )
                child_lines.append("  (" + str(k) + "): " + parastr)
            else:
                child_lines.append(
                    "  (" + str(k) + "): Object of type: " + type(p).__name__
                )
        tmpstr = "\n".join(child_lines)
        return tmpstr

    def __call__(self, input):
        raise RuntimeError("ParameterDict should not be called.")

    def __or__(self, other):
        copy = self.copy()
        copy.update(other)
        return copy

    def __ror__(self, other):
        copy = other.copy()
        copy.update(self)
        return copy

    def __ior__(self, other):
        self.update(other)
        return self
