# Copyright 2019-2023 Huawei Technologies Co., Ltd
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
# ==============================================================================
"""Built-in iterators"""
import json
import os
import queue
import signal
import threading
import weakref
from abc import abstractmethod
from copy import deepcopy
from functools import wraps

import numpy as np

import mindspore._c_dataengine as cde
import mindspore.dataset.engine.offload as offload
from mindspore import log as logger
from mindspore.common.tensor import Tensor, np_types
from mindspore.dataset.core.config import get_debug_mode
from mindspore.dataset.core.py_util_helpers import ExceptionHandler

_ITERATOR_CLEANUP = False


def _set_iterator_cleanup():
    global _ITERATOR_CLEANUP
    _ITERATOR_CLEANUP = True


def _unset_iterator_cleanup():
    global _ITERATOR_CLEANUP
    _ITERATOR_CLEANUP = False


def check_iterator_cleanup():
    global _ITERATOR_CLEANUP
    return _ITERATOR_CLEANUP


ITERATORS_LIST = list()


def _cleanup():
    """Release all the Iterator."""
    for itr_ref in reversed(ITERATORS_LIST):
        itr = itr_ref()
        if itr is not None:
            itr.release()
    _set_iterator_cleanup()


def _cleanup_the_iterators_if_created(method):
    """Release the iterators which is new created by the method"""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        original_iterators = deepcopy(ITERATORS_LIST)

        result = method(self, *args, **kwargs)

        # it is used to attribute function like: dataset_size / output_shapes / output_types and
        # it is a GeneratorDataset with two stage pipeline. The first pipeline will create a new iterator
        # which need to be released after dataset_size / output_shapes / output_types end.
        # 1. find the iterators which are started by dataset_size / output_shapes / output_types with two stage pipeline
        iterators_to_be_released = []
        for index, item in enumerate(ITERATORS_LIST):
            if item not in original_iterators:
                iterators_to_be_released.append(index)

        # 2. release the iterators
        for index in reversed(iterators_to_be_released):
            itr = ITERATORS_LIST[index]()
            if itr is not None:
                itr.release()

        return result

    return wrapper


def __convert_python(obj, to_numpy, do_copy):
    """
    Attempts to recursively convert a python object to Numpy array(s) or tensor(s).

    Args:
        obj (any): the python object to be converted
        to_numpy (bool): If True, convert primitive types to NumPy array. If False, convert to Tensor.
                         (return the obj if type isn't supported)
    """
    if isinstance(obj, (int, float, bool, str, np.ndarray, np.str_, np.bytes_, *np_types)):
        # error out if array is of unsupported type
        if isinstance(obj, np.ndarray) and obj.dtype not in np_types and obj.dtype.kind not in ('U', 'S'):
            new_line = '\n'
            raise TypeError("A NumPy array of unsupported type detected: {}."
                            "\nSupported types are: {}.".format(
                                obj.dtype, new_line.join(map(str, (*np_types, np.str_, np.bytes_)))))
        if to_numpy:
            return np.array(obj, copy=do_copy)
        if do_copy:
            return Tensor(np.asarray(obj))
        return Tensor.from_numpy(np.asarray(obj))
    if isinstance(obj, dict):
        return {key: __convert_python(val, to_numpy, do_copy) for key, val in obj.items()}
    if isinstance(obj, tuple):
        return tuple([__convert_python(item, to_numpy, do_copy) for item in obj])
    if isinstance(obj, list):
        return [__convert_python(item, to_numpy, do_copy) for item in obj]
    # if we can't convert it to Tensor, return the object as is
    if do_copy:
        return deepcopy(obj)
    return obj


def _transform_md_to_output(t, output_numpy, do_copy):
    if output_numpy:
        if t.type().is_python():
            return __convert_python(t.as_python(), True, do_copy)
        return t.as_array()
    return _transform_md_to_tensor(t, do_copy)


def _transform_md_to_tensor(t, do_copy):
    if t.type().is_python():
        return __convert_python(t.as_python(), False, do_copy)
    array = t.as_array()
    if do_copy:
        return Tensor(array)
    return Tensor.from_numpy(array)


def _transform_tensor_to_output(t, output_numpy):
    if output_numpy:
        return t.asnumpy()
    return t


def get_next_dict_worker_loop(iterator, rest_epochs, output_numpy, do_copy, offload_model, data_queue, done_event,
                              column_names):
    """
    Worker loop function for DictIterator.
    """
    while not done_event.is_set() and rest_epochs != 0:
        try:
            if offload_model is None:
                data = {k: _transform_md_to_output(t, output_numpy, do_copy) for k, t in
                        iterator.GetNextAsMap().items()}
            else:
                data = [_transform_md_to_tensor(t, do_copy) for t in iterator.GetNextAsList()]
                if data:
                    data = offload.apply_offload_iterators(data, offload_model)
                    # Create output dictionary after offload
                    out_data = {}
                    for i, col in enumerate(column_names):
                        out_data[col] = _transform_tensor_to_output(data[i], output_numpy)
                    data = out_data
        except Exception as exception:  # pylint: disable=broad-except
            data = exception

        while not done_event.is_set():
            try:
                data_queue.put(data, timeout=1)
                if not data and rest_epochs != -1:
                    rest_epochs -= 1
                if isinstance(data, ExceptionHandler):
                    done_event.set()
                break
            except queue.Full:
                continue
    done_event.set()


def get_next_tuple_worker_loop(iterator, rest_epochs, output_numpy, do_copy, offload_model, data_queue, done_event):
    """
    Worker loop function for TupleIterator.
    """
    while not done_event.is_set() and rest_epochs != 0:
        try:
            if offload_model is None:
                data = [_transform_md_to_output(t, output_numpy, do_copy) for t in iterator.GetNextAsList()]
            else:
                data = [_transform_md_to_tensor(t, do_copy) for t in iterator.GetNextAsList()]
                if data:
                    data = offload.apply_offload_iterators(data, offload_model)
                data = [_transform_tensor_to_output(t, output_numpy) for t in data]
        except Exception as exception:  # pylint: disable=broad-except
            data = exception

        while not done_event.is_set():
            try:
                data_queue.put(data, timeout=1)
                if not data and rest_epochs != -1:
                    rest_epochs -= 1
                if isinstance(data, ExceptionHandler):
                    done_event.set()
                break
            except queue.Full:
                continue
    done_event.set()


class Iterator:
    """
    General Iterator over a dataset.

    Attributes:
        dataset: Dataset to be iterated over
    """

    def __init__(self, dataset, num_epochs=-1, output_numpy=False, do_copy=True):
        self._col_names = None

        # create a copy of tree and work on it.
        self._ori_dataset = dataset

        self.ir_tree, self.dataset = dataset.create_ir_tree()

        self._runtime_context = cde.PythonRuntimeContext()
        self._runtime_context.Init()
        if dataset.get_init_step() == 0:
            init_step = 0
            dataset_size = -1
        else:
            init_step = dataset.get_init_step()
            dataset_size = dataset.get_dataset_size()
        if get_debug_mode():
            if dataset.get_init_step() != 0:
                logger.warning("Dataset init step will be ignored in debug mode.")
            consumer = cde.PythonPullBasedIteratorConsumer(num_epochs)
            consumer.Init(self.ir_tree)
        else:
            consumer = cde.PythonIteratorConsumer(num_epochs)
            consumer.Init(self.ir_tree, init_step, dataset_size)
        self._runtime_context.AssignConsumer(consumer)
        self._iterator = self._runtime_context.GetConsumer()
        self._output_numpy = output_numpy
        self._do_copy = do_copy

        self._index = 0

        self.offload_model = None
        json_offload = json.loads(consumer.GetOffload())

        # See if GetOffload identified any operations set to be offloaded.
        if json_offload is not None:
            offload.check_concat_zip_dataset(self._ori_dataset)
            self.offload_model = offload.GetOffloadModel(consumer, self._ori_dataset.get_col_names())

        ITERATORS_LIST.append(weakref.ref(self))
        _unset_iterator_cleanup()
        self.thread = None
        self.thread_event = None
        self.thread_queue = None
        self.num_epochs = num_epochs

    @abstractmethod
    def __next__(self):
        raise RuntimeError("Not implemented.")

    def __iter__(self):
        return self

    def stop(self):
        """
        Manually terminate Python iterator instead of relying on out of scope destruction.
        """
        if hasattr(self, "thread") and self.thread is not None:
            self.thread_event.set()
            self.thread.join()

        if hasattr(self, '_runtime_context') and self._runtime_context:
            if hasattr(self, '_iterator') and self._iterator:
                self._runtime_context.Terminate()
                del self._iterator
            del self._runtime_context
            del self.dataset

            # get weakref which is dead
            dead_iterator = []
            for index, item in enumerate(ITERATORS_LIST):
                # item() == None indicate the object is dead
                # id(item()) == id(self) indicate del self
                if item() is None or id(item()) == id(self):
                    dead_iterator.append(index)

            # del dead weakref
            for index in reversed(dead_iterator):
                ITERATORS_LIST.pop(index)

    def release(self):
        self.stop()

    def __del__(self):
        self.release()

    def __deepcopy__(self, memo):
        return self

    def _getters(self):
        """
        Get pipeline information.
        """
        getter = cde.TreeGetters()
        getter.Init(self.ir_tree)
        self._runtime_context.AssignConsumer(getter)
        self._col_names = getter.GetColumnNames()

    def get_col_names(self):
        """
        Get names of the columns in the dataset
        """
        if self._col_names is None:
            self._col_names = self._ori_dataset.get_col_names()
        return self._col_names

    def _reset(self, step, dataset_size):
        """
        Reset the iterator to the given step number and epoch number.

        Args:
            step (int): Global step number
            dataset_size (int): The number of steps that one epoch has.
        """
        if hasattr(self, "thread") and self.thread is not None:
            self.thread_event.set()
            self.thread.join()
        self.thread_event = None
        self.thread = None
        self.thread_queue = None
        self._iterator.Reset(step, dataset_size)


class DictIterator(Iterator):
    """
    The derived class of Iterator with dict type.
    """

    def __next__(self):
        if not self._runtime_context:
            logger.warning("Iterator does not have a running C++ pipeline. " +
                           "It might because Iterator stop() had been called, or C++ pipeline crashed silently.")
            raise RuntimeError("Iterator does not have a running C++ pipeline.")

        if self.thread is None:
            self.thread_event = threading.Event()
            self.thread_queue = queue.Queue(3)
            self.thread = threading.Thread(target=get_next_dict_worker_loop,
                                           args=(self._iterator, self.num_epochs, self._output_numpy, self._do_copy,
                                                 self.offload_model, self.thread_queue, self.thread_event,
                                                 self.get_col_names()), daemon=True)
            self.thread.start()

        while True:
            try:
                data = self.thread_queue.get(timeout=1)
                break
            except queue.Empty:
                if not self.thread.is_alive() or self.thread_event.is_set():
                    raise RuntimeError("Convert thread exited unexpected.")
                continue

        if isinstance(data, Exception):
            try:
                raise data
            except RuntimeError as err:
                # maybe "Out of memory" / "MemoryError" error
                err_info = str(err)
                if err_info.find("Out of memory") >= 0 or err_info.find("MemoryError") >= 0:
                    logger.critical("Memory error occurred, process will exit.")
                    os.kill(os.getpid(), signal.SIGKILL)
                raise err

        if not data:
            if self._index == 0:
                logger.warning("No records available")
            if self._ori_dataset.dataset_size is None:
                self._ori_dataset.dataset_size = self._index
            raise StopIteration
        self._index += 1

        return data


class TupleIterator(Iterator):
    """
    The derived class of Iterator with list type.
    """

    def __init__(self, dataset, columns=None, num_epochs=-1, output_numpy=False, do_copy=True):
        if columns is not None:
            if not isinstance(columns, list):
                columns = [columns]
            dataset = dataset.project(columns)
        super().__init__(dataset, num_epochs, output_numpy, do_copy)

    def __next__(self):
        if not self._runtime_context:
            logger.warning("Iterator does not have a running C++ pipeline. " +
                           "It might because Iterator stop() had been called, or C++ pipeline crashed silently.")
            raise RuntimeError("Iterator does not have a running C++ pipeline.")

        if self.thread is None:
            self.thread_event = threading.Event()
            self.thread_queue = queue.Queue(3)
            self.thread = threading.Thread(target=get_next_tuple_worker_loop,
                                           args=(self._iterator, self.num_epochs, self._output_numpy, self._do_copy,
                                                 self.offload_model, self.thread_queue, self.thread_event),
                                           daemon=True)
            self.thread.start()

        while True:
            try:
                data = self.thread_queue.get(timeout=1)
                break
            except queue.Empty:
                if not self.thread.is_alive() or self.thread_event.is_set():
                    raise RuntimeError("Convert thread exited unexpected.")
                continue

        if isinstance(data, Exception):
            raise data

        if not data:
            if self._index == 0:
                logger.warning("No records available")
            if self._ori_dataset.dataset_size is None:
                self._ori_dataset.dataset_size = self._index
            raise StopIteration
        self._index += 1

        return data


class DummyIterator:
    """
    A DummyIterator only work when env MS_ROLE="MS_PSERVER" or MS_ROLE="MS_SCHED"
    """

    def __init__(self, dataset, mode, output_numpy=False):
        self.mode = mode
        self.shapes = dataset.output_shapes()
        self.types = dataset.output_types()
        self.col_names = dataset.get_col_names()
        self.fetched_first = False
        self.output_numpy = output_numpy

    def __get_tensor(self):
        """Get a next tensor."""
        tensor_row = []
        for np_shape, np_type in zip(self.shapes, self.types):
            input_np = np.zeros(np_shape, np_type)
            tensor = Tensor(input_np)
            if self.output_numpy:
                tensor_row.append(tensor.asnumpy())
            else:
                tensor_row.append(tensor)
        if self.mode == "dict":
            tensor_row = {col_name: tensor for col_name, tensor in zip(self.col_names, tensor_row)}
        return tensor_row

    def __iter__(self):
        return self

    def __next__(self):
        if not self.fetched_first:
            self.fetched_first = True
            return self.__get_tensor()
        raise StopIteration()
