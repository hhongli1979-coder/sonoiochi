/**
 * Copyright 2019 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "backend/kernel_compiler/gpu/pyfunc/py_func_utils.h"

#include <memory>
#include <vector>
#include "abstract/utils.h"
#include "pybind_api/ir/tensor_py.h"
#include "runtime/device/gpu/gpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
py::object RawMemoryToScalar(const void *data, const TypePtr type) {
  switch (type->type_id()) {
    case kNumberTypeBool:
      return py::bool_(*reinterpret_cast<const bool *>(data));
    case kNumberTypeInt16:
      return py::int_(*reinterpret_cast<const int16_t *>(data));
    case kNumberTypeUInt16:
      return py::int_(*reinterpret_cast<const uint16_t *>(data));
    case kNumberTypeInt8:
      return py::int_(*reinterpret_cast<const int8_t *>(data));
    case kNumberTypeUInt8:
      return py::int_(*reinterpret_cast<const uint8_t *>(data));
    case kNumberTypeInt32:
      return py::int_(*reinterpret_cast<const int32_t *>(data));
    case kNumberTypeUInt32:
      return py::int_(*reinterpret_cast<const uint32_t *>(data));
    case kNumberTypeInt64:
      return py::int_(*reinterpret_cast<const int64_t *>(data));
    case kNumberTypeUInt64:
      return py::int_(*reinterpret_cast<const uint64_t *>(data));
    case kNumberTypeFloat16: {
      const Eigen::half_impl::__half_raw data_half(*reinterpret_cast<const unsigned short *>(data));
      return py::float_(Eigen::half_impl::half_to_float(data_half));
    }
    case kNumberTypeFloat32:
      return py::float_(*reinterpret_cast<const float *>(data));
    case kNumberTypeFloat64:
      return py::float_(*reinterpret_cast<const double *>(data));
    default:
      MS_LOG(EXCEPTION) << "Type: " << type->type_id() << " not supported.";
  }
}

void ScalarToRawMemory(const py::object &obj, const TypePtr type, const AddressPtr &address,
                       const CopyToDeviceFunc &copy_func) {
  switch (type->type_id()) {
    case kNumberTypeBool: {
      bool data = py::cast<bool>(obj);
      return copy_func(address->addr, &data, sizeof(bool));
    }
    // ref: pybind11-src/include/pybind11/pytypes.h
    // py::int_ convert py::object to `long`, `unsigned long`, `long long`, `unsigned long long` with Python API
    // according to typename T, and then convert to target data type with C style cast.
    case kNumberTypeInt8: {
      int8_t data = py::cast<int8_t>(obj);
      return copy_func(address->addr, &data, sizeof(int8_t));
    }
    case kNumberTypeUInt8: {
      uint8_t data = py::cast<uint8_t>(obj);
      return copy_func(address->addr, &data, sizeof(uint8_t));
    }
    case kNumberTypeInt16: {
      int16_t data = py::cast<int16_t>(obj);
      return copy_func(address->addr, &data, sizeof(int16_t));
    }
    case kNumberTypeUInt16: {
      uint8_t data = py::cast<uint8_t>(obj);
      return copy_func(address->addr, &data, sizeof(uint8_t));
    }
    case kNumberTypeInt32: {
      int32_t data = py::cast<int32_t>(obj);
      return copy_func(address->addr, &data, sizeof(int32_t));
    }
    case kNumberTypeUInt32: {
      uint32_t data = py::cast<uint32_t>(obj);
      return copy_func(address->addr, &data, sizeof(uint32_t));
    }
    case kNumberTypeInt64: {
      int64_t data = py::cast<int64_t>(obj);
      return copy_func(address->addr, &data, sizeof(int64_t));
    }
    case kNumberTypeUInt64: {
      uint64_t data = py::cast<uint64_t>(obj);
      return copy_func(address->addr, &data, sizeof(uint64_t));
    }
    case kNumberTypeFloat16: {
      float data = py::cast<float>(obj);
      Eigen::half_impl::__half_raw data_half = Eigen::half_impl::float_to_half_rtne(data);
      return copy_func(address->addr, &data_half.x, sizeof(data_half.x));
    }
    case kNumberTypeFloat:
    case kNumberTypeFloat32: {
      float data = py::cast<float>(obj);
      return copy_func(address->addr, &data, sizeof(float));
    }
    case kNumberTypeFloat64: {
      float data = py::cast<double>(obj);
      return copy_func(address->addr, &data, sizeof(double));
    }
    default:
      MS_LOG(EXCEPTION) << "Type: " << type->type_id() << " not supported.";
  }
}

void ArrayToRawMemory(const py::array &array, const AddressPtr &address, const CopyToDeviceFunc &copy_func) {
  if (static_cast<unsigned int>(array.flags()) & pybind11::detail::npy_api::NPY_ARRAY_C_CONTIGUOUS_) {
    const py::buffer_info &buf_info = array.request();
    copy_func(address->addr, buf_info.ptr, address->size);
  } else {
    // Transform numpy array to row major buffer.
    Py_buffer pybuf;
    if (PyObject_GetBuffer(array.ptr(), &pybuf, PyBUF_ANY_CONTIGUOUS)) {
      MS_LOG(EXCEPTION) << "Failed to get buffer from the input!";
    }

    auto buffer = std::make_unique<char[]>(pybuf.len);
    if (PyBuffer_ToContiguous(buffer.get(), &pybuf, pybuf.len, 'C')) {
      MS_LOG(EXCEPTION) << "Can't copy numpy.ndarray to a contiguous buffer.";
    }
    PyBuffer_Release(&pybuf);
    copy_func(address->addr, buffer.get(), address->size);
  }
}

void ObjectToRawMemory(const py::object &object, const PythonOjectType &object_type, const TypePtr data_type,
                       const AddressPtr &address, const CopyToDeviceFunc &copy_func) {
  switch (object_type) {
    case PythonOjectType::kScalar:
      return ScalarToRawMemory(object, data_type, address, copy_func);
    case PythonOjectType::kNumpyArray:
      return ArrayToRawMemory(object.cast<py::array>(), address, copy_func);
    default:
      MS_LOG(EXCEPTION) << "python object not supported. type: " << object_type;
  }
}
}  // namespace

py::function PyFuncUtils::GetPythonFunc(const int64_t &func_id) {
  static const std::string &module_name = "mindspore.ops.operations.other_ops";
  static const std::string &func_name = "get_pyfunc";
  py::module module = py::module::import(module_name.c_str());
  py::object get_pyfunc_obj = module.attr(func_name.c_str());
  if (get_pyfunc_obj.is_none()) {
    MS_LOG(EXCEPTION) << "Cannot find a python function named " << func_name << "in module" << module_name;
  }

  py::function get_pyfunc = get_pyfunc_obj.cast<py::function>();
  py::object py_func_obj = get_pyfunc(py::int_(func_id));
  if (py_func_obj.is_none()) {
    MS_LOG(EXCEPTION) << "Cannot find python func with id: " << func_id;
  }

  return py_func_obj.cast<py::function>();
}

py::tuple PyFuncUtils::RawMemoryToPyObjects(const std::vector<AddressPtr> &inputs,
                                            const PyFuncArgumentInfo &inputs_spec,
                                            const std::vector<tensor::TensorPtr> &tensors,
                                            const CopyToDeviceFunc &copy_func) {
  py::tuple result(inputs.size());
  for (size_t i = 0; i < inputs.size(); i++) {
    const tensor::TensorPtr &tensor = tensors[i];
    copy_func(tensor->data_c(), inputs[i]->addr, inputs[i]->size);

    switch (inputs_spec.object_types[i]) {
      case PythonOjectType::kScalar:
        result[i] = RawMemoryToScalar(tensor->data_c(), inputs_spec.dtypes[i]);
        break;
      case PythonOjectType::kNumpyArray:
        result[i] = tensor::TensorPy::AsNumpy(*tensor);
        break;
      default:
        MS_LOG(EXCEPTION) << "Python args not support. Index: " << i << ", type" << inputs_spec.object_types[i];
    }
  }
  return result;
}

void PyFuncUtils::PyObjectToRawMemorys(const py::object &object, const PyFuncArgumentInfo &outputs_spec,
                                       const std::vector<AddressPtr> &outputs, const CopyToDeviceFunc &copy_func) {
  // Single output.
  if (!py::isinstance<py::tuple>(object)) {
    if (outputs.size() != 1) {
      MS_LOG(EXCEPTION) << "The output num is 1, with " << outputs.size() << " expect.";
    }
    return ObjectToRawMemory(object, outputs_spec.object_types[0], outputs_spec.dtypes[0], outputs[0], copy_func);
  }

  // Multiply outputs.
  auto result_tuple = object.cast<py::tuple>();
  if (result_tuple.size() != outputs.size()) {
    MS_LOG(EXCEPTION) << "The output num is: " << result_tuple.size() << ", with " << outputs.size() << " expect.";
  }

  for (size_t i = 0; i < outputs.size(); i++) {
    ObjectToRawMemory(result_tuple[i], outputs_spec.object_types[i], outputs_spec.dtypes[i], outputs[i], copy_func);
  }
}

size_t PyFuncUtils::SizeInByte(const std::vector<int64_t> &shape, const TypePtr &type) {
  size_t size = abstract::TypeIdSize(type->type_id());
  for (size_t i = 0; i < shape.size(); i++) {
    size *= shape[i];
  }
  return size;
}
}  // namespace kernel
}  // namespace mindspore
