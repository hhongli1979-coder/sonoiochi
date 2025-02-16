/**
 * Copyright 2024-2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_TENSOR_PY_H_
#define MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_TENSOR_PY_H_

#include <memory>
#include <vector>
#include <functional>
#include <string>

#include "pybind11/pybind11.h"

#include "ir/tensor.h"
#include "include/common/visible.h"

namespace py = pybind11;

namespace mindspore {
namespace tensor {
class COMMON_EXPORT TensorPy;
using TensorPyPtr = std::shared_ptr<TensorPy>;
using TensorPyPtrList = std::vector<std::shared_ptr<TensorPy>>;

class COMMON_EXPORT TensorPy {
 public:
  TensorPy() = default;
  explicit TensorPy(const TensorPyPtr &input);
  explicit TensorPy(const BaseTensorPtr &input);
  explicit TensorPy(const TensorPy &input);
  explicit TensorPy(const TensorPtr &input);
  explicit TensorPy(int64_t input, const TypePtr &data_type = nullptr);
  explicit TensorPy(int32_t input, const TypePtr &data_type = nullptr);
  explicit TensorPy(int16_t input, const TypePtr &data_type = nullptr);
  explicit TensorPy(int8_t input, const TypePtr &data_type = nullptr);
  explicit TensorPy(const std::vector<int64_t> &input, const TypePtr &data_type = nullptr);
  explicit TensorPy(const std::vector<int32_t> &input, const TypePtr &data_type = nullptr);
  explicit TensorPy(const std::vector<double> &input, const TypePtr &data_type = nullptr);
  explicit TensorPy(const std::vector<float> &input, const TypePtr &data_type = nullptr);
  TensorPy(TypeId data_type, const ShapeVector &shape);
  ~TensorPy() = default;

  bool IsInitFinished();
  void SetInitFinished(bool flag);
  bool IsConstArg();
  void SetConstArg(bool flag);
  bool IsVirtual();
  void SetVirtualFlag(bool flag);
  const py::object GetInitializer() const;
  void SetInitializer(const py::object &init);
  const std::string GetDevice() const;
  void SetDevice(const std::string &dev);
  const TensorPtr GetTensor() const;
  const BaseTensorPtr GetBaseTensor() const;
  const py::object GetParentTensor();
  void SetParentTensor(const py::object &parent);
  const py::object GetIndexOfParent();
  void SetIndexOfParent(const py::object &index);
  py::tuple GetPyTupleShape();
  py::int_ GetPyItemSize();
  py::int_ GetPyNBytes();
  py::tuple GetPyTupleStrides();
  TypePtr GetDtype() const;
  TypePtr SetDtype(const TypePtr type);
  TypeId GetDataType() const;
  const ShapeVector &GetShape() const;
  bool IsInit() const;
  void SetInitFlag(bool flag);
  bool IsAdapter() const;
  void SetAdapterFlag(bool flag);
  void SetShape(const ShapeVector &shape);
  bool IsPersistentData() const;
  int DataDim() const;
  TensorPy &AssignValue(const TensorPy &tensorpy);
  bool Offload(const std::string &file_path);
  const std::string GetOffloadFilePath() const;
  void SetCastDtype(const TypePtr &dtype = nullptr);
  void DataSync(bool need_wait = true) const;
  void ExecuteLazyTask() const;
  bool IsContiguous() const;
  std::vector<int64_t> GetStride() const;
  const int64_t GetStorageOffset() const;
  std::string ToString() const;
  std::string ToStringRepr() const;
  static bool CheckStub();
  ParamInfoPtr GetParamInfo() const;
  void SetParamInfo(const ParamInfoPtr &param_info);
  const py::object GetSymbolicShape() const;
  void SetSymbolicShape(const py::object &symbolic);
  const size_t GetDataSize() const;
  void *GetTensorDataObject() const;
  const DeviceSyncPtr GetDeviceAddress() const;
  bool IsMSParameterOutput() const;
  void SetMSParameterOutput(bool flag);
  static TensorPyPtrList FlattenTensors(const TensorPyPtrList &tensorpys, size_t fusion_size = 0);
  static bool IsFlattened(const TensorPyPtrList &tensorpys);
  static TensorPyPtrList GetFlattenedTensors(const TensorPyPtrList &tensorpys);
  static size_t GetFusionSize(const TensorPyPtrList &flat_tensorpys);
  bool HasAutoGrad() const;
  bool NeedContiguous() const;

  void SetFuture(std::future<BaseTensorPtr> &&future) { future_ = std::move(future); }

 private:
  bool init_finished_flag_{false};
  bool const_arg_flag_{false};
  bool virtual_flag_{false};
  bool ms_parameter_output_{false};
  py::object initializer_;
  py::object parent_tensor_;
  py::object index_of_parent_;
  py::object symbolic_shape_;
  std::string device_;
  BaseTensorPtr tensor_{nullptr};
  TensorPyPtr flatten_tensor_{nullptr};
  std::future<BaseTensorPtr> future_;

  const TensorPyPtr GetFlattenTensor();
  void SetFlattenTensor(const TensorPyPtr tensor);
};

COMMON_EXPORT std::promise<BaseTensorPtr> MakeFuturePromisePair(TensorPy *tensor_py);
COMMON_EXPORT void DispatchTensorPy(TensorPy *tensor_py);

COMMON_EXPORT bool IsTensorPy(const py::handle &obj);
COMMON_EXPORT const TensorPtr ConvertToTensor(const py::handle &obj);
COMMON_EXPORT BaseTensorPtr ConvertToBaseTensor(const py::handle &obj);
template <typename T>
struct PyType {
  PyObject_HEAD T value;
};
COMMON_EXPORT bool IsPyObjectTensorPy(const py::handle &obj);
COMMON_EXPORT const TensorPyPtr ConvertPyObject2TensorPy(const py::handle &obj);
COMMON_EXPORT PyType<TensorPy> *ConvertPyObject2TensorPyType(const py::object obj);
COMMON_EXPORT const py::handle ConvertToTensorPy(const py::handle &obj);
COMMON_EXPORT const TensorPyPtr ConvertToTensorPyOld(const py::handle &obj);
COMMON_EXPORT bool IsPyObjectTensor(const py::handle &obj);
COMMON_EXPORT bool IsPyObjectTensor2(const py::handle &obj);
COMMON_EXPORT PyObject *TensorPyInit(TensorPyPtr tensor);
COMMON_EXPORT PyTypeObject *getTensorPyType();
COMMON_EXPORT void setTensorPyType(PyTypeObject *TensorPyType);
COMMON_EXPORT PyObject *TensorPythonInit(TensorPyPtr tensor);
COMMON_EXPORT PyObject *TensorPythonInitFromTensor(TensorPtr tensor);
COMMON_EXPORT PyObject *PackTensor(const BaseTensorPtr &tensor);
COMMON_EXPORT PyObject *Wrap(const BaseTensorPtr &tensor);
COMMON_EXPORT PyObject *Wrap(const std::vector<BaseTensorPtr> &tensors);
template <typename... Args>
COMMON_EXPORT PyObject *Wrap(const std::tuple<Args...> &tuple) {
  constexpr size_t size = std::tuple_size<std::tuple<Args...>>::value;
  PyObject *output = PyTuple_New(size);
  std::apply(
    [&output](const auto &... args) {
      size_t index = 0;
      ((PyTuple_SET_ITEM(output, index++, Wrap(args))), ...);
    },
    tuple);
  return output;
}

COMMON_EXPORT PyObject *Wrap(const ValuePtr &value);

class COMMON_EXPORT TensorWrapper {
 public:
  TensorWrapper() { empty_tensor_ = PackTensor(nullptr); }

  PyObject *value() const { return empty_tensor_; }

  std::promise<BaseTensorPtr> future() const {
    PyType<TensorPy> *tensor = (PyType<TensorPy> *)empty_tensor_;
    auto &tensor_py = tensor->value;
    return MakeFuturePromisePair(&tensor_py);
  }

 private:
  PyObject *empty_tensor_;
};

// Helper function to create a std::tuple with N elements of type T
template <typename T, size_t N, size_t... I>
COMMON_EXPORT auto MakeTupleImpl(std::index_sequence<I...>) {
  // Use fold expression to create a tuple with N default-constructed elements
  return std::make_tuple((void(I), T())...);
}

// Main function to create a std::tuple with N elements of type T
template <typename T, size_t N>
COMMON_EXPORT auto MakeTuple() {
  // Generate an index sequence and delegate to the implementation
  return MakeTupleImpl<T, N>(std::make_index_sequence<N>{});
}

// Helper function to apply a transformation to each element of the tuple
template <typename Tuple, size_t... Indices>
COMMON_EXPORT void TransformTupleImpl(PyObject *py_tuple, const Tuple &tuple, std::index_sequence<Indices...>) {
  // Create a new tuple by calling `value()` on each element
  (PyTuple_SET_ITEM(py_tuple, Indices, std::get<Indices>(tuple).value()), ...);
}

// Main function to transform a tuple
template <typename Tuple>
COMMON_EXPORT auto TransformOutput(const Tuple &tuple) {
  constexpr size_t tuple_size = std::tuple_size_v<Tuple>;

  if constexpr (tuple_size == 1) {
    // If the tuple has only 1 element, return item->value()
    return std::get<0>(tuple).value();
  } else {
    PyObject *py_tuple = PyTuple_New(tuple_size);
    // If the tuple has more than 1 element, return a new tuple
    TransformTupleImpl(py_tuple, tuple, std::make_index_sequence<tuple_size>{});
    return py_tuple;
  }
}

template <typename Tuple, size_t... Indices>
COMMON_EXPORT auto TransformPromiseImpl(const Tuple &tuple, std::index_sequence<Indices...>) {
  // Create a new tuple by calling `value()` on each element
  return std::make_tuple(std::get<Indices>(tuple).future()...);
}

template <typename Tuple>
COMMON_EXPORT auto TransformPromise(const Tuple &tuple) {
  constexpr size_t tuple_size = std::tuple_size_v<Tuple>;
  auto promise = TransformPromiseImpl(tuple, std::make_index_sequence<tuple_size>{});
  return std::make_shared<decltype(promise)>(std::move(promise));
}

COMMON_EXPORT void SetPromise(const std::shared_ptr<std::tuple<std::promise<BaseTensorPtr>>> &promises,
                              const BaseTensorPtr &tensor);

// Helper function to set values using a compile-time loop
template <typename... T1, typename... T2, std::size_t... I>
COMMON_EXPORT void SetPromiseImpl(const std::shared_ptr<std::tuple<T1...>> &t1, const std::tuple<T2...> &t2,
                                  std::index_sequence<I...>) {
  // Fold expression to set each element of t1 with the corresponding element of t2
  ((std::get<I>(*t1).set_value(std::get<I>(t2))), ...);
}

// Main function to set values
template <typename... T1, typename... T2>
COMMON_EXPORT void SetPromise(const std::shared_ptr<std::tuple<T1...>> &t1, const std::tuple<T2...> &t2) {
  // Ensure the tuples have the same size
  static_assert(sizeof...(T1) == sizeof...(T2), "Tuples must have the same size");

  // Call the implementation with an index sequence
  SetPromiseImpl(t1, t2, std::index_sequence_for<T1...>{});
}

template <typename... T1, std::size_t... I>
COMMON_EXPORT void SetExceptionImpl(const std::shared_ptr<std::tuple<T1...>> &t1, std::index_sequence<I...>) {
  ((std::get<I>(*t1).set_exception(std::current_exception())), ...);
}

template <typename... T1>
COMMON_EXPORT void SetException(const std::shared_ptr<std::tuple<T1...>> &t1) {
  SetExceptionImpl(t1, std::index_sequence_for<T1...>{});
}
}  // namespace tensor
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_TENSOR_PY_H_
