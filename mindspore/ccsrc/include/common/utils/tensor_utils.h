/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_TENSOR_UTILS_H_
#define MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_TENSOR_UTILS_H_

#include "ir/tensor.h"
#include "include/common/visible.h"
#include "include/common/utils/tensor_py.h"

namespace mindspore {
namespace tensor {
COMMON_EXPORT std::promise<BaseTensorPtr> MakeFuturePromisePair(TensorPy *tensor_py);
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
#endif //MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_TENSOR_UTILS_H_
