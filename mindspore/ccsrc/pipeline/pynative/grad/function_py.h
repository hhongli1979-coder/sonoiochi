/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_PY_H_
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_PY_H_

#include <memory>
#include <vector>
#include "pybind11/pybind11.h"
#include "variable.h"
#include "mindspore/ccsrc/include/common/visible.h"

namespace mindspore::pynative::autograd {
namespace py = pybind11;

inline bool ensure_obj_tuple(py::object &obj) {
  if (py::isinstance<py::tuple>(obj)) {
    return false;
  }
  py::tuple tuple = py::make_tuple(obj);
  if (!tuple) {
    MS_LOG(EXCEPTION) << "tuple is null.";
  }
  obj = tuple;
  return true;
}

using BaseTensorPtrSet = std::unordered_set<tensor::BaseTensorPtr>;

struct FunctionContext {
  ValuePtrList inputs;

  ValuePtr outputs;

  ValuePtrList flatten_outputs;

  py::function forward_fn;

  py::function backward_fn;

  py::object obj;

  std::vector<InputType> input_value_grad_type;

  BaseTensorPtrSet input_base_tensors;
  BaseTensorPtrSet dirty_tensors;
  BaseTensorPtrSet non_diff_tensors;
  BaseTensorPtrSet to_save_tensors;
};

class ME_EXPORT FunctionBase {
 public:
  // The enter of custom function.
  static py::object apply(py::object &cls, py::args &inputs);

  py::object needs_input_grad() const { return needs_input_grad_; }

  void set_needs_input_grad(py::object needs_input_grad) { needs_input_grad_ = needs_input_grad; }

  py::object to_save() const { return to_save_; }

  void set_to_save(py::object to_save) { to_save_ = to_save; }

  py::object non_differentiable() { return non_differentiable_; }

  void set_non_differentiable(py::object non_differentiable) { non_differentiable_ = non_differentiable; }

  py::object dirty_tensors() { return dirty_tensors_; }

  void set_dirty_tensors(py::object dirty_tensors) { dirty_tensors_ = dirty_tensors; }

  std::vector<bool> is_tensor_input() { return is_tensor_input_; }

  void set_is_tensor_input(std::vector<bool> &is_tensor_input) { is_tensor_input_ = is_tensor_input; }

 private:
  // A python tuple return to use to indicate whether inputs need grad.
  py::object needs_input_grad_;

  // The context carry tensors from forward function to backward function. Result of `save_for_backward` function.
  py::object to_save_;

  // The tensors that are not differentiable decided by use. Result of `mark_non_differentiable` function.
  py::object non_differentiable_;

  // The tensor that have been modified. Result of `mark_dirty` function.
  py::object dirty_tensors_;

  // True if the input is a tensor correspondingly.
  std::vector<bool> is_tensor_input_;
};

using FunctionPtr = std::shared_ptr<FunctionBase>;

COMMON_EXPORT void RegFunctionBase(const py::module *m);

}  // namespace mindspore::pynative::autograd
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_PY_H_
