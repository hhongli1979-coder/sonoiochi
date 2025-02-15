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

#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_H_
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_H_

#include <type_traits>
#include <vector>
#include <memory>
#include <string>
#include <utility>
#include <unordered_map>
#include "kernel/functions/auto_grad_guard.h"
#include "pipeline/pynative/grad/variable.h"

namespace mindspore::pynative::autograd {

using BaseTensorPtrList = std::vector<BaseTensorPtr>;

py::object ToPyObject(const BaseTensorPtr &tensor);

py::object ToPyObject(const BaseTensorPtrList &tensor);

inline BaseTensorPtrList ToTensorList(const BaseTensorPtr &tensor) { return BaseTensorPtrList{tensor}; }

inline BaseTensorPtrList ToTensorList(const BaseTensorPtrList &tensor_list) { return tensor_list; }

inline std::string GetFunctionTypeName(const char *name) {
  const char *demangle_name = abi::__cxa_demangle(name, nullptr, nullptr, nullptr);
  if (demangle_name != nullptr) {
    return demangle_name;
  } else {
    return name;
  }
}

void SetRunInfo();

template <typename X, typename... Args>
using forward_t = decltype(X::Forward(nullptr, std::declval<Args>()...));

template <class T>
struct Function {
  // We need to use a different template parameter than T here because T will
  // inherit from Function, and when Function<T> is instantiated, T::forward
  // is not declared yet.
  // The enable_if check is to ensure that the user doesn't explicitly provide
  // the parameter X.
  template <typename X = T, typename... Args>
  static auto Apply(Args &&...args) -> std::enable_if_t<std::is_same_v<X, T>, forward_t<X, Args...>>;
};

struct CppFunctionContext {
  CppFunctionContext() = default;

  void SaveForBackward(BaseTensorPtrList to_save) { to_save_ = std::move(to_save); }
  BaseTensorPtrList GetSavedTensors() { return to_save_; }
  void MarkDirty(const BaseTensorPtrList &inputs);
  void MarkNonDifferentiable(const BaseTensorPtrList &outputs);
  bool NeedsInputGrad(size_t output_edge_index) const;

  std::unordered_map<std::string, ValuePtr> saved_data;

  friend void CppFunctionDoGrad(CppFunctionContext *context, BaseTensorPtrList &inputs, BaseTensorPtrList &outputs);

 private:
  BaseTensorPtrList to_save_;
  std::unordered_set<BaseTensorPtr> non_differentiable_;
  std::unordered_set<BaseTensorPtr> dirty_inputs_;
  std::vector<bool> needs_input_grad_;
  bool materialize_grads_{true};
  std::weak_ptr<BackwardNode> node_;

  template <class T>
  friend struct CppFunctionNode;
};

template <class T>
struct CppFunctionNode : public BackwardNode {
  explicit CppFunctionNode(string name, size_t output_size = 1) : BackwardNode(std::move(name), output_size) {}
  ~CppFunctionNode() override = default;
  ValuePtrList CallBackward(const ValuePtrList &grads) override;
  void Release() override;
  void SetContextBackwardNode(const BackwardNodePtr &node) { context_.node_ = node; }
  void SetOutputSize(size_t output_size) { output_size_ = output_size; }
  CppFunctionContext context_;
  std::vector<bool> is_tensor_input_;
};

template <class T>
template <typename X, typename... Args>
auto Function<T>::Apply(Args &&...args) -> std::enable_if_t<std::is_same_v<X, T>, forward_t<X, Args...>> {
  // create CppFunctionNode
  auto function_name = std::string("Function[") + GetFunctionTypeName(typeid(T).name()) + "]";
  auto node_ptr = std::make_shared<CppFunctionNode<T>>(function_name);

  // process function input
  BaseTensorPtrList input_vars;
  auto check_is_base_tensor = [&input_vars, &node_ptr](auto &&arg) {
    using ArgType = std::decay_t<decltype(arg)>;
    if constexpr (std::is_same_v<ArgType, BaseTensorPtr>) {
      input_vars.emplace_back(arg);
      node_ptr->is_tensor_input_.emplace_back(true);
    } else {
      node_ptr->is_tensor_input_.emplace_back(false);
    }
  };
  (check_is_base_tensor(std::forward<Args>(args)), ...);

  // set run info
  SetRunInfo();

  // forward
  using forward_return_t = forward_t<X, Args...>;
  forward_return_t output;
  {
    kernel::pyboost::RequireGradGuard require_grad_guard(false);
    output = T::Forward(&(node_ptr->context_), std::forward<Args>(args)...);
  }

  node_ptr->SetContextBackwardNode(node_ptr);

  // set autograd
  auto output_list = ToTensorList(output);
  node_ptr->SetOutputSize(output_list.size());
  CppFunctionDoGrad(&(node_ptr->context_), input_vars, output_list);
  return output;
}

BaseTensorPtrList GradPreProcess(const ValuePtrList &grads);

ValuePtrList GradPostProcess(const BaseTensorPtrList &outputs, std::vector<bool> is_tensor_input,
                             bool materialize_grads, const std::string &function_name);

template <class T>
ValuePtrList CppFunctionNode<T>::CallBackward(const ValuePtrList &grads) {
  auto grad_in = GradPreProcess(grads);
  auto grad_out = T::Backward(&context_, grad_in);
  return GradPostProcess(grad_out, is_tensor_input_, context_.materialize_grads_, name_);
}

template <class T>
void CppFunctionNode<T>::Release() {
  context_.to_save_.clear();
  context_.saved_data.clear();
  context_.needs_input_grad_.clear();
}

}  // namespace mindspore::pynative::autograd
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_H_
