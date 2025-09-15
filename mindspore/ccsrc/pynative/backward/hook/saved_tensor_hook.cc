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

#include "pynative/backward/hook/saved_tensor_hook.h"
#include <utility>
#include <memory>
#include "runtime/pipeline/pipeline.h"
#include "include/common/utils/tensor_py.h"

namespace mindspore::pynative::autograd {
std::stack<std::pair<py::function, py::function>> DefaultSavedTensorHookUtil::hook_stack_ = {};

PySavedTensorHook::PySavedTensorHook(py::function pack_hook, py::function unpack_hook)
    : pack_hook_(std::move(pack_hook)), unpack_hook_(std::move(unpack_hook)) {}

PySavedTensorHook::~PySavedTensorHook() {
  py::gil_scoped_acquire gil;
  pack_hook_ = py::object();
  unpack_hook_ = py::object();
  data_ = py::object();
}

void PySavedTensorHook::RunPackHook(const tensor::TensorPtr &tensor) {
  py::gil_scoped_acquire gil;
  data_ = pack_hook_(py::reinterpret_steal<py::object>(tensor::Wrap(tensor)));
}

tensor::TensorPtr PySavedTensorHook::RunUnpackHook() {
  py::gil_scoped_acquire gil;
  const auto ret = unpack_hook_(data_);
  const auto ret_tensor = tensor::ConvertToTensor(ret);
  MS_EXCEPTION_IF_NULL(ret_tensor);
  return ret_tensor;
}

void DefaultSavedTensorHookUtil::PushHook(const py::function &pack_hook, const py::function &unpack_hook) {
  runtime::Pipeline::Get().WaitFrontend();
  runtime::Pipeline::Get().WaitBpropStage();
  (void)hook_stack_.emplace(pack_hook, unpack_hook);
}

void DefaultSavedTensorHookUtil::PopHook() {
  runtime::Pipeline::Get().WaitFrontend();
  runtime::Pipeline::Get().WaitBpropStage();
  MS_EXCEPTION_IF_CHECK_FAIL(!hook_stack_.empty(), "Saved tensor hook stack is empty.");
  hook_stack_.pop();
}

std::unique_ptr<PySavedTensorHook> DefaultSavedTensorHookUtil::GetTopHook() {
  if (hook_stack_.empty()) {
    return nullptr;
  }
  py::gil_scoped_acquire gil;
  auto &[pack_hook, unpack_hook] = hook_stack_.top();
  return std::make_unique<PySavedTensorHook>(pack_hook, unpack_hook);
}
}  // namespace mindspore::pynative::autograd
