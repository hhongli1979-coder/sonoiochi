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

#include "pynative/grad/hook_py.h"
#include <memory>
#include <string>
#include "include/common/pynative/adapter.h"
#include "include/common/utils/tensor_py.h"
#include "runtime/pipeline/pipeline.h"
#include "pynative/grad/grad_utils.h"
#include "pynative/grad/function/func_grad.h"

namespace mindspore::pynative::autograd {
namespace {
AutoGradMetaDataPtr BuildAutoGradMeta(const tensor::BaseTensorPtr &tensor) {
  auto auto_grad_meta_data = impl::get_autograd_meta_impl(tensor);
  if (auto_grad_meta_data == nullptr) {
    if (tensor->param_info() != nullptr && !tensor->param_info()->requires_grad()) {
      MS_LOG(EXCEPTION) << "The tensor requires grad is false, which can not register tensor hook";
    }
    MS_LOG(DEBUG) << "Create leaf node for: " << tensor->ToString();
    auto_grad_meta_data = std::make_shared<AutoGradMetaData>();
    auto fn = std::make_shared<autograd::LeafNode>(
      tensor->param_info() != nullptr ? tensor->param_info()->name() : "register_hook_input", tensor->shape(),
      tensor->Dtype());
    auto_grad_meta_data->set_grad_node(fn);
    tensor->set_auto_grad_meta_data(auto_grad_meta_data);
  }
  return auto_grad_meta_data;
}
}  // namespace

PyTensorBackwardNodePreHook::PyTensorBackwardNodePreHook(const py::function &hook_fn, size_t output_idx)
    : hook_fn_(hook_fn), output_idx_(output_idx) {}

PyTensorBackwardNodePreHook::~PyTensorBackwardNodePreHook() {
  py::gil_scoped_acquire gil;
  hook_fn_ = py::object();
}

void PyTensorBackwardNodePreHook::operator()(ValuePtrList *grad) {
  if (output_idx_ >= grad->size()) {
    MS_LOG(EXCEPTION) << "PyTensor hook output_idx out of range";
  }

  py::gil_scoped_acquire gil;
  const auto py_grad = CValueToPybindObj((*grad)[output_idx_]);
  const auto ret = hook_fn_(py_grad);
  if (!ret.is_none()) {
    if (tensor::IsTensorPy(ret)) {
      (*grad)[output_idx_] = tensor::ConvertToBaseTensor(ret);
    } else {
      MS_LOG(EXCEPTION) << "Tensor hook should be return Tensor, but get type: "
                        << py::str(ret.get_type().attr("__name__")).cast<std::string>() << ".";
    }
  }
}

uint64_t RegisterHook::RegisterTensorBackwardHook(const tensor::BaseTensorPtr &tensor, const py::function &hook) {
  runtime::Pipeline::Get().WaitBpropStage();

  ++unique_id_;
  const auto auto_grad_meta_data = BuildAutoGradMeta(tensor);
  auto grad_node = auto_grad_meta_data->UnsafeGetGradNodeImpl();
  if (grad_node == nullptr) {
    MS_LOG(EXCEPTION) << "The tensor requires grad is false, which can not register tensor hook";
  }

  grad_node->AddBackwardHook(unique_id_,
                             std::make_unique<PyTensorBackwardNodePreHook>(hook, auto_grad_meta_data->output_index()));
  hook_id_node_map_.emplace(unique_id_, grad_node);
  return unique_id_;
}

void RegisterHook::RemoveTensorBackwardHook(uint64_t handle_id) {
  // runtime::Pipeline::Get().WaitBpropStage();

  if (hook_id_node_map_.find(handle_id) != hook_id_node_map_.end()) {
    if (auto grad_node = hook_id_node_map_[handle_id].lock()) {
      grad_node->RemoveBackwardHook(handle_id);
    }
  }
}

py::list RegisterHook::GetHooks(const tensor::BaseTensorPtr &tensor) {
  // runtime::Pipeline::Get().WaitBpropStage();

  py::list res;
  if (const auto auto_grad_meta_data = impl::get_autograd_meta_impl(tensor)) {
    if (const auto grad_node = auto_grad_meta_data->UnsafeGetGradNodeImpl()) {
      const auto &backward_hooks = grad_node->backward_hooks();
      for (const auto &it : backward_hooks) {
        res.append(it.second->hook_fn_);
      }
    }
  }
  return res;
}

std::unordered_map<uint64_t, std::weak_ptr<BackwardNode>> RegisterHook::hook_id_node_map_ = {};

struct HookAdapterRegister {
  HookAdapterRegister() {
    MS_LOG(DEBUG) << "Register hook adapter";
    HookAdapter::SetRegisterTensorBackwardHookHandler(
      [](const tensor::BaseTensorPtr &tensor, const py::function &hook) -> uint64_t {
        return RegisterHook::RegisterTensorBackwardHook(tensor, hook);
      });

    HookAdapter::SetRemoveTensorBackwardHookHandler(
      [](uint64_t id) -> void { RegisterHook::RemoveTensorBackwardHook(id); });

    HookAdapter::SetGetHooksHandler(
      [](const tensor::BaseTensorPtr &tensor) -> py::list { return RegisterHook::GetHooks(tensor); });
  }
} hook_adapter_register;
}  // namespace mindspore::pynative::autograd
