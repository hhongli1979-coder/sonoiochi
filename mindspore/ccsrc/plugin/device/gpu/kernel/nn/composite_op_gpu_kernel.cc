/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/nn/composite_op_gpu_kernel.h"
#include <map>
#include <algorithm>
#include <utility>
#include <memory>
#include "mindspore/core/ops/reduce_log_sum_exp.h"
#include "kernel/common_utils.h"
#include "pipeline/pynative/composite/composite_expander.h"

namespace mindspore {
namespace kernel {
namespace {
CNodePtrList GetTopoSortKernels(const FuncGraphPtr &fw_graph, size_t orig_out_size) {
  CNodePtrList todos;
  auto fw_output = fw_graph->output()->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(fw_output);
  auto all_todos = fw_output->inputs();
  for (size_t i = orig_out_size + 1; i < all_todos.size(); ++i) {
    auto todo_cnode = all_todos[i]->cast<CNodePtr>();
    if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    MS_LOG(INFO) << "[Meta] No " << i << " node " << todo_cnode->DebugString();
    todos.push_back(todo_cnode);
  }
  for (size_t i = 1; i < orig_out_size + 1; ++i) {
    auto todo_cnode = all_todos[i]->cast<CNodePtr>();
    if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    MS_LOG(INFO) << "[Real] No " << i << " node " << todo_cnode->DebugString();
    todos.push_back(todo_cnode);
  }
  return todos;
}
}  // namespace

void CompositeOpGpuKernelMod::BuildKernelModList(const BaseOperatorPtr &base_operator,
                                                 const std::vector<KernelTensorPtr> &inputs,
                                                 const std::vector<KernelTensorPtr> &outputs) {
  auto prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);
  if (!prim->HasAttr(expander::composite::kCompFuncGraph)) {
    MS_LOG(EXCEPTION) << "No expand_func_graph attr found.";
  }
  auto expand_fg = prim->GetAttr(expander::composite::kCompFuncGraph)->cast<FuncGraphPtr>();
  MS_EXCEPTION_IF_NULL(expand_fg);
  MS_EXCEPTION_IF_CHECK_FAIL(prim->HasAttr(expander::composite::kOrigOutSize),
                             "Composite graph original output size is not recorded.");
  auto orig_out_size = GetValue<size_t>(prim->GetAttr(expander::composite::kOrigOutSize));
  std::unordered_map<AnfNodePtr, MetaOpDataFlowPtr> dataflow_map;
  auto param = expand_fg->parameters();
  for (size_t i = 0; i < param.size(); ++i) {
    auto p = param[i];
    if (i >= inputs.size()) {
      MS_LOG(ERROR) << "Cannot find " << i << "-th parameter in input value";
      continue;
    }
    dataflow_map[p] = std::make_shared<MetaOpDataFlow>(MetaOpDataSource::Input, i, inputs[i]);
  }

  auto todos = GetTopoSortKernels(expand_fg, orig_out_size);
  for (const auto &kernel : todos) {
    auto prim = GetCNodePrimitive(kernel);
    auto kernel_name = GetCNodePrimitive(kernel)->name();
    MS_LOG(DEBUG) << "Start to create meta kernel mod " << kernel_name;
    std::shared_ptr<NativeGpuKernelMod> gpu_kernel_mod = nullptr;
    if (Factory<NativeGpuKernelMod>::Instance().IsRegistered(kernel_name)) {
      gpu_kernel_mod = Factory<NativeGpuKernelMod>::Instance().Create(kernel_name);
    } else {
      gpu_kernel_mod =
        (std::shared_ptr<NativeGpuKernelMod>)(NativeGpuKernelModFactory::GetInstance().Create(kernel_name, kernel));
    }

    if (!gpu_kernel_mod) {
      MS_LOG(EXCEPTION) << "Build meta gpu kernel op[" << kernel->fullname_with_scope() << "] failed";
    }

    auto kernel_mod_info = std::make_shared<MetaKernelModInfo>();
    kernel_mod_info->kernel_mod_ptr = gpu_kernel_mod;
    MS_LOG(DEBUG) << "Start to create CreateOperatorByCNode";
    kernel_mod_info->base_operator = CreateOperatorByCNode(kernel);
    for (size_t i = 1; i < kernel->size(); ++i) {
      auto todo_input = kernel->input(i);
      auto iter = dataflow_map.find(todo_input);
      if (iter == dataflow_map.end()) {
        MS_LOG(EXCEPTION) << "Cannot find " << i << " input's dataflow";
      }
      auto data_flow = iter->second;
      kernel_mod_info->in_data_flow.push_back(data_flow);
      kernel_mod_info->inputs.push_back(data_flow->tensor_ptr);
    }
    auto kidx = GetValue<size_t>(prim->GetAttr(expander::composite::kCompOutIdx));
    kernel_mod_info->out_data_flow.push_back(
      std::make_shared<MetaOpDataFlow>(MetaOpDataSource::Output, kidx, outputs[kidx]));
    kernel_mod_info->outputs.push_back(outputs[kidx]);
    dataflow_map[kernel] = kernel_mod_info->out_data_flow.back();  // TODO: how to deal with multiple-outputs cases?
    kernel_mod_list_.push_back(kernel_mod_info);

    gpu_kernel_mod->Init(kernel_mod_info->base_operator, kernel_mod_info->inputs, kernel_mod_info->outputs);
  }
}

bool CompositeOpGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  MS_LOG(ERROR) << "CompositeOpGpuKernelMod: " << this;
  auto kernel_name_ = base_operator->name();
  // TODO: use `ops::CompositeOp` here
  auto kernel_ptr = std::dynamic_pointer_cast<ops::ReduceLogSumExp>(base_operator);
  if (kernel_ptr == nullptr) {
    MS_LOG(ERROR) << "Cast CompositeOp failed!";
    return false;
  }
  BuildKernelModList(base_operator, inputs, outputs);
  if (kernel_mod_list_.empty()) {
    MS_LOG(ERROR) << "Init composite op fail, empty kernel mod.";
    return false;
  }
  return true;
}

int CompositeOpGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != 0) {
    MS_LOG(ERROR) << "CompositeOpGpuKernelMod Resize fail";
    return ret;
  }
  workspace_size_list_.clear();
  for (auto info : kernel_mod_list_) {
    info->kernel_mod_ptr->Resize(info->base_operator, info->inputs, info->outputs);
    for (auto size : info->kernel_mod_ptr->GetWorkspaceSizeList()) {
      info->wksp_data_flow.push_back(workspace_size_list_.size());
      workspace_size_list_.push_back(size);
    }
  }
  return KRET_OK;
}

void CompositeOpGpuKernelMod::ResetResource() noexcept {
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

std::vector<KernelAttr> CompositeOpGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  support_list.push_back(KernelAttr().AddSkipCheckAttr(true));
  return support_list;
}

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, ReduceLogSumExp,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("ReduceLogSumExp"); });

}  // namespace kernel
}  // namespace mindspore
