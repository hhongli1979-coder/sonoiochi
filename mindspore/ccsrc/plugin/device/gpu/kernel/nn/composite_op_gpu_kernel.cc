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
#include "mindspore/core/ops/dense.h"
#include "mindspore/core/ops/int_to_index.h"
#include "mindspore/core/ops/tensor_set_item.h"
#include "mindspore/core/ops/tensor_set_item_by_slice.h"
#include "mindspore/core/ops/tensor_get_item.h"
#include "kernel/common_utils.h"
#include "pipeline/pynative/composite/composite_expander.h"
#include "mindspore/ccsrc/runtime/device/kernel_info.h"
#include "runtime/graph_scheduler/control_node_parser.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace kernel {

namespace {
  abstract::BaseShapePtr GetValidShapeFromAbstract(const abstract::AbstractBasePtr &abs) {
  // Other abstract class, such as AbstractCSRTensor and AbstractCOOTensor, is converted to AbstractTensor early time.
  abstract::BaseShapePtr res_shape;
  if (abs->isa<abstract::AbstractTensor>() || abs->isa<abstract::AbstractMapTensor>()) {
    res_shape = abs->BuildShape();
  } else if (abs->isa<abstract::AbstractScalar>()) {
    res_shape = std::make_shared<abstract::Shape>(ShapeVector{});
  } else {
    MS_EXCEPTION(TypeError) << "The abstract must be a Scalar or Tensor, but got " << abs->ToString();
  }
  return res_shape;
}

AnfNodePtrList GetTopoSortKernelsV1(const FuncGraphPtr &fw_graph) {
  AnfNodePtrList todos;
  auto fw_output = fw_graph->output()->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(fw_output);
  auto all_todos = fw_output->inputs();
  
  size_t orig_out_size = 0;
  for (auto node : fw_output->inputs()) {
    auto todo_cnode = node->cast<CNodePtr>();
    if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    auto prim = GetCNodePrimitive(todo_cnode);
    if (prim->HasAttr(expander::composite::kOrigOutIdx)) {
      ++orig_out_size;
    }
  }

  for (size_t i = orig_out_size + 1; i < all_todos.size(); ++i) {
    auto todo_cnode = all_todos[i]->cast<CNodePtr>();
    if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    MS_LOG(ERROR) << "[Meta] No " << i << " node " << todo_cnode->DebugString();
    todos.push_back(all_todos[i]);
  }
  for (size_t i = 1; i < orig_out_size + 1; ++i) {
    auto todo_cnode = all_todos[i]->cast<CNodePtr>();
    if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    MS_LOG(ERROR) << "[Real] No " << i << " node " << todo_cnode->DebugString();
    todos.push_back(all_todos[i]);
  }
  return todos;
}

bool IsTupleInput(const AnfNodePtr &input) {
  auto cnode = input->cast<CNodePtr>();
  return (cnode && GetCNodePrimitive(cnode)->name() == prim::kMakeTuple);
}

tensor::TensorPtr GetDependValueByConstTensor(const AnfNodePtr &input_node) {
  MS_EXCEPTION_IF_NULL(input_node);
  auto value_node = input_node->cast<ValueNodePtr>();
  if (!value_node) {
    return nullptr;
  }
  MS_EXCEPTION_IF_NULL(value_node);
  auto value = value_node->value();
  if (!value) {
    return nullptr;
  }
  MS_EXCEPTION_IF_NULL(value);
  tensor::TensorPtr tensor;
  auto type_ptr = input_node->abstract()->BuildType();
  MS_LOG(ERROR) << "type_ptr = " << type_ptr;
  // if (value->isa<Int64Imm>()) {
  //   auto tensor_value = GetValue<int64_t>(value);
  //   MS_LOG(ERROR) << "set tensor value " << tensor_value;
  //   tensor = std::make_shared<tensor::Tensor>(tensor_value, type_ptr);
  // } else if (value->isa<Int32Imm>()) {
  //   auto tensor_value = GetValue<int>(value);
  //   MS_LOG(ERROR) << "set tensor value " << tensor_value;
  //   tensor = std::make_shared<tensor::Tensor>(tensor_value, type_ptr);
  // } else if (value->isa<tensor::Tensor>()) {
  if (value->isa<tensor::Tensor>()) {
    tensor = value->cast<tensor::TensorPtr>();
    MS_LOG(ERROR) << "set tensor tensor!!! " << tensor;
  }

  if (!tensor) {
    MS_LOG(ERROR) << "The CNode's input must be tensor, but got " << value->ToString();
    return nullptr;
  }
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor;
}

} // namespace
AnfNodePtrList CompositeOpGpuKernelMod::GetTopoSortKernels(const FuncGraphPtr &fw_graph) {
  AnfNodePtrList todos;
  auto all_todos = TopoSort(fw_graph->get_return());
  std::map<size_t, AnfNodePtr> real_kernels;
  AnfNodePtrList meta_kernels;
  for (auto node : all_todos) {
    auto todo_cnode = node->cast<CNodePtr>();
    if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    auto prim = GetCNodePrimitive(todo_cnode);
    if (!copy_data_ && copy_data_to_host_map.find(prim->name()) != copy_data_to_host_map.end()) {
      copy_data_ = true;
    }
    if (prim->HasAttr(expander::composite::kOrigOutIdx)) {
      auto index = GetValue<size_t>(prim->GetAttr(expander::composite::kOrigOutIdx));
      real_kernels[index] = node;
    } else {
      meta_kernels.push_back(node);
    }
  }

  for (auto kernel : meta_kernels) {
    todos.push_back(kernel);
  }

  for (auto it : real_kernels) {
    auto kernel = it.second;
    todos.push_back(kernel);
  }
  return todos;
}

void CompositeOpGpuKernelMod::PackInput(const AnfNodePtr &todo_input, const MetaKernelModInfoPtr &kernel_mod_info, bool is_registered) {
  MS_LOG(ERROR) << "PackInput " << todo_input->DebugString();
  if (IsTupleInput(todo_input)) {
    auto cnode = todo_input->cast<CNodePtr>();
    for (size_t j = 1; j < cnode->size(); ++j) {
      auto tuple_in = cnode->input(j);
      PackInput(tuple_in, kernel_mod_info, is_registered);
    }
    return;
  }
  auto in_abs = todo_input->abstract();
  auto in_abs_type = in_abs->BuildType();
  auto iter = dataflow_map.find(todo_input);
  if (iter == dataflow_map.end()) {
    MS_LOG(ERROR) << "Cannot find input's dataflow: " << todo_input->DebugString();
    return;
  }
  auto data_flow = iter->second;
  kernel_mod_info->in_data_flow.push_back(data_flow);
  if (data_flow->tensor_ptr == nullptr) {
    MS_LOG(EXCEPTION) << "input tensor is null!";
  }

  kernel_mod_info->inputs.push_back(data_flow->tensor_ptr);
  MS_LOG(ERROR) << "In abs type " << in_abs_type << " vs " << TypeIdToString(data_flow->tensor_ptr->GetDtype());
  if (data_flow->tensor_ptr->GetDtype() != in_abs_type->type_id()) {
    MS_LOG(ERROR) << "Reset out dtype!";
    data_flow->tensor_ptr->SetDtype(in_abs_type);
  }

  if (!is_registered) {
    kernel_mod_info->input_format.push_back(FormatEnumToString(data_flow->tensor_ptr->GetFormat()));
    kernel_mod_info->inputs_device_type.push_back(data_flow->tensor_ptr->GetDtype());
  }
};

void CompositeOpGpuKernelMod::PackOutput(const CNodePtr &kernel, const MetaKernelModInfoPtr &kernel_mod_info, bool is_registered) {
  // auto self = kernel->input(0);
  auto kernel_abstract = kernel->abstract();
  MS_LOG(ERROR) << "kernel debug string " <<  kernel->DebugString();
  MS_LOG(ERROR) << "kernel_abstract = " << kernel_abstract;
  auto tag_type_ptr = kernel->abstract()->BuildType();
  MS_LOG(ERROR) << "tag_type_ptr = " << tag_type_ptr;// << " self type " << self->abstract()->BuildType();
  auto abstract_shape_ptr = GetValidShapeFromAbstract(kernel_abstract);
  MS_LOG(ERROR) << "abstract_shape_ptr = " << abstract_shape_ptr;

  auto new_abstract = std::make_shared<abstract::AbstractTensor>(tag_type_ptr, abstract_shape_ptr);
  // TODO:
  // auto format_str = AnfAlgo::GetOutputFormat(kernel, 0);
  auto format_str = "DefaultFormat";
  MS_LOG(ERROR) << "format_str = " << format_str;

  // auto device_shape_adaptively = AnfAlgo::GetOutputDeviceShapeAdaptively(kernel, 0);
  // auto device_shape_adaptively = kernel_abstract->BuildShape();
  auto device_shape_adaptively = common::AnfAlgo::GetOutputInferShape(kernel, abstract_shape_ptr, 0);
  MS_LOG(ERROR) << "device_shape_adaptively = " << device_shape_adaptively;
  TensorInfo tensor_info{GetFormatFromStrToEnum(format_str), new_abstract, device_shape_adaptively};
  KernelTensorPtr res_tensor = std::make_shared<KernelTensor>();
  res_tensor->SetTensorInfo(tensor_info);
  // res_tensor->SetDtype(tag_type_ptr);
  MS_EXCEPTION_IF_NULL(res_tensor);

  // kernel_mod_info->outputs.push_back(res_tensor);
  kernel_mod_info->out_data_flow.push_back(std::make_shared<MetaOpDataFlow>(MetaOpDataSource::Workspace, res_tensor));

  if (!is_registered) {
    kernel_mod_info->output_format.push_back(format_str);
    kernel_mod_info->outputs_device_type.push_back(res_tensor->GetDtype());
  }
  MS_LOG(ERROR) << "Finish pack";
}

void CompositeOpGpuKernelMod::BuildKernelModList(const BaseOperatorPtr &base_operator,
                                                 const std::vector<KernelTensorPtr> &inputs,
                                                 const std::vector<KernelTensorPtr> &outputs) {
  MS_LOG(ERROR) << "outputs.size() == " << outputs.size();
  auto prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);
  if (!prim->HasAttr(expander::composite::kCompFuncGraph)) {
  // if (!prim->HasAttr("curr_key")) {
    MS_LOG(EXCEPTION) << "No expand_func_graph attr found.";
  }
  // auto curr_key = GetValue<std::string>(prim->GetAttr("curr_key"));
  // auto func_key = curr_key + "_" + expander::composite::kCompFuncGraph;
  // auto expand_fg = prim->GetAttr(func_key)->cast<FuncGraphPtr>();

  auto expand_fg = prim->GetAttr(expander::composite::kCompFuncGraph)->cast<FuncGraphPtr>();
  MS_EXCEPTION_IF_NULL(expand_fg);
  // MS_EXCEPTION_IF_CHECK_FAIL(prim->HasAttr(expander::composite::kOrigOutSize), "Composite graph original output size is not recorded.");
  AnfNodePtrList todos;
  // if (output_to_wksp) {
  todos = GetTopoSortKernels(expand_fg);
  // } else {
  //   todos = GetTopoSortKernelsV1(expand_fg);
  // }
  auto param = expand_fg->parameters();
  for (size_t i = 0; i < inputs.size(); ++i) {
    MS_LOG(ERROR) << "No " << i << " input = " << inputs[i];
  }
  
  for (size_t i = 0; i < param.size(); ++i) {
    auto p = param[i];
    MS_LOG(ERROR) << "Regist param " << p << " : " << p->DebugString();
    if (i >= inputs.size()) {
      MS_LOG(ERROR) << "Cannot find " << i << "-th parameter in input value";
      continue;
    }
    auto tensor_ptr = GetDependValueByConstTensor(p);
    if (copy_data_ && tensor_ptr) {
      auto address = std::make_shared<kernel::Address>(tensor_ptr->data_c(), tensor_ptr->Size());
      inputs[i]->SetHostData(address);
    }
    dataflow_map[p] = std::make_shared<MetaOpDataFlow>(MetaOpDataSource::Input, i, inputs[i]);
  }

  if (prim->HasAttr("is_extent_graph")) {
    output_to_wksp = !GetValue<bool>(prim->GetAttr("is_extent_graph"));
  }
  MS_LOG(ERROR) << " output_to_wksp = " << output_to_wksp;
  // output_to_wksp = !prim->HasAttr("is_extent_graph");

  for (const auto &anf_node : todos) {
    auto kernel = anf_node->cast<CNodePtr>();
    auto meta_prim = GetCNodePrimitive(kernel);
    auto kernel_name = GetCNodePrimitive(kernel)->name();
    auto is_registered = Factory<NativeGpuKernelMod>::Instance().IsRegistered(kernel_name);
    MS_LOG(ERROR) << "Start to create meta kernel mod " << kernel_name << " : " << kernel << " is_registered = " << is_registered;
    auto kernel_mod_info = std::make_shared<MetaKernelModInfo>();

    for (size_t i = 1; i < kernel->size(); ++i) {
      auto todo_input = kernel->input(i);
      MS_LOG(ERROR) << "Input " << todo_input << " : " << todo_input->DebugString();
      PackInput(todo_input, kernel_mod_info, is_registered);
    }
    size_t kidx = 0;
    if (meta_prim->HasAttr(expander::composite::kOrigOutIdx)) {
      kidx = GetValue<size_t>(meta_prim->GetAttr(expander::composite::kOrigOutIdx));
      MS_LOG(ERROR) << "Orig out " << kidx;

      output_to_wksp = false;
    } else if (meta_prim->HasAttr(expander::composite::kCompOutIdx)) {
      kidx = GetValue<size_t>(meta_prim->GetAttr(expander::composite::kCompOutIdx));
      MS_LOG(ERROR) << "Comp out " << kidx;

      output_to_wksp = false;
    } else {
      MS_LOG(ERROR) << "Cannot determine output idx!";
      output_to_wksp = true;
    }

    if (output_to_wksp) {
      MS_LOG(ERROR) << "Pack output to workspace!";
      PackOutput(kernel, kernel_mod_info, is_registered);
      MS_LOG(ERROR) << "Pack " << kernel_mod_info->out_data_flow.size() << " output";
    } else {
      kernel_mod_info->out_data_flow.push_back(
        std::make_shared<MetaOpDataFlow>(MetaOpDataSource::Output, kidx, outputs[kidx]));
      // kernel_mod_info->outputs.push_back(outputs[kidx]);
      kernel_mod_info->output_format.push_back(FormatEnumToString(outputs[kidx]->GetFormat()));
      kernel_mod_info->outputs_device_type.push_back(outputs[kidx]->GetDtype());
      MS_LOG(ERROR) << "output format " << kernel_mod_info->output_format.back() <<" type " << kernel_mod_info->outputs_device_type.back();
    }
    std::shared_ptr<NativeGpuKernelMod> gpu_kernel_mod = nullptr;
    if (is_registered) {
      MS_LOG(ERROR) << "IsRegistered!";
      gpu_kernel_mod = Factory<NativeGpuKernelMod>::Instance().Create(kernel_name);
    } else {
      MS_LOG(ERROR) << "NEWCREATE!";
      auto kernel_build_info_builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
      kernel_build_info_builder->SetInputsFormat(kernel_mod_info->input_format);
      kernel_build_info_builder->SetOutputsFormat(kernel_mod_info->output_format);
      kernel_build_info_builder->SetInputsDeviceType(kernel_mod_info->inputs_device_type);
      kernel_build_info_builder->SetOutputsDeviceType(kernel_mod_info->outputs_device_type);

      auto kernel_info = std::make_shared<device::KernelInfo>();
      anf_node->set_kernel_info(kernel_info);
      AnfAlgo::SetSelectKernelBuildInfo(kernel_build_info_builder->Build(), anf_node.get());
      gpu_kernel_mod =
        (std::shared_ptr<NativeGpuKernelMod>)(NativeGpuKernelModFactory::GetInstance().Create(kernel_name, kernel));
    }
    MS_LOG(ERROR) << "gpu_kernel_mod = " << gpu_kernel_mod;
    if (!gpu_kernel_mod) {
      MS_LOG(EXCEPTION) << "Build meta gpu kernel op[" << kernel->fullname_with_scope() << "] failed";
    }

    kernel_mod_info->kernel_mod_ptr = gpu_kernel_mod;

    kernel_mod_info->base_operator = CreateOperatorByCNode(kernel);
    MS_LOG(ERROR) << "kernel_mod_info->base_operator = " << kernel_mod_info->base_operator;
    MS_LOG(ERROR) << "Pack " << kernel_mod_info->out_data_flow.size() << " output";
    MS_LOG(ERROR) << " back = " << kernel_mod_info->out_data_flow.back();
    dataflow_map[kernel] = kernel_mod_info->out_data_flow.back();  // TODO: how to deal with multiple-outputs cases?
    kernel_mod_list_.push_back(kernel_mod_info);
  }
  for (auto kernel_mod_info : kernel_mod_list_) {
    auto gpu_kernel_mod = kernel_mod_info->kernel_mod_ptr;
    auto kernel_name = kernel_mod_info->Name();
    if (kernel_name == "Cast") {
      kernel_mod_info->in_data_flow.pop_back();
    }
    kernel_mod_info->ReloadInputTensorPtr();

    kernel_mod_info->ReloadOutputTensorPtr();
    MS_LOG(ERROR) << "start init, " << kernel_mod_info->inputs.size() << " input " << kernel_mod_info->outputs.size() << " output";

    auto res = gpu_kernel_mod->Init(kernel_mod_info->base_operator, kernel_mod_info->inputs, kernel_mod_info->outputs);
    MS_LOG(ERROR) << "init res = " << res;
    MS_EXCEPTION_IF_ZERO(kernel_name + " init res", res);
  }
}

bool CompositeOpGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  MS_LOG(ERROR) << "CompositeOpGpuKernelMod: " << this;
  auto kernel_name_ = base_operator->name();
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
  // std::vector<size_t> meta_out_size_list;
  // std::vector<size_t> meta_wksp_size_list;
  for (auto info : kernel_mod_list_) {
    auto res = info->kernel_mod_ptr->Resize(info->base_operator, info->inputs, info->outputs);
    if (res != 0) {
      MS_LOG(ERROR) << info->base_operator->name() << " Resize fail";
      return res;
    }
    auto out_size_list = info->kernel_mod_ptr->GetOutputSizeList();
    for (size_t i = 0; i < out_size_list.size(); ++i) {
      auto size = out_size_list[i];
      if (i >= info->out_data_flow.size() || info->out_data_flow[i]->source != MetaOpDataSource::Workspace) {
        continue;
      }
      info->out_data_flow[i]->index = workspace_size_list_.size();

    // for (auto size : info->kernel_mod_ptr->GetOutputSizeList()) {
      // std::cout << "Kernel out size " << size << " add to workspace\n";
      // info->out_data_flow.push_back(std::make_shared<MetaOpDataFlow>(MetaOpDataSource::Workspace, workspace_size_list_.size()));
      workspace_size_list_.push_back(size);
    }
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
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Dense,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("Dense"); });

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, IntToIndex,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("IntToIndex"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, TensorSetItem,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("TensorSetItem"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, TensorSetItemByTensor,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("TensorSetItemByTensor"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, TensorSetItemBySlice,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("TensorSetItemBySlice"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, TensorSetItemByEllipsis,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("TensorSetItemByEllipsis"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, TensorGetItem,
                                 []() { return std::make_shared<CompositeOpGpuKernelMod>("TensorGetItem"); });

}  // namespace kernel
}  // namespace mindspore
