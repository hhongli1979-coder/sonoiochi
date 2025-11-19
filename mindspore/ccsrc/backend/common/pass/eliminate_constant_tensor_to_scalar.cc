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

#include "backend/common/pass/eliminate_constant_tensor_to_scalar.h"

#include <vector>

#include "ir/tensor.h"
#include "mindspore/ops/op_def/arithmetic_ops.h"
#include "mindspore/core/include/abstract/abstract_value.h"
#include "mindspore/core/include/utils/log_adapter.h"
#include "mindspore/ccsrc/include/backend/anf_runtime_algorithm.h"
#include "mindspore/ops/kernel/include/common/common_utils.h"
#include "mindspore/core/include/ir/core_ops_primitive.h"

namespace mindspore::opt {
namespace {
void SetKernelInfoForScalarNode(const FuncGraphPtr &func_graph, const ValueNodePtr &value_node) {
  MS_EXCEPTION_IF_NULL(value_node);
  auto kernel_info = std::make_shared<device::KernelInfo>();
  MS_EXCEPTION_IF_NULL(kernel_info);
  value_node->set_kernel_info(kernel_info);
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();

  auto type_id = value_node->value()->type()->type_id();
  std::vector<std::string> inputs_format = {kOpFormat_DEFAULT};
  std::vector<TypeId> inputs_type = {type_id};
  std::vector<std::string> outputs_format = {kOpFormat_DEFAULT};
  std::vector<TypeId> outputs_type = {type_id};

  auto abs_type = AnfAlgo::GetAbstractObjectType(value_node->abstract());
  std::vector<kernel::KernelObjectType> input_obj_type = {kernel::TypeIdToKernelObjectType(abs_type)};
  std::vector<kernel::KernelObjectType> output_obj_type = {kernel::TypeIdToKernelObjectType(abs_type)};

  builder->SetInputsFormat(inputs_format);
  builder->SetInputsDeviceType(inputs_type);
  builder->SetOutputsFormat(outputs_format);
  builder->SetOutputsDeviceType(outputs_type);
  builder->SetInputsKernelObjectType(input_obj_type);
  builder->SetOutputsKernelObjectType(output_obj_type);
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), value_node.get());
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  kernel_graph->AddValueNodeToGraph(value_node);
}
}  // namespace

bool EliminateConstantTensorToScalar::DoEliminateConstantTensorToScalar(const FuncGraphPtr &func_graph,
                                                                        const FuncGraphManagerPtr &manager) {
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  const auto &execution_order = kernel_graph->execution_order();
  std::vector<CNodePtr> tensor_to_scalar_cnode_list;
  for (const CNodePtr &cnode : execution_order) {
    if (IsPrimitiveCNode(cnode, prim::kPrimTensorToScalar)) {
      tensor_to_scalar_cnode_list.push_back(cnode);
    }
  }
  bool change = false;
  for (const auto &tensor_to_scalar_cnode : tensor_to_scalar_cnode_list) {
    auto input_node = tensor_to_scalar_cnode->input(kIndex1);
    while (IsPrimitiveCNode(input_node, prim::kPrimDepend)) {
      input_node = input_node->cast<CNodePtr>()->input(kIndex1);
    }
    if (!IsValueNode<mindspore::tensor::Tensor>(input_node)) {
      continue;
    }
    auto input_value_node = GetValueNode(input_node);
    MS_EXCEPTION_IF_NULL(input_value_node);
    auto input_tensor = input_value_node->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(input_tensor);
    if (input_tensor->data_type_c() != static_cast<int>(TypeId::kNumberTypeInt64) || input_tensor->DataSize() != 1) {
      MS_LOG(ERROR) << "Failed to get value from tensor, skip it.";
      continue;
    }
    auto data_ptr = static_cast<int64_t *>(input_tensor->data_c());
    auto value = data_ptr[0];
    auto new_value_node = NewValueNode(MakeValue<int64_t>(value));
    SetKernelInfoForScalarNode(func_graph, new_value_node);
    new_value_node->set_abstract(std::make_shared<abstract::AbstractScalar>(value));
    manager->Replace(tensor_to_scalar_cnode, new_value_node);
    change = true;
  }
  return change;
}

bool EliminateConstantTensorToScalar::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  if (kernel_graph == nullptr) {
    MS_LOG(DEBUG) << "Failed convert func_graph to kernel_graph, skip it.";
    return false;
  }
  MS_LOG(DEBUG) << "Status record: start eliminate constant tensor_to_scarlar optimization. graph id: "
                << kernel_graph->graph_id();
  auto ret = DoEliminateConstantTensorToScalar(func_graph, manager);
  MS_LOG(DEBUG) << "Status record: end eliminate constant tensor_to_scarlar optimization. graph id: "
                << kernel_graph->graph_id();
  return ret;
}
}  // namespace mindspore::opt
