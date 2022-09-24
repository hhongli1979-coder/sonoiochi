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

#include "runtime/pynative/op_compiler.h"

#include <memory>
#include <vector>
#include <algorithm>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/pynative/op_runtime_info.h"
#include "runtime/device/device_address_utils.h"

namespace mindspore {
using runtime::DeviceAddressUtils;
namespace pynative {
namespace {
constexpr auto kNeedUpdateShape = "need_update_shape";
constexpr auto kActualTensorShape = "actual_tensor_shape";

void UpdateRefInfoBeforeCreateKernel(const session::BackendOpRunInfoPtr &op_run_info, const KernelGraphPtr &graph) {
  // Building Graph and Create Kernel is async, under pynative mode.Ref info is bind with kernel.
  // So need to get ref info to generate output addr, before create kernel.
  if (op_run_info->base_op_run_info.device_target != kCPUDevice &&
      op_run_info->base_op_run_info.device_target != kGPUDevice) {
    // just ascend ref mode is diff with cpu and gpu
    return;
  }

  AnfAlgo::AddOutInRefToGraph(graph);
}

void CreateDeviceAddressWithoutWorkspace(const KernelGraphPtr &graph, const DeviceContext *device_context,
                                         bool is_gradient_out) {
  DeviceAddressUtils::CreateParameterDeviceAddress(device_context, graph);
  DeviceAddressUtils::CreateValueNodeDeviceAddress(device_context, graph);
  DeviceAddressUtils::CreateKernelOutputDeviceAddress(device_context, graph, is_gradient_out);
  DeviceAddressUtils::UpdateDeviceAddressForInplaceNode(graph);
  DeviceAddressUtils::UpdateDeviceAddressForRefNode(graph);
}
}  // namespace

OpCompiler::OpCompiler() { session_ = session::SessionFactory::Get().Create(kSessionBasic); }

OpCompiler &OpCompiler::GetInstance() {
  static OpCompiler instance;
  return instance;
}

OpCompilerInfoPtr OpCompiler::Compile(const session::BackendOpRunInfoPtr &op_run_info, bool *single_op_cache_hit,
                                      device::DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  MS_EXCEPTION_IF_NULL(device_context);
  auto graph_info = op_run_info->base_op_run_info.graph_info;
  auto iter = op_compiler_infos_.find(graph_info);
  // Check if the graph cache exists.
  auto &op_executor = runtime::OpExecutor::GetInstance();
  if (iter != op_compiler_infos_.end() && op_executor.BuildQueueEmpty()) {
    const auto &op_compiler_info = iter->second;
    MS_EXCEPTION_IF_NULL(op_compiler_info);
    *single_op_cache_hit = true;
    return iter->second;
  }
  *single_op_cache_hit = false;
  // Generate kernel graph.
  MS_EXCEPTION_IF_NULL(session_);
  KernelGraphPtr graph = session_->ConstructSingleOpGraph(
    op_run_info, op_run_info->base_op_run_info.input_tensor, op_run_info->base_op_run_info.input_mask,
    device_context->GetDeviceType() == device::DeviceType::kAscend);
  MS_EXCEPTION_IF_NULL(graph);

  graph->set_run_mode(device::RunMode::kKernelMode);
  graph->set_is_from_single_op(true);
  // session_ is SessionBasic, AscendUnifyMindIR has not been executed.
  auto deprecated_kernel_executor =
    dynamic_cast<device::DeprecatedKernelExecutor *>(device_context->kernel_executor_.get());
  if (deprecated_kernel_executor != nullptr) {
    deprecated_kernel_executor->UnifyMindIR(graph);
  } else {
    opt::CommonUnifyMindIR(graph);
  }

  // Select kernel and optimize
  device_context->kernel_executor_->OptimizeGraph(graph);

  UpdateRefInfoBeforeCreateKernel(op_run_info, graph);

  // Create device address for all anf nodes of graph.
  CreateDeviceAddressWithoutWorkspace(graph, device_context, op_run_info->is_gradient_out);

  auto output_nodes = graph->outputs();
  std::vector<KernelWithIndex> outputs_with_index;
  for (auto &node : output_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    (void)outputs_with_index.emplace_back(common::AnfAlgo::VisitKernelWithReturnType(node, 0, false));
  }
  AnfAlgo::UpdateGraphValidRefPair(graph);

  auto op_compiler_info =
    std::make_shared<OpCompilerInfo>(graph_info, graph->graph_id(), graph, outputs_with_index, device_context, false);

  py::gil_scoped_acquire acquire_gil;
  op_compiler_infos_[graph_info] = op_compiler_info;
  return op_compiler_info;
}

void OpCompiler::BatchBuild(const std::vector<KernelGraphPtr> &graphs, const DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(device_context);
  std::vector<CNodePtr> node_to_build;
  for (const auto &graph : graphs) {
    const auto &nodes = graph->execution_order();
    (void)std::copy(nodes.begin(), nodes.end(), std::back_inserter(node_to_build));
  }
  // Kernel build
  device_context->kernel_executor_->CreateKernel(node_to_build);

  for (const auto &graph : graphs) {
    device_context->kernel_executor_->PreprocessBeforeRun(graph);
    DeviceAddressUtils::CreateKernelWorkspaceDeviceAddress(device_context, graph);
    // Need to execute after PreprocessBeforeRunSingleOpGraph
    runtime::OpRuntimeInfo::CacheGraphOpRuntimeInfo(graph);
  }
}

void OpCompiler::SetActualShapeForTensor(const string &op_name, const tensor::TensorPtr &tensor,
                                         const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->has_user_data(kNeedUpdateShape)) {
    auto id = tensor->id();
    if (tensor->has_user_data(kActualTensorId)) {
      auto id_v = tensor->user_data<std::string>(kActualTensorId);
      MS_EXCEPTION_IF_NULL(id_v);
      id = *(id_v.get());
    }
    const auto it = id_with_shape_.find(id);
    if (it == id_with_shape_.end()) {
      MS_LOG(EXCEPTION) << "Can not find tensor " << id << " in id_with_shape_";
    }
    MS_LOG(DEBUG) << "Set op " << op_name << " input tensor " << id << " real shape " << it->second;
    tensor->set_shape(it->second);
  }
  const auto &actual_abs = std::make_shared<abstract::AbstractTensor>(tensor->Dtype(), tensor->shape());
  node->set_abstract(actual_abs);
  // Just used for roll back. For not have dynamic op, but have dynamic cnode info
  node->set_user_data(kActualAbstract, actual_abs);
}

void OpCompiler::SetGraphInputNodeToActualAbstract(const session::BackendOpRunInfoPtr &op_run_info,
                                                   const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (!op_run_info->base_op_run_info.has_dynamic_output && !op_run_info->base_op_run_info.has_dynamic_input) {
    return;
  }
  const auto &tensor_mask = op_run_info->base_op_run_info.input_mask;
  const auto &input_tensors = op_run_info->base_op_run_info.input_tensor;
  auto &graph_inputs = graph->inputs();
  size_t graph_input_size = graph_inputs.size();
  // For graph inputs, which exclude value nodes
  for (size_t i = 0, j = 0; i < op_run_info->base_op_run_info.input_tensor.size() && j < graph_input_size; ++i) {
    if (tensor_mask[i] == kValueNodeTensorMask) {
      continue;
    }
    // kNeedUpdateShape is set for dynamic shape output tensors
    // base_shape_ptr used for net input tensor
    if (input_tensors[i]->has_user_data(kNeedUpdateShape) || input_tensors[i]->base_shape_ptr() != nullptr) {
      SetActualShapeForTensor(op_run_info->base_op_run_info.op_name, input_tensors[i], graph_inputs[j]);
    }
    ++j;
  }
  // For value nodes
  for (const auto &value_node : graph->graph_value_nodes()) {
    auto node_value = value_node->value();
    MS_EXCEPTION_IF_NULL(node_value);
    if (node_value->isa<tensor::Tensor>()) {
      auto tensor = node_value->cast<tensor::TensorPtr>();
      if (tensor->has_user_data(kNeedUpdateShape)) {
        SetActualShapeForTensor(op_run_info->base_op_run_info.op_name, tensor, value_node);
      }
    }
  }
}

void OpCompiler::SetTensorUpdateShapeFlag(const tensor::TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  static auto v = MakeValue(kNeedUpdateShape);
  tensor->set_user_data(kNeedUpdateShape, v);
}

void OpCompiler::SetIdWithRealShape(const tensor::TensorPtr &tensor, const ShapeVector &shape) {
  MS_EXCEPTION_IF_NULL(tensor);
  id_with_shape_[tensor->id()] = shape;
  tensor->set_user_data(kActualTensorShape, std::make_shared<ShapeVector>(shape));
}

void OpCompiler::ClearOpCache(const GraphInfo &graph_info) { op_compiler_infos_.erase(graph_info); }

void OpCompiler::ClearIdCache() { id_with_shape_.clear(); }

void OpCompiler::ClearAllCache() {
  op_compiler_infos_.clear();
  id_with_shape_.clear();
}
}  // namespace pynative
}  // namespace mindspore
