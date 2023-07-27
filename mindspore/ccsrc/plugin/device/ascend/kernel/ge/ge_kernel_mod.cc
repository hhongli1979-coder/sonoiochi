/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/ge/ge_kernel_mod.h"
#include <algorithm>
#include <memory>
#include <map>
#include <vector>
#include "runtime/rt.h"
#include "utils/log_adapter.h"
#include "include/common/utils/convert_utils.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "plugin/device/ascend/hal/hardware/ascend_graph_optimization.h"
#include "plugin/device/ascend/hal/hardware/ge_utils.h"
#include "transform/graph_ir/transform_util.h"
#include "include/transform/graph_ir/utils.h"
#include "include/common/utils/scoped_long_running.h"
#include "plugin/device/ascend/hal/device/ascend_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
transform::TensorOrderMap GetParams(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  transform::TensorOrderMap res;
  for (auto &anf_node : anf_graph->parameters()) {
    MS_EXCEPTION_IF_NULL(anf_node);
    auto para = anf_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (para->has_default()) {
      auto value = para->default_param();
      MS_EXCEPTION_IF_NULL(value);
      auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
      MS_EXCEPTION_IF_NULL(tensor);
      // need ref shape when auto parallel
      auto build_shape = para->abstract()->BuildShape();
      if (build_shape != nullptr) {
        (void)tensor->set_shape(build_shape->cast<abstract::ShapePtr>()->shape());
        MS_LOG(INFO) << "ref abstract Parameter: " << para->name() << ", tensor: " << tensor->ToString();
      }
      res.emplace(para->name(), tensor);
      MS_LOG(DEBUG) << "Parameter " << para->name() << " has default value.";
    }
  }
  return res;
}

void BuildDFGraph(const FuncGraphPtr &anf_graph, const transform::TensorOrderMap &init_inputs_map,
                  bool export_air = false) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  (void)setenv("GE_TRAIN", device::ascend::IsGeTrain() ? "1" : "0", 1);
  if (!device::ascend::AddDFGraph(anf_graph, init_inputs_map, export_air)) {
    MS_LOG(EXCEPTION) << "GenConvertor failed";
  }
  // create ge session
  device::ascend::GeDeviceResManager::CreateSessionAndGraphRunner(device::ascend::IsGeTrain());
}
}  // namespace

GeKernelMod::GeKernelMod(const AnfNodePtr &anf_node_ptr) : AscendKernelMod(anf_node_ptr) { Init(anf_node_ptr); }

void GeKernelMod::Init(const AnfNodePtr &anf_node_ptr) {
  auto sub_graph = GetCNodeFuncGraph(anf_node_ptr);
  MS_EXCEPTION_IF_NULL(sub_graph);
  graph_name_ = sub_graph->ToString();
  // TODO: covert FuncGraph to KernelGraph?
  // KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(sub_graph);
  // MS_EXCEPTION_IF_NULL(kg);
  // device::ascend::AscendGraphOptimization::GetInstance().OptimizeGEGraph(kg);
  BuildDFGraph(sub_graph, GetParams(sub_graph));
}

int GeKernelMod::Resize(const std::vector<KernelTensorPtr> &inputs, const std::vector<KernelTensorPtr> &outputs,
                        const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(op_, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  inputs_shape_.clear();
  outputs_shape_.clear();
  inputs_type_.clear();
  outputs_type_.clear();
  for (size_t i = 0; i < inputs.size(); i++) {
    MS_EXCEPTION_IF_NULL(inputs[i]);
    auto shape = inputs[i]->GetShapeVector();
    inputs_shape_.push_back(shape);
    inputs_type_.push_back(inputs[i]->GetDtype());
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    MS_EXCEPTION_IF_NULL(outputs[i]);
    auto shape = outputs[i]->GetShapeVector();
    outputs_shape_.push_back(shape);
    outputs_type_.push_back(outputs[i]->GetDtype());
  }
  return KRET_OK;
}

bool GeKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  if (inputs.size() != inputs_shape_.size()) {
    MS_LOG(EXCEPTION) << "inputs addr size: " << inputs.size()
                      << " is not equal to inputs shape size: " << inputs_shape_.size();
  }
  if (outputs.size() != outputs_shape_.size()) {
    MS_LOG(EXCEPTION) << "outputs addr size: " << outputs.size()
                      << " is not equal to outputs shape size: " << outputs_shape_.size();
  }
  // stream sync
  if (rtStreamSynchronize(stream_ptr) != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call runtime rtStreamSynchronize failed, ge graph name: " << graph_name_;
  }
  // 1. Construct GE input tensors
  /*std::vector<std::shared_ptr<GeTensor>> ge_inputs;
  for (size_t i = 0; i < inputs.size(); i++) {
    auto desc = transform::TransformUtil::GetGeTensorDesc(inputs_shape_[i], inputs_type_[i], kOpFormat_NCHW);
    if (desc == nullptr) {
      MS_LOG(EXCEPTION) << "Failed to get Tensor Desc";
    }
    auto ge_tensor = std::make_shared<GeTensor>(*desc);
    if (ge_tensor == nullptr) {
      MS_LOG(EXCEPTION) << "Failed to converter input " << i << " ME Tensor to GE Tensor";
    }
    ge_tensor->SetData(static_cast<uint8_t *>(inputs[i]->addr), inputs[i]->size, [](void *) {});
    ge_inputs.emplace_back(ge_tensor);
  }*/
  /*std::vector<tensor::TensorPtr> input_tensors;
  for (size_t i = 0; i < inputs.size(); ++i) {
    MS_EXCEPTION_IF_NULL(inputs[i]);
    auto output_addr = std::make_shared<device::ascend::AscendDeviceAddress>(inputs[i]->addr, inputs[i]->size);
    auto shapes = inputs_shape_[i];
    auto host_type = inputs_type_[i];
    auto tensor = std::make_shared<tensor::Tensor>(host_type, shapes);
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->set_device_address(output_addr, false);
    tensor->data_sync();
    (void)input_tensors.emplace_back(std::move(tensor));
  }
  auto ge_inputs = transform::ConvertInputTensors(input_tensors, kOpFormat_NCHW);*/
  std::vector<std::shared_ptr<GeTensor>> ge_inputs;
  for (size_t i = 0; i < inputs.size(); i++) {
    MS_EXCEPTION_IF_NULL(inputs[i]);
    auto desc = transform::TransformUtil::GetGeTensorDesc(inputs_shape_[i], inputs_type_[i], kOpFormat_NCHW);
    if (desc == nullptr) {
      MS_LOG(EXCEPTION) << "Failed to get Tensor Desc";
    }
    uint8_t *host_addr = nullptr;
    aclrtMallocHost((void **)&host_addr, inputs[i]->size);
    MS_LOG(WARNING) << inputs[i]->addr << " " << inputs[i]->size;
    if (aclrtMemcpy(host_addr, inputs[i]->size, inputs[i]->addr, inputs[i]->size, ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "input[" << i << "] rtMemcpy failed, ge graph name: " << graph_name_;
    }
    auto ge_tensor = std::make_shared<GeTensor>(*desc, host_addr, inputs[i]->size);
    MS_EXCEPTION_IF_NULL(ge_tensor);
    ge_inputs.emplace_back(ge_tensor);
    aclrtFreeHost(host_addr);
  }
  // 2. Run GE graph
  transform::RunOptions run_options;
  run_options.name = graph_name_;
  auto graph_runner = transform::GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(EXCEPTION) << "Can not found GraphRunner.";
  }
  std::vector<transform::GeTensorPtr> ge_outputs;
  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    MS_LOG(DEBUG) << "Run graph begin, inputs size is: " << inputs.size();
    transform::Status ret = transform::RunGraphAsync(graph_runner, run_options, ge_inputs, &ge_outputs);
    MS_LOG(DEBUG) << "Run graph finish, outputs size is: " << ge_outputs.size();
    if (ret == transform::Status::NOT_FOUND) {
      MS_LOG(WARNING) << "The Graph[" << graph_name_ << "] is not found, skip run it.";
      return true;
    } else if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Exec Graph[" << graph_name_ << "] failed";
    }
  }
  // 3. Copy GE output tensors
  if (ge_outputs.size() != outputs.size()) {
    MS_LOG(EXCEPTION) << "outputs addr size: " << outputs.size()
                      << " is not equal to ge outputs: " << ge_outputs.size();
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    MS_EXCEPTION_IF_NULL(outputs[i]);
    MS_EXCEPTION_IF_NULL(ge_outputs[i]);
    if (aclrtMemcpy(outputs[i]->addr, outputs[i]->size, static_cast<const void *>(ge_outputs[i]->GetData()),
                    outputs[i]->size, ACL_MEMCPY_DEVICE_TO_DEVICE) != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "output[" << i << "] rtMemcpy failed, ge graph name: " << graph_name_;
    }
  }
  return true;
}

std::vector<TaskInfoPtr> GeKernelMod::GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                              const std::vector<AddressPtr> &, uint32_t) {
  MS_LOG(EXCEPTION) << "GE kernel do not support task sink mode.";
  return {};
}
}  // namespace kernel
}  // namespace mindspore
