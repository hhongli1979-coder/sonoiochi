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
  for (size_t i = 0; i < inputs.size(); i++) {
    MS_EXCEPTION_IF_NULL(inputs[i]);
    auto shape = inputs[i]->GetShapeVector();
    inputs_shape_.push_back(shape);
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    MS_EXCEPTION_IF_NULL(outputs[i]);
    auto shape = outputs[i]->GetShapeVector();
    outputs_shape_.push_back(shape);
  }
  return KRET_OK;
}

bool GeKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  MS_LOG(INFO) << "launch ge kernel";
  return true;
}

std::vector<TaskInfoPtr> GeKernelMod::GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                              const std::vector<AddressPtr> &, uint32_t) {
  MS_LOG(EXCEPTION) << "GE kernel do not support task sink mode.";
  return {};
}
}  // namespace kernel
}  // namespace mindspore
