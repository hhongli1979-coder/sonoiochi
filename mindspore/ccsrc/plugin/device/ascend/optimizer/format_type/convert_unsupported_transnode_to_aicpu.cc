/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/format_type/convert_unsupported_transnode_to_aicpu.h"
#include <memory>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "kernel/kernel_build_info.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kFirstInputIndex = 0;
constexpr size_t kFirstOutputIndex = 0;
static const std::map<ShapeVector, ShapeVector> trans_data_black_map = {
  {{7, 7, 1, 24}, {49, 2, 16, 16}},   {{3, 1, 16, 16}, {16, 1, 1, 3}},     {{9, 1, 16, 16}, {48, 1, 1, 3}},
  {{18, 1, 16, 16}, {96, 1, 1, 3}},   {{6, 1, 16, 16}, {24, 1, 1, 3}},     {{6, 1, 16, 16}, {32, 1, 1, 3}},
  {{15, 1, 16, 16}, {72, 1, 1, 3}},   {{45, 1, 16, 16}, {144, 1, 1, 5}},   {{9, 1, 16, 16}, {40, 1, 1, 3}},
  {{15, 1, 16, 16}, {48, 1, 1, 5}},   {{24, 1, 16, 16}, {120, 1, 1, 3}},   {{45, 1, 16, 16}, {240, 1, 1, 3}},
  {{90, 1, 16, 16}, {480, 1, 1, 3}},  {{15, 1, 16, 16}, {80, 1, 1, 3}},    {{39, 1, 16, 16}, {200, 1, 1, 3}},
  {{36, 1, 16, 16}, {184, 1, 1, 3}},  {{21, 1, 16, 16}, {112, 1, 1, 3}},   {{30, 1, 16, 16}, {160, 1, 1, 3}},
  {{126, 1, 16, 16}, {672, 1, 1, 3}}, {{420, 1, 16, 16}, {1344, 1, 1, 5}}, {{70, 1, 16, 16}, {224, 1, 1, 5}},
  {{180, 1, 16, 16}, {960, 1, 1, 3}}, {{64, 1, 3, 5, 5}, {75, 4, 16, 16}}};
}  // namespace

const BaseRef ConvertUnSupportNodeToAICPU::DefinePattern() const {
  VarPtr X = std::make_shared<Var>();
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({X, Xs});
}

const AnfNodePtr ConvertUnSupportNodeToAICPU::Process(const mindspore::FuncGraphPtr &,
                                                      const mindspore::AnfNodePtr &node,
                                                      const mindspore::EquivPtr &) const {
  if (node == nullptr || !node->isa<CNode>()) {
    return nullptr;
  }
  auto node_name = common::AnfAlgo::GetCNodeName(node);
  if (node_name != prim::kPrimTransData->name() && node_name != prim::kPrimCast->name()) {
    return nullptr;
  }
  auto kernel_builder_info = AnfAlgo::GetSelectKernelBuildInfo(node);
  bool skip_aicore_checksupported = false;
  if (node_name == prim::kPrimTransData->name() && common::AnfAlgo::HasNodeAttr(kAttrGroups, node->cast<CNodePtr>()) &&
      common::AnfAlgo::GetNodeAttr<int64_t>(node, kAttrGroups) > 1) {
    auto input_shape = AnfAlgo::GetInputDeviceShape(node, kFirstInputIndex);
    auto output_shape = AnfAlgo::GetOutputDeviceShape(node, kFirstOutputIndex);
    if (trans_data_black_map.count(input_shape) != 0 && trans_data_black_map.at(input_shape) == output_shape) {
      skip_aicore_checksupported = true;
    }
  }
  if (!skip_aicore_checksupported && CheckAICoreSupportedSpec(node, kernel_builder_info)) {
    return nullptr;
  } else if (CheckAICPUSupportedSpec(node, kernel_builder_info)) {
    auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>(kernel_builder_info);
    MS_EXCEPTION_IF_NULL(builder);
    builder->SetKernelType(AICPU_KERNEL);
    AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), node.get());
    common::AnfAlgo::SetNodeAttr(kAttrIsAiCpuKernel, MakeValue(true), node);
  } else {
    MS_LOG(EXCEPTION) << "Kernel " << kernel_builder_info->ToString() << "is not supported in AiCPU & AiCore : node ["
                      << node->DebugString() << "]" << trace::DumpSourceLines(node);
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
