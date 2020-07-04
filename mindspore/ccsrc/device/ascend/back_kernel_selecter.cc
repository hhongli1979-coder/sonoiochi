/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "device/ascend/back_kernel_selecter.h"
#include "pre_activate/common/helper.h"
#include "session/anf_runtime_algorithm.h"
namespace mindspore {
namespace device {
namespace ascend {
std::shared_ptr<OutInfo> BackKernelSelecter::GetRealOutputNodeInfo(const CNodePtr &cnode) {
  std::shared_ptr<OutInfo> out_infos = std::make_shared<OutInfo>();
  auto out_infos_inserter = [&out_infos](OutputIndex out_index, const NodePair &node_pair) -> void {
    if (out_infos->find(out_index) != out_infos->end()) {
      (*out_infos)[out_index].emplace_back(node_pair);
    } else {
      (*out_infos)[out_index] = {node_pair};
    }
  };
  auto out_nodes_with_index = opt::GetRealNodeUsedList(graph_, cnode);
  MS_EXCEPTION_IF_NULL(out_nodes_with_index);
  for (const auto &out_node_index : *out_nodes_with_index) {
    auto node = out_node_index.first;
    auto out_index = IntToSize(out_node_index.second - 1);
    auto name = AnfAlgo::GetCNodeName(node);
    if (AnfAlgo::IsRealKernel(node)) {
      for (InputIndex index = 0; index < AnfAlgo::GetInputTensorNum(node); ++index) {
        auto input_node = AnfAlgo::GetInputNode(node->cast<CNodePtr>(), index);
        if (input_node != cnode) {
          continue;
        }
        NodePair node_pair = {node, index};
        out_infos_inserter(out_index, node_pair);
      }
    } else if (name == prim::kPrimTupleGetItem->name() || name == prim::kPrimDepend->name()) {
      auto next_out_info = GetRealOutputNodeInfo(node->cast<CNodePtr>());
      for (const auto &next_out : *next_out_info) {
        for (const auto &node_pair : next_out.second) {
          out_infos_inserter(out_index, node_pair);
        }
      }
    }
  }
  return out_infos;
}

std::vector<std::string> BackKernelSelecter::InferedOutputFormat(const CNodePtr &cnode) {
  auto output_size = AnfAlgo::GetOutputTensorNum(cnode);
  std::vector<string> infer_formats(output_size, kOpFormat_DEFAULT);
  std::vector<TypeId> infer_dtype;
  for (size_t index = 0; index < output_size; ++index) {
    infer_dtype.emplace_back(AnfAlgo::GetOutputInferDataType(cnode, index));
  }
  auto node_out_info_list = GetRealOutputNodeInfo(cnode);
  for (OutputIndex index = 0; index < AnfAlgo::GetOutputTensorNum(cnode); ++index) {
    auto iter = node_out_info_list->find(index);
    if (iter == node_out_info_list->end()) {
      continue;
    }
    std::vector<string> output_nodes_format;
    for (const auto &node_with_idx : iter->second) {
      output_nodes_format.emplace_back(AnfAlgo::GetInputFormat(node_with_idx.first, node_with_idx.second));
      infer_formats.emplace_back(opt::GetInferedFormat(output_nodes_format));
    }
  }
  return infer_formats;
}

kernel::KernelBuildInfoPtr BackKernelSelecter::RefreshAgnosticKernelBuildInfo(
  const kernel::KernelBuildInfoPtr &kernel_build_info, const std::vector<std::string> &format_list) {
  MS_EXCEPTION_IF_NULL(kernel_build_info);
  if (kernel_build_info->op_pattern() != kernel::kFormatAgnosticPattern) {
    return kernel_build_info;
  }
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>(kernel_build_info);
  if (format_list.size() != 1 || kernel_build_info->GetInputNum() != 1 || kernel_build_info->GetOutputNum() != 1) {
    MS_LOG(EXCEPTION) << " Agnostic kernel build info's input tensor number [" << kernel_build_info->GetInputNum()
                      << "] Output tensor number [" << kernel_build_info->GetOutputNum() << " ] format list size [ "
                      << format_list.size() << "]";
  }
  builder->SetOutputsFormat(format_list);
  builder->SetInputsFormat(format_list);
  return builder->Build();
}

std::shared_ptr<kernel::KernelBuildInfo> BackKernelSelecter::ChooseMatchedKernelInfo(
  const CNodePtr &kernel_node, const std::vector<std::shared_ptr<kernel::KernelBuildInfo>> &kernel_info_list) {
  auto format_list = InferedOutputFormat(kernel_node);
  std::vector<kernel::KernelBuildInfoPtr> rectify_kernel_info_list;
  std::transform(kernel_info_list.begin(), kernel_info_list.end(), std::back_inserter(rectify_kernel_info_list),
                 [&format_list, this](const kernel::KernelBuildInfoPtr build_info) {
                   RefreshAgnosticKernelBuildInfo(build_info, format_list);
                 });
  size_t best_score = 0;
  size_t selected_index = 0;
  for (size_t index = 0; index < kernel_info_list.size(); ++index) {
    auto build_info = kernel_info_list.at(index);
    MS_EXCEPTION_IF_NULL(build_info);
    size_t score = 0;
    for (size_t output_index = 0; output_index < format_list.size(); ++output_index) {
      if (format_list[output_index] == build_info->GetOutputFormat(output_index)) {
        score++;
      }
    }
    if (score > best_score) {
      selected_index = index;
      best_score = score;
    }
  }
  return kernel_info_list[selected_index];
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
