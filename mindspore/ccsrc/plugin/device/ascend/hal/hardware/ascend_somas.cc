/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/hardware/ascend_somas.h"
#include "backend/common/optimizer/helper.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {
bool AscendSomas::initialize() { return true; }

std::string AscendSomas::GetDeviceName() const { return "Ascend"; }

size_t AscendSomas::GetCommunicationGapSize() const {
  constexpr size_t gap_size = 512;
  return gap_size;
}

size_t AscendSomas::GetAlignSize(size_t original_size) const {
  constexpr size_t alignment = 512;
  constexpr size_t alignment_complement = 31;
  size_t aligned_size =
    (original_size > 0) ? ((original_size + alignment + alignment_complement) / alignment) * alignment : 0;
  return aligned_size;
}

bool AscendSomas::GetEnableSomasCacheFlag(const session::KernelGraph *graph) const {
  bool enable_cache = true;
  constexpr size_t cache_node_size_threshold = 3000;
  if (graph->execution_order().size() < cache_node_size_threshold) {
    enable_cache = false;
  }
  return enable_cache;
}

bool AscendSomas::GetEnableExecOrderFlag(const session::KernelGraph *graph) const { return true; }

bool AscendSomas::GetEnableSkipNopNodeFlag(const session::KernelGraph *graph) const {
  bool is_all_nop_node = opt::IsAllNopNode(graph);
  return !is_all_nop_node;
}

std::pair<bool, std::string> AscendSomas::GetSaveGraphsConfig() const {
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto enable_save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  auto save_graphs_path = context_ptr->get_param<std::string>(MS_CTX_SAVE_GRAPHS_PATH);
  if (save_graphs_path.empty()) {
    save_graphs_path = ".";
  }
  return std::make_pair(enable_save_graphs, save_graphs_path);
}

std::vector<vector<uint32_t>> AscendSomas::GetStreamGroupInfo(const KernelGraph *graph) const {
  std::vector<vector<uint32_t>> stream_group;
#ifdef ENABLE_D
  stream_group = device::ascend::AscendStreamAssign::GetInstance().get_stream_group();
#endif
  return stream_group;
}

std::map<std::string, UnReuseType> AscendSomas::GetUnReuseNodeType(const session::KernelGraph *graph) const {
  std::map<std::string, UnReuseType> node_type;
  node_type[kGetNextOpName] = kUnReuseOutput;
  return node_type;
}

std::map<std::string, UnReuseType> AscendSomas::GetUnReuseNodeName(const session::KernelGraph *graph) const {
  std::map<std::string, UnReuseType> name_type;
  return name_type;
}

bool AscendSomas::InitDevSpecControlInfo(const session::KernelGraph *graph) {
  InitSomasEventInfos();
  return true;
}

void AscendSomas::InitSomasEventInfos() {
  MS_LOG(DEBUG) << "Somas InitSomasEventInfos start...";
  event_map_ = {};
  std::map<CNodePtr, CNodePtr> send_recv_map;
#ifdef ENABLE_D
  send_recv_map = device::ascend::AscendStreamAssign::GetInstance().get_event_map();
#endif
  for (auto &send_recv : send_recv_map) {
    size_t event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(send_recv.first, kAttrEventId);
    event_map_[event_id] = std::make_pair(send_recv.first, send_recv.second);
  }

  auto tensor_index = tensors_list_.size();
  for (auto &event : event_map_) {
    std::pair<CNodePtr, CNodePtr> send_recv_pair = event.second;
    auto send_iter = nodes_map_.find(send_recv_pair.first.get());
    auto recv_iter = nodes_map_.find(send_recv_pair.second.get());
    if (send_iter == nodes_map_.end() || recv_iter == nodes_map_.end()) {
      continue;
    }

    auto &somas_send = send_iter->second.at(0);
    auto &somas_recv = recv_iter->second.at(0);
    auto output_tensor_index = tensor_index;
    tensor_index++;
    SomasTensorPtr tensor = std::make_shared<SomasTensor>(output_tensor_index, somas_send->GetId(),
                                                          somas_send->GetStreamId(), 0, 0, kLifeLongNone);
    tensor->lifetime_.start_ = somas_send->GetId();
    tensor->lifetime_.end_ = somas_recv->GetId();
    tensor->type_ = kEventVirtualOutput;
    tensor->destination_nodes_.insert(somas_recv->GetId());
    somas_send->tensors_.insert(tensor);
    somas_send->output_tensors_.push_back(tensor);
    somas_recv->input_tensors_.push_back(tensor);
    somas_recv->ancestor_nodes_.insert(somas_send);
    tensors_list_.push_back(tensor);
    tensors_map_[output_tensor_index] = tensor;
  }
  MS_LOG(DEBUG) << "Somas InitSomasEventInfos end.";
}

bool AscendSomas::DevSpecNodeProcess(const session::KernelGraph *graph) {
  IndependentNodeOutputProcess(graph);
  NonTaskSplitProcess(graph);
  //  GetNextOutputProcess(graph);
  return true;
}

void AscendSomas::IndependentNodeOutputProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t total_size = 0;
  for (const auto &kernel : kernel_cnodes) {
    bool independent = AnfAlgo::IsIndependentNode(kernel);
    if (!independent) {
      continue;
    }
    auto iter = nodes_map_.find(kernel.get());
    if (iter != nodes_map_.end()) {
      auto &node = iter->second.at(0);
      MS_EXCEPTION_IF_NULL(node);
      auto semi_reuse_output_tensors = node->output_tensors_;
      for (auto &tensor : semi_reuse_output_tensors) {
        MS_EXCEPTION_IF_NULL(tensor);
        total_size += tensor->GetAlignedSize();
        tensor->lifelong_value_ = kLifeLongGraphEnd;
      }
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: Independent Node output " << total_size;
}

void AscendSomas::NonTaskSplitProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel : kernel_cnodes) {
    auto op_name = common::AnfAlgo::GetCNodeName(kernel);
    if (common::AnfAlgo::IsNonTaskOp(kernel)) {
      std::vector<size_t> refnode_input_output;
      auto node = nodes_map_[kernel.get()].at(0);
      MS_EXCEPTION_IF_NULL(node);
      if (node->input_tensors_.size() == 0) {
        MS_LOG(EXCEPTION) << op_name << " has no input tensor, can not do split non_task process.";
      }
      auto input_tensor = node->input_tensors_[0];
      MS_EXCEPTION_IF_NULL(input_tensor);
      input_tensor->type_ = kRefNodeInput;
      refnode_input_output.push_back(input_tensor->GetId());

      for (auto &output_tensor : node->output_tensors_) {
        MS_EXCEPTION_IF_NULL(output_tensor);
        output_tensor->type_ = kRefNodeOutput;
        refnode_input_output.push_back(output_tensor->GetId());
      }
      ref_node_constraints_.push_back(refnode_input_output);
    }
  }
}

/*
void AscendSomas::GetNextOutputProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t total_size = 0;
  for (const auto &kernel : kernel_cnodes) {
    if (common::AnfAlgo::GetCNodeName(kernel) != kGetNextOpName) {
      continue;
    }
    auto iter = nodes_map_.find(kernel.get());
    if (iter != nodes_map_.end()) {
      auto &node = iter->second.at(0);
      MS_EXCEPTION_IF_NULL(node);
      auto getnext_output_tensors = node->output_tensors_;
      for (auto &tensor : getnext_output_tensors) {
        MS_EXCEPTION_IF_NULL(tensor);
        total_size += tensor->GetAlignedSize();
        tensor->lifelong_value_ = kLifeLongGraphAll;
        tensor->type_ = kGetNextOutput;
      }
    }
  }
  MS_LOG(INFO) << "Special Tensor total size: GetNext Output " << total_size;
}
*/
}  // namespace ascend
}  // namespace device
}  // namespace mindspore