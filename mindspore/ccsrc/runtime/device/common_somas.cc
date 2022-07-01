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

#include "runtime/device/common_somas.h"
#include <utility>
#include <vector>
#include <map>
#include <string>
#include "backend/common/optimizer/helper.h"
#include "utils/ms_context.h"
#include "include/common/debug/common.h"
#ifdef ENABLE_D
#include "plugin/device/ascend/hal/device/ascend_stream_assign.h"
#include "profiler/device/ascend/memory_profiling.h"
#endif

namespace mindspore {
namespace device {
using KernelGraph = session::KernelGraph;
using UnReuseType = somas::UnReuseType;
using TensorType = somas::TensorType;
using LifeLongType = somas::LifeLongType;
bool CommonSomas::Initialize() { return true; }

std::string CommonSomas::GetDeviceName() const { return "Ascend"; }

size_t CommonSomas::GetCommunicationGapSize() const {
  constexpr size_t gap_size = 512;
  return gap_size;
}

size_t CommonSomas::GetAlignSize(size_t original_size) const {
  constexpr size_t alignment = 512;
  constexpr size_t alignment_complement = 31;
  size_t aligned_size =
    (original_size > 0) ? ((original_size + alignment + alignment_complement) / alignment) * alignment : 0;
  return aligned_size;
}

bool CommonSomas::GetDependExecOrderFlag(const KernelGraph *graph) const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto task_sink = ms_context->get_param<bool>(MS_CTX_ENABLE_TASK_SINK);
  auto opt_level = ms_context->get_param<int>(MS_CTX_MEMORY_OPTIMIZE_LEVEL);
  if (task_sink || (opt_level == kOptimizeO1)) {
    return true;
  } else {
    return false;
  }
}

bool CommonSomas::GetSkipNopNodeFlag(const KernelGraph *graph) const {
  bool is_all_nop_node = opt::IsAllNopNode(graph);
  return !is_all_nop_node;
}

std::vector<vector<uint32_t>> CommonSomas::GetStreamGroupInfo(const KernelGraph *graph) const {
  std::vector<vector<uint32_t>> stream_group;
#ifdef ENABLE_D
  stream_group = device::ascend::AscendStreamAssign::GetInstance().get_stream_group();
#endif
  return stream_group;
}

std::map<std::string, UnReuseType> CommonSomas::GetUnReuseNodeType(const KernelGraph *graph) const {
  std::map<std::string, UnReuseType> node_type;
  node_type[kGetNextOpName] = UnReuseType::kUnReuseOutput;
  return node_type;
}

bool CommonSomas::InitDevSpecControlTensors(const KernelGraph *graph) {
  InitSomasEventInfos();
  return true;
}

void CommonSomas::InitSomasEventInfos() {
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

  for (auto &event : event_map_) {
    std::pair<CNodePtr, CNodePtr> send_recv_pair = event.second;
    auto send_iter = nodes_map_.find(send_recv_pair.first.get());
    auto recv_iter = nodes_map_.find(send_recv_pair.second.get());
    if (send_iter == nodes_map_.end() || recv_iter == nodes_map_.end()) {
      continue;
    }

    auto &somas_send = send_iter->second.at(0);
    auto &somas_recv = recv_iter->second.at(0);
    AddControlTensor(somas_send, somas_recv);
  }
  MS_LOG(DEBUG) << "Somas InitSomasEventInfos end.";
}

bool CommonSomas::DevSpecNodeProcess(const KernelGraph *graph) {
  IndependentNodeOutputProcess(graph);
  NonTaskSplitProcess(graph);
  //  GetNextOutputProcess(graph);
  return true;
}

void CommonSomas::IndependentNodeOutputProcess(const KernelGraph *graph) {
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
        tensor->lifelong_value_ = LifeLongType::kLifeLongGraphEnd;
      }
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: Independent Node output " << total_size;
}

void CommonSomas::NonTaskSplitProcess(const KernelGraph *graph) {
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
      input_tensor->type_ = TensorType::kUnion;
      refnode_input_output.push_back(input_tensor->GetId());

      for (auto &output_tensor : node->output_tensors_) {
        MS_EXCEPTION_IF_NULL(output_tensor);
        output_tensor->type_ = TensorType::kUnion;
        refnode_input_output.push_back(output_tensor->GetId());
      }
      union_tensors_list_.push_back(refnode_input_output);
    }
  }
}

std::string CommonSomas::SomasMemory() const {
  std::ostringstream oss;

  std::map<size_t, size_t> mem_map;
  for (auto tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    mem_map[tensor->GetOffset()] = 0;
  }

  size_t num = 0;
  for (auto iter = mem_map.begin(); iter != mem_map.end(); ++iter, ++num) {
    iter->second = num;
  }

  std::map<size_t, std::map<size_t, somas::SomasTensorPtr>> mem_list;

  for (const auto &output_tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(output_tensor);
    size_t key = output_tensor->offset_;
    auto iter = mem_list.find(key);
    if (iter == mem_list.end()) {
      std::map<size_t, somas::SomasTensorPtr> id_tensor_map;
      id_tensor_map[output_tensor->GetId()] = output_tensor;
      mem_list[key] = id_tensor_map;
    } else {
      iter->second[output_tensor->GetId()] = output_tensor;
    }
  }

  oss << "mem_id:"
      << "\tstart_offset:"
      << "\tend_offset:"
      << "\ttensor_id:"
      << "\torigin_size:"
      << "\talign_size:"
      << "\tstart_addr:"
      << "\tend_addr:"
      << "\ttype:"
      << "\tsrc_node:"
      << "\tsrc_stm_id:"
      << "lifetime_start\t"
      << "lifetime_end\n";

  for (const auto &mem : mem_list) {
    auto id_tensor_map = mem.second;
    for (const auto &id_tensor : id_tensor_map) {
      auto place_tensor = id_tensor.second;
      MS_EXCEPTION_IF_NULL(place_tensor);
      std::string scope_name;
      int64_t src_stm_id = 0xffff;
      auto node = GetSomasNode(place_tensor->GetSourceNodeId());
      if (node != nullptr) {
        scope_name = node->scope_full_name_;
        src_stm_id = node->GetStreamId();
      } else {
        scope_name = "Somas Tensor";
      }

      std::string split_name = GetSplitName(scope_name);
      oss << "#" << mem_map[place_tensor->GetOffset()] << "\t" << place_tensor->GetOffset() << "\t"
          << place_tensor->GetOffset() + place_tensor->GetAlignedSize() << "\t%" << place_tensor->GetId() << "T\t"
          << place_tensor->GetOriginalSize() << "\t" << place_tensor->GetAlignedSize() << "\t&"
          << static_cast<void *>(place_tensor->GetOffset() + mem_base_addr_) << "\t&"
          << static_cast<void *>(place_tensor->GetOffset() + mem_base_addr_ + place_tensor->GetAlignedSize()) << "\t"
          << place_tensor->GetTypeString() << "\t" << split_name << "\tstm" << src_stm_id << "\t"
          << place_tensor->lifetime_.start_ << "\t" << place_tensor->lifetime_.end_ << "\n";
    }
  }
  return oss.str();
}

void CommonSomas::DumpSomasMemoryIR(const string &filename) const {
  (void)Common::SaveStringToFile(filename, SomasMemory());
}

#ifndef ENABLE_SECURITY
void CommonSomas::ConvertToProfilingNode(uint32_t graph_id) const {
#ifdef ENABLE_D
  auto graph_node = profiler::ascend::MemoryProfiling::GetInstance().GetGraphMemoryNode(graph_id);
  if (graph_node == nullptr) {
    graph_node = profiler::ascend::MemoryProfiling::GetInstance().AddGraphMemoryNode(graph_id);
    MS_LOG(INFO) << "Add graph memory node for dynamic memory profiling, graph id is " << graph_id;
  }

  for (const auto &tensor : tensors_list_) {
    profiler::ascend::TensorMemory tensor_memory;
    tensor_memory.SetTensorId(tensor->GetId());
    tensor_memory.SetAlignedSize(tensor->GetAlignedSize());
    tensor_memory.SetType(tensor->GetTypeString());
    tensor_memory.SetLifeStart(tensor->lifetime_.start_);
    tensor_memory.SetLifeEnd(tensor->lifetime_.end_);
    tensor_memory.SetLifeLong(tensor->GetLifelongString());
    graph_node->AddTensorMemory(tensor_memory);
  }

  for (const auto &node : nodes_list_) {
    profiler::ascend::NodeMemory node_memory;
    std::string name = GetSplitName(node->scope_full_name_);
    node_memory.SetNodeName(name);
    node_memory.SetNodeId(node->GetId());
    for (const auto &input_tensor : node->input_tensors_) {
      node_memory.AddInputTensorId(input_tensor->GetId());
    }
    for (const auto &output_tensor : node->output_tensors_) {
      node_memory.AddOutputTensorId(output_tensor->GetId());
    }
    for (const auto &workspace_tensor : node->workspace_tensors_) {
      node_memory.AddWorkSpaceTensorId(workspace_tensor->GetId());
    }
    graph_node->AddNodeMemory(node_memory);
  }
#endif
}
#endif

uint8_t *CommonSomas::GetNodeOutputPtr(const AnfNodePtr &node, size_t index) const {
  MS_EXCEPTION_IF_NULL(node);
  auto key = node.get();
  auto iter = nodes_map_.find(key);
  uint8_t *ptr = nullptr;
  if (iter != nodes_map_.end()) {
    auto &somas_node = iter->second.at(0);
    MS_EXCEPTION_IF_NULL(somas_node);
    if (index >= somas_node->output_tensors_.size()) {
      MS_LOG(EXCEPTION) << "index:[" << index << "] is larger than it's output size:["
                        << somas_node->output_tensors_.size() << "]";
    }
    auto output_tensor = somas_node->output_tensors_[index];
    ptr = mem_base_addr_ + output_tensor->offset_;
  } else {
    MS_LOG(EXCEPTION) << "node [" << common::AnfAlgo::GetCNodeName(node) << "] don't exist in nodes_map";
  }
  return ptr;
}

uint8_t *CommonSomas::GetNodeWorkSpacePtr(const AnfNodePtr &node, size_t index) const {
  MS_EXCEPTION_IF_NULL(node);
  auto key = node.get();
  auto iter = nodes_map_.find(key);
  uint8_t *ptr = nullptr;
  if (iter != nodes_map_.end()) {
    auto &somas_node = iter->second.at(0);
    MS_EXCEPTION_IF_NULL(somas_node);
    if (index >= somas_node->workspace_tensors_.size()) {
      MS_LOG(EXCEPTION) << "index:[" << index << "] is larger than it's workspace size:["
                        << somas_node->workspace_tensors_.size() << "]";
    }
    auto workspace_tensor = somas_node->workspace_tensors_[index];
    ptr = mem_base_addr_ + workspace_tensor->offset_;
  }
  return ptr;
}
}  // namespace device
}  // namespace mindspore
