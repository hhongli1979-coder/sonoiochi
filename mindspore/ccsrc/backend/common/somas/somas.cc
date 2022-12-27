/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#include "backend/common/somas/somas.h"
#include <algorithm>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <set>
#include <cassert>

#include "acl/acl_rt.h"

#include "backend/common/somas/somas_node.h"
#include "backend/common/somas/somas_solver_pre.h"
#include "backend/common/somas/somas_stream.h"
#include "backend/common/somas/somas_tensor.h"
#ifdef ENABLE_D
#include "plugin/device/ascend/hal/device/ascend_stream_assign.h"
#endif
#include "backend/common/optimizer/helper.h"
#include "utils/ms_context.h"
#include "include/common/debug/common.h"
#ifdef ENABLE_DUMP_IR
#include "debug/rdr/string_recorder.h"
#endif
#include "include/common/thread_pool.h"
#ifndef ENABLE_SECURITY
#include "profiler/device/ascend/memory_profiling.h"

using mindspore::profiler::ascend::MemoryProfiling;
using mindspore::profiler::ascend::NodeMemory;
using mindspore::profiler::ascend::TensorMemory;
#endif
namespace mindspore {
namespace somas {
constexpr auto kGapSize = 512;
constexpr auto kRetryIntervalSeconds = 500;
constexpr size_t kRefNodeTensorNum = 2;

constexpr auto kGraphId = "graph_id";
constexpr auto kHashId = "hash_id";
constexpr auto kMemOffset = "mem_offset";
constexpr auto kNodeSize = "node_size";
constexpr auto kTensorSize = "tensor_size";
constexpr auto kContiguousSize = "contiguous_size";
constexpr auto kRefNodeSize = "ref_node_size";
constexpr auto kStreamSize = "stream_size";
constexpr auto kStreamGroupSize = "stream_group_size";
constexpr auto kTensors = "tensors";

constexpr auto kTensorId = "tensor_id";
constexpr auto kSize = "size";
constexpr auto kOriSize = "ori_size";
constexpr auto kLifelongValue = "lifelong_value";
constexpr auto kLifeStart = "life_start";
constexpr auto kLifeEnd = "life_end";
constexpr auto kOffset = "offset";
constexpr auto kCachedResultThreshold = 2000;

std::map<TensorType, std::string> tensor_type_name_map = {{kCommon, "Common"},
                                                          {kOutputOnly, "OutputOnly"},
                                                          {kWorkspace, "Workspace"},
                                                          {kGetNextOutput, "GetNextOutput"},
                                                          {kSummaryInput, "SummaryInput"},
                                                          {kRefNodeInput, "RefNodeInput"},
                                                          {kRefNodeOutput, "RefNodeOutput"},
                                                          {kEventVirtualOutput, "EventVirtualOutput"},
                                                          {kParameter, "Parameter"},
                                                          {kUnknown, "Unknown"}};

std::map<LifeLongType, std::string> life_long_name_map = {{kLifeLongNone, "LifeLongNone"},
                                                          {kLifeLongGraphAll, "LifeLongGraphAll"},
                                                          {kLifeLongGraphStart, "LifeLongGraphStart"},
                                                          {kLifeLongGraphEnd, "LifeLongGraphEnd"}};

bool Somas::Allocate(const session::KernelGraph *graph) {
  MS_LOG(INFO) << "Somas Allocate start for graph: " << graph->graph_id();
  auto ret = InitSomasTensors(graph);
  if (!ret) {
    MS_LOG(EXCEPTION) << "Somas Initialize Failed.";
  }

  if (tensors_list_.empty()) {
    MS_LOG(INFO) << "No Tensor for Somas";
    return true;
  }

  ret = LoadSomasCache(graph);
  if (ret) {
    GenGraphStatisticInfo();
    return ret;
  }

  // Computing Conflict pairs
  MS_LOG(INFO) << "Start Computing Conflict Pairs";
  ComputeConflictPairs();
  MS_LOG(INFO) << "End Computing Conflict Pairs";

  ret = Assign(graph);
  if (!ret) {
    MS_LOG(EXCEPTION) << "Somas Assign Failed.";
  }
  SaveSomasResult(graph);

  GetParaReuseMappingFromTensorOffsetAfterSomasSolved();
  AssignPTReuseTensorToMarkerNode();
  CalcOffloadMemoryInfo();

  PrintPTReuseInfo(graph->graph_id());
  PrintNormalTensorOffloadInfo(graph->graph_id());

  GenGraphStatisticInfo();
  MS_LOG(DEBUG) << "Somas Allocate end.";
  return ret;
}

std::pair<size_t, size_t> Somas::GetTTOffloadMaxTensorSizeAndTotalSize() {
  size_t max_tensor_size= 0;
//  std::unordered_map<size_t, std::vector<size_t>> offset_reuse_tensor_ids_mapping;
  std::map<size_t, std::vector<size_t>>::iterator iter_;
  std::unordered_map<size_t, SomasTensorPtr> reuse_tensor_id_tensor_mapping;  // for swapped out tensors (forward)
  for (const auto &tensors : swap_marker_can_start_swapout_tensors) {
    for (const auto &tensor : tensors) {
      if (tensor->aligned_size_ > max_tensor_size) {
        max_tensor_size = tensor->aligned_size_;
      }

      reuse_tensor_id_tensor_mapping[tensor->GetId()] = tensor;
      if (tt_reuse_mapping_.find(tensor->GetOffset()) == tt_reuse_mapping_.end()) {
        tt_reuse_mapping_.insert({tensor->GetOffset(), std::vector<size_t>()});
      }
      tt_reuse_mapping_[tensor->GetOffset()].push_back(tensor->GetId());
    }
  }

  size_t total_offload_size = 0;
  for (iter_ = tt_reuse_mapping_.begin(); iter_ != tt_reuse_mapping_.end(); iter_++) {
    auto &reused_tensor_ids = iter_->second;
    if (reused_tensor_ids.size() < 2) {
      continue;
    }

    for (size_t i = 0; i < reused_tensor_ids.size() - 1; i++) {
      auto cur_tid = reused_tensor_ids[i];
      total_offload_size += reuse_tensor_id_tensor_mapping[cur_tid]->GetAlignedSize();
    }
  }
  return std::make_pair(max_tensor_size, total_offload_size);
}

std::pair<size_t, size_t> Somas::GetPTOffloadMaxParaSizeAndTotalParaSize() {
  size_t pt_reuse_offload_size= 0;
  size_t max_reuse_para_size= 0;
  for (const auto &tensors : swap_marker_can_start_swapout_paras) {
    for (const auto &tensor : tensors) {
      pt_reuse_offload_size += tensor->aligned_size_;
      if (tensor->aligned_size_ > max_reuse_para_size) {
        max_reuse_para_size = tensor->aligned_size_;
      }
    }
  }
  return std::make_pair(max_reuse_para_size, pt_reuse_offload_size);
}

bool Somas::CalcOffloadMemoryInfo() {
  if (swap_marker_can_start_swapout_tensors.size() == 0) {
    offload_mem_offset_ = mem_offset_;
    MS_LOG(INFO) << "no control list";
    return true;
  }

  auto res = GetTTOffloadMaxTensorSizeAndTotalSize();
  size_t max_tensor_size = res.first;
  size_t total_offload_size = res.second;

  MS_LOG(WARNING) << "TT reuse need total buffer size in DDR: " << total_offload_size
               << " max offload tensor size: " << max_tensor_size;

  auto max_total_pair = GetPTOffloadMaxParaSizeAndTotalParaSize();
  size_t max_reuse_para_size = max_total_pair.first;
  size_t pt_reuse_offload_size = max_total_pair.second;
  MS_LOG(WARNING) << "PT reuse need total buffer size in DDR: " << pt_reuse_offload_size
               << " max offload tensor size: " << max_reuse_para_size;

  total_offload_size += pt_reuse_offload_size;
  if (max_reuse_para_size > max_tensor_size) {
    max_tensor_size = max_reuse_para_size;
  }

  MS_LOG(INFO) << "TT and PT reuse need total buffer size in DDR: " << total_offload_size
               << " max offload tensor size: " << max_tensor_size;

  size_t ddr_size = 0;
  const char *enVar = std::getenv("DDR_SPACE");  //ѵ���ű���ע��� 10GB
  if (enVar) {
    std::istringstream iss(enVar);
    iss >> ddr_size;
  }

  // TODO: support one extra graph currently
  size_t offload_mem_size_ = 0;
  if (total_offload_size + max_tensor_size > ddr_size) {
    offload_mem_size_ = total_offload_size + max_tensor_size - ddr_size;
  }
  offload_mem_offset_ = mem_offset_ + offload_mem_size_;
  MS_LOG(INFO) << "need extra buffer size in HBM: " << offload_mem_size_ << ", allocated ddr size: " << ddr_size
               << ", max tensor size: " << max_tensor_size << ", offload HBM memory offset: " << offload_mem_offset_;

  return true;
}

/// �� offLoad tensor Ԫ��Ϣ������ѵ���ű�ͨ����������ָ���� HBM ��ַ����
/// \param graph
/// \return
bool Somas::PostAllocate(const session::KernelGraph *graph) {
  MS_LOG(INFO) << "PostAllocate for graph:" << graph->graph_id();

  AssignAddressPtrForAllParameters();
//  AssignPTReuseTensorToMarkerNode();

  const char *enVar = std::getenv("META_SPACE");
  if (!enVar) {
    return true; //��ѵ���ű�δע��Ԫ���ݻ�������������Ϊ�� offload tensor��
  }

  if (swap_marker_can_start_swapout_tensors.size() == 0) {
    MS_LOG(INFO) << "no control list";
    return true;
  }

  std::istringstream iss(enVar);
  int64_t num_address;
  iss >> num_address;

  // void* dst_data = mb::offload::OffloadContext::GetInstance()->GetTensorAddress();
  void *dst_data = (void *) num_address;
  MS_LOG(INFO) << "META_SPACE address is " << (int64_t) dst_data;

  int64_t *meta_buffer = (int64_t *) calloc(1024 * 1024, 1);
  MS_LOG(INFO) << "meta buffer address is " << (int64_t) meta_buffer;
  size_t pos = 0;

  // Copy TT reuse metadata.
  pos = CopyTTReuseTensorMetadataToBuffer(meta_buffer, pos);

  // Copy PT reuse metadata.
  pos = CopyPTReuseParaTensorMetadataToBuffer(meta_buffer, pos);

  // ��̬�ڴ�(HBM) ���е�ַƫ����+1
  meta_buffer[pos++] = (size_t) mem_base_addr_ + mem_offset_ + 1;
  meta_buffer[pos++] = (size_t) mem_base_addr_ + offload_mem_offset_;

  std::stringstream ss2;
  for (size_t i = 0; i < pos; i++) {
    ss2 << meta_buffer[i] << ", ";
  }
  MS_LOG(INFO) << "meta array is: " << ss2.str();

  void *src_data = (void *) meta_buffer;
  auto ret = aclrtMemcpy(dst_data, pos * sizeof(int64_t), src_data, pos * sizeof(int64_t),
                         ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "failed to memcpy meta information for offloading";
  } else {
    MS_LOG(INFO) << "OK to memcpy meta information for offloading";
  }

  return true;
}

size_t Somas::CopyTTReuseTensorMetadataToBuffer(int64_t *meta_buffer, size_t &pos) {
  MS_LOG(INFO) << "mem_base_addr_ is " << (size_t) mem_base_addr_;
  const size_t alignment = 512;
  const size_t alignment_complement = 31;
  int64_t totalSize = 0;
  int index = 0;
  int64_t aligned_size_ = 0;
  meta_buffer[pos++] = swap_marker_can_start_swapout_tensors.size();
  for (const auto &tensors: swap_marker_can_start_swapout_tensors) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = (size_t) mem_base_addr_ + tensor->GetOffset();
      if (!tensor->aligned_size_) {
        aligned_size_ = (tensor->GetOriginalSize() + alignment + alignment_complement) / alignment * alignment;
      } else {
        aligned_size_ = tensor->aligned_size_;
      }
      meta_buffer[pos++] = aligned_size_;
      totalSize += aligned_size_;
      MS_LOG(INFO) << "finally tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", offset: "
                   << (size_t) mem_base_addr_ + tensor->GetOffset() << " is swapped out by marker index: " << index
                   << ", secondary index: " << tensor->secondary_index_ << ", source node op name: "
                   << tensor->source_op_name_;
    }
    index++;
  }
  MS_LOG(INFO) << "need total buffer size in DDR: " << totalSize;

  meta_buffer[pos++] = swap_marker_should_chk_swapped_out_tensors_post.size();
  for (const auto &tensors: swap_marker_should_chk_swapped_out_tensors_post) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
    }
  }

  meta_buffer[pos++] = marker_grad_can_start_swapin_tensors_pre.size();
  for (const auto &tensors: marker_grad_can_start_swapin_tensors_pre) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
    }
  }

  index = 0;
  meta_buffer[pos++] = marker_grad_should_chk_swapped_in_tensors.size();
  for (const auto &tensors: marker_grad_should_chk_swapped_in_tensors) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = (size_t) mem_base_addr_ + tensor->GetOffset();
      if (!tensor->aligned_size_) {
        aligned_size_ = (tensor->GetOriginalSize() + alignment + alignment_complement) / alignment * alignment;
      } else {
        aligned_size_ = tensor->aligned_size_;
      }
      meta_buffer[pos++] = aligned_size_;
      MS_LOG(INFO) << "finally tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", offset: "
                   << (size_t) mem_base_addr_ + tensor->GetOffset() << " is swapped in by marker index: " << index;
    }
    index++;
  }
  return pos;
}

void Somas::PrintNormalTensorOffloadInfo(uint32_t graph_id) {
  MS_LOG(INFO) << "==================enter memory lanes==================";
  int i = 0;
  std::map<size_t, std::vector<size_t>>::iterator iter_;
  size_t tt_offload_pair_num =
    std::count_if(tt_reuse_mapping_.begin(), tt_reuse_mapping_.end(),
                  [](std::pair<size_t, vector<size_t>> offset_tensors) { return offset_tensors.second.size() > 1; });
  MS_LOG(INFO) << "Graph: " << graph_id << ", " << tt_offload_pair_num << " TT reuse summary:";
  for (iter_ = tt_reuse_mapping_.begin(); iter_ != tt_reuse_mapping_.end(); iter_++) {
    std::stringstream ss1;
    auto vec = iter_->second;
    if (vec.size() < 2) {
      continue;
    }

    ss1 << "lane: " << i << ", offset: " << iter_->first << ", ids number: " << vec.size() << ", ids: ";
    for (size_t i = 0; i < vec.size(); i++) {
      ss1 << vec[i] << ", ";
    }
    i++;
    MS_LOG(INFO) << ss1.str();
  }
  MS_LOG(INFO) << "==================exit memory lanes==================";
}

size_t Somas::CopyPTReuseParaTensorMetadataToBuffer(int64_t *meta_buffer, size_t &pos) {
  size_t index = 0;
  size_t aligned_size_ = 0;
  size_t mem_base_addr_tmp = (size_t) mem_base_addr_;
  meta_buffer[pos++] = swap_marker_can_start_swapout_paras.size();
  for (const auto &tensors: swap_marker_can_start_swapout_paras) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
      aligned_size_ = tensor->aligned_size_;
      meta_buffer[pos++] = aligned_size_;
      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", addr: "
                   << mem_base_addr_tmp + tensor->GetOffset()
                   << " is swapped out by swap marker index: " << index
                   << " marker node id: " << forward_control_nodes_list_[index]->GetId();
    }
    index++;
  }

  index = 0;
  meta_buffer[pos++] = swap_marker_should_chk_swapped_out_paras.size();
  for (const auto &tensors: swap_marker_should_chk_swapped_out_paras) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
      aligned_size_ = tensor->aligned_size_;
      meta_buffer[pos++] = aligned_size_;
      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", addr: "
                   <<  mem_base_addr_tmp + tensor->GetOffset()
                   << " should be checked swapped out done by swap marker index: " << index
                   << " marker node id: " << forward_control_nodes_list_[index]->GetId();
    }
    index++;
  }

  index = 0;
  meta_buffer[pos++] = swap_marker_can_start_swapin_paras.size();
  for (const auto &tensors: swap_marker_can_start_swapin_paras) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
      aligned_size_ = tensor->aligned_size_;
      meta_buffer[pos++] = aligned_size_;
      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", offset: "
                   << mem_base_addr_tmp + tensor->GetOffset()
                   << " should be swapped in by swap marker index: " << index
                   << " marker node id: " << forward_control_nodes_list_[index]->GetId();
    }
    index++;
  }
//
//  index = 0;
//  meta_buffer[pos++] = marker_grad_can_start_swapout_paras.size();
//  for (const auto &tensors: marker_grad_can_start_swapout_paras) {
//    meta_buffer[pos++] = tensors.size();
//    for (const auto &tensor: tensors) {
//      meta_buffer[pos++] = tensor->GetId();
//      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
//      aligned_size_ = tensor->aligned_size_;
//      meta_buffer[pos++] = aligned_size_;
//      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", offset: "
//                   << mem_base_addr_tmp + tensor->GetOffset()
//                   << " is swapped out by marker grad index: " << index
//                   << " marker node id: " << backward_control_nodes_list_[index]->GetId();
//      reuse_tensor_map_[tensor->GetOffset()].push_back(tensor->GetId());
//    }
//    index++;
//  }
  index = 0;
  meta_buffer[pos++] = marker_grad_can_start_swapin_paras.size();
  for (const auto &tensors: marker_grad_can_start_swapin_paras) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
      aligned_size_ = tensor->aligned_size_;
      meta_buffer[pos++] = aligned_size_;
      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", addr: "
                   <<  mem_base_addr_tmp + tensor->GetOffset()
                   << " should be swapped in by marker grad index: " << index
                   << " marker node id: " << backward_control_nodes_list_[index]->GetId();
    }
    index++;
  }


  index = 0;
  meta_buffer[pos++] = marker_grad_should_chk_swapped_in_paras.size();
  for (const auto &tensors: marker_grad_should_chk_swapped_in_paras) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
      aligned_size_ = tensor->aligned_size_;
      meta_buffer[pos++] = aligned_size_;
      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", addr: "
                   << mem_base_addr_tmp + tensor->GetOffset()
                   << " should be checked swapped in done by marker grad index: " << index
                   << " marker node id: " << backward_control_nodes_list_[index]->GetId();
    }
    index++;
  }

//  index = 0;
//  meta_buffer[pos++] = para_marker_can_start_swapin_paras.size();
//  for (const auto &tensors: para_marker_can_start_swapin_paras) {
//    meta_buffer[pos++] = tensors.size();
//    for (const auto &tensor: tensors) {
//      meta_buffer[pos++] = tensor->GetId();
//      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
//      aligned_size_ = tensor->aligned_size_;
//      meta_buffer[pos++] = aligned_size_;
//      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", offset: "
//                   << mem_base_addr_tmp + tensor->GetOffset()
//                   << " should be swapped in by para marker index: " << index
//                   << " marker node id: " << param_control_nodes_list_[index]->GetId();
//    }
//    index++;
//  }
//
//  index = 0;
//  meta_buffer[pos++] = param_marker_should_chk_swapped_in_paras.size();
//  for (const auto &tensors: param_marker_should_chk_swapped_in_paras) {
//    meta_buffer[pos++] = tensors.size();
//    for (const auto &tensor: tensors) {
//      meta_buffer[pos++] = tensor->GetId();
//      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
//      aligned_size_ = tensor->aligned_size_;
//      meta_buffer[pos++] = aligned_size_;
//      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", offset: "
//                   << mem_base_addr_tmp + tensor->GetOffset()
//                   << " should be checked swapped in done by para marker index: " << index
//                   << " marker node id: " << param_control_nodes_list_[index]->GetId();
//    }
//    index++;
//  }

  index = 0;
  meta_buffer[pos++] = para_marker_can_start_swapout_paras.size();
  for (const auto &tensors: para_marker_can_start_swapout_paras) {
    meta_buffer[pos++] = tensors.size();
    for (const auto &tensor: tensors) {
      meta_buffer[pos++] = tensor->GetId();
      meta_buffer[pos++] = mem_base_addr_tmp + tensor->GetOffset();
      aligned_size_ = tensor->aligned_size_;
      meta_buffer[pos++] = aligned_size_;
      MS_LOG(INFO) << "Para tensor id: " << tensor->GetId() << ", size: " << aligned_size_ << ", offset: "
                   << mem_base_addr_tmp + tensor->GetOffset()
                   << " should be swapped out by para marker index: " << index
                   << " marker node id: " << param_control_nodes_list_[index]->GetId();
    }
    index++;
  }
  return pos;
}

void Somas::UpdateControlNode() {
  for (const auto &node: nodes_list_) {
    MS_EXCEPTION_IF_NULL(node);
    if (node->offload_forward_marker_) {
      forward_control_nodes_list_.push_back(node);
    } else if (node->offload_backward_marker_) {
      backward_control_nodes_list_.push_back(node);
    } else if (node->offload_param_marker_) {
      param_control_nodes_list_.push_back(node);
    }
  }
  MS_LOG(INFO) << "param control node num: " << param_control_nodes_list_.size();

  // assert(forward_control_nodes_list_.size() == backward_control_nodes_list_.size());
  swap_marker_can_start_swapout_tensors.resize(forward_control_nodes_list_.size());
  marker_grad_should_chk_swapped_in_tensors.resize(backward_control_nodes_list_.size());
  swap_marker_should_chk_swapped_out_tensors_post.resize(forward_control_nodes_list_.size());
  marker_grad_can_start_swapin_tensors_pre.resize(backward_control_nodes_list_.size());

  std::map<std::string, size_t> secondary_index_map;
  size_t op_code_ = 0;
  for (const auto &tensor: tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    if (!tensor->offload_control_)
      continue;

    GetIndexOfSwapMarkerAfterWhichTensorForwardLifeOver(tensor, op_code_, secondary_index_map);
    GetIndexOfSwapMarkerAfterWhichTensorWillProduce(tensor);
    // TODO: revisit it
#if 0
    for (const auto &dst_map : tensor->max_destinations_) {
  const auto &dst_node = dst_map.second;
  MS_EXCEPTION_IF_NULL(dst_node);
  for (size_t i = 0; i < forward_control_nodes_list_.size(); i++) {
    if (dst_node->GetId() >= forward_control_nodes_list_[i]->GetId()
          && dst_node->GetId() <= forward_control_nodes_list_[i + 1]->GetId()) {
      forward_control_tensors_list_end[i + 1].push_back(tensor);
      tensor->forward_control_index_end = i + 1;
      MS_LOG(INFO) << "tensor id: " << tensor->GetId() << ", offset: " << tensor->GetOffset() << " is swapped out by marker index: " << i + 1 << " marker node id: " << forward_control_nodes_list_[i + 1]->GetId() << ", max dst node: " << dst_node->GetId();
      break;
    }
  }
}
#endif
    FindTensorBackwardSwapInStartIndex(tensor);
    FindTensorBackwardSwapInEndIndex(tensor);
  }

  return;
}

/// ���� offload Tensor ���ĸ� SwapMarkerGrad ����ִ��ʱ�Ѿ�ʹ����ϡ�
///�ο���SwapMarkerGradCpuKernel::Compute ����ʵ�֡�
/// \param tensor
void Somas::FindTensorBackwardSwapInEndIndex(const SomasTensorPtr &tensor) {
  SomasNodePtr max_bwd_dst_node = tensor->GetMaxBackwardDestNode();
  size_t max_bwd_dst_node_id = max_bwd_dst_node->GetId();
  // control tensors within layer already used
  for (size_t i = 0; i < backward_control_nodes_list_.size(); i++) {// i+1 out of range exception?
    if (max_bwd_dst_node_id >= backward_control_nodes_list_[i]->GetId()
        && max_bwd_dst_node_id <= backward_control_nodes_list_[i + 1]->GetId()) {
      marker_grad_can_start_swapin_tensors_pre[i + 1].push_back(tensor);
      tensor->bwd_ctrl_swapin_pre_tensor_index = i + 1;
      MS_LOG(INFO) << "tensor id: " << tensor->GetId() << ", offset: " << tensor->GetOffset()
                   << " next tensor is swapped in by marker index: " << i + 1
                   << " marker node id: " << backward_control_nodes_list_[i + 1]->GetId()
                   << ", offload src node: " << max_bwd_dst_node_id;
      break;
    }
  }
}

/// ���� offload Tensor �ں��򴫲�������Ӧ�ñ���һ�� SwapMarkerGrad ���ӻ��롣���� tensor �ڷ��򴫲����̵�һ���Ը� tensor ��Ϊ����
/// �� Node ID ���㡣
/// \param tensor offload tensor
void Somas::FindTensorBackwardSwapInStartIndex(const SomasTensorPtr &tensor) {
  // control tensors within layer to be used
  SomasNodePtr min_bwd_dst_node = tensor->offload_source_node_;
  MS_EXCEPTION_IF_NULL(min_bwd_dst_node);

  for (size_t i = 0; i < backward_control_nodes_list_.size(); i++) {
    if (min_bwd_dst_node->GetId() >= backward_control_nodes_list_[i]->GetId()
        && min_bwd_dst_node->GetId() <= backward_control_nodes_list_[i + 1]->GetId()) {
      marker_grad_should_chk_swapped_in_tensors[i].push_back(tensor);
      tensor->bwd_ctrl_index_should_chk_swapped_in = i;
      MS_LOG(INFO) << "tensor id: " << tensor->GetId() << ", offset: " << tensor->GetOffset()
                   << " is to be checked during swapped in by marker index: " << i
                   << " marker node id: " << backward_control_nodes_list_[i]->GetId()
                   << ", offload src node: " << min_bwd_dst_node->GetId();
      break;
    }
  }
}

/// ���� offload Tensor ���ĸ� SwapMarker ����ִ��ʱ���󣩣���һ�� SwapMarker ����ִ��ǰ��������Ҫ�������֮ǰ��������临�õ� Tensor
/// �Ѿ���������ϣ�����ȴ�������ϣ����ⷢ���ڴ渲�ǡ��ο���SwapMarkerCpuKernel::Compute ����ʵ�֡�)
/// \param tensor
void Somas::GetIndexOfSwapMarkerAfterWhichTensorWillProduce(const SomasTensorPtr &tensor) {
  SomasNodePtr src_node = tensor->GetSourceNode();
  for (size_t i = 0; i < forward_control_nodes_list_.size(); i++) {
    if (src_node->GetId() >= forward_control_nodes_list_[i]->GetId()
        && src_node->GetId() <= forward_control_nodes_list_[i + 1]->GetId()) {
      swap_marker_should_chk_swapped_out_tensors_post[i].push_back(tensor);
      tensor->fwd_ctrl_chk_swapped_out_index = i;
      MS_LOG(INFO) << "tensor id: " << tensor->GetId() << ", offset: " << tensor->GetOffset()
                   << " is to be checked during swapped out by marker index: " << i
                   << " marker node id: " << forward_control_nodes_list_[i]->GetId()
                   << ", src node: " << src_node->GetId();
      break;
    }
  }
}

/// ����ǰ�򴫲������� tensor Ӧ�ñ��ĸ� SwapMarker ���������� SwapMarker �ڵ�ִ��ʱ��ǰ�����ʹ�ø�Tensor�ڵ�ȫ��ִ����ϣ����Խ��л�����
/// \param tensor offload Tensor���� Tensor ǰ�������������Ϊ����Ľڵ㶼�� SwapMarker ���ӹܿأ�
/// \param op_code_
/// \param secondary_index_map
void Somas::GetIndexOfSwapMarkerAfterWhichTensorForwardLifeOver(const SomasTensorPtr &tensor, size_t op_code_,
                                                                std::map<std::string, size_t> &secondary_index_map) {
  SomasNodePtr max_fwd_dst_node = tensor->GetMaxForwardDestNode();
  size_t max_fwd_dst_node_id = max_fwd_dst_node->GetId();
  MS_EXCEPTION_IF_NULL(max_fwd_dst_node);

  size_t secondary_index = 0;
  std::map<std::string, size_t>::iterator iter;

  for (size_t i = 0; i < forward_control_nodes_list_.size(); i++) {
    // ǰ�������� 1��ʹ�ø� Tensor �� node ID���㣺 id of i-th SwapMarker < node id < id of (i+1)-th SwapMarker
    if (max_fwd_dst_node_id >= forward_control_nodes_list_[i]->GetId()
        && max_fwd_dst_node_id <= forward_control_nodes_list_[i + 1]->GetId()) {
      // forward_control_nodes_list_[i + 1] ��� SwapMarker���Ӹպñ� tensor �� SwapMaker�ܿص�Ŀ��ڵ��е������Ǹ� ID��
      swap_marker_can_start_swapout_tensors[i + 1].push_back(tensor);
      tensor->fwd_ctrl_start_swapout_index = i + 1;

      iter = secondary_index_map.find(tensor->source_op_name_);
      if (iter == secondary_index_map.end()) {
        secondary_index_map.insert({tensor->source_op_name_, op_code_});
        secondary_index = op_code_;
        op_code_++;
      } else {
        secondary_index = iter->second;
      }
      tensor->secondary_index_ = secondary_index;
      MS_LOG(INFO) << "tensor id: " << tensor->GetId() << ", offset: " << tensor->GetOffset()
                   << " is swapped out by marker index: " << i + 1
                   << " marker node id: " << forward_control_nodes_list_[i + 1]->GetId()
                   << ", max dst node: " << max_fwd_dst_node_id
                   << ", secondary index: " << secondary_index
                   << ", source node op name: " << tensor->source_op_name_;
      break;
    }
  }
}

bool Somas::LoadSomasCache(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(DEBUG) << "Somas LoadSomasCache start...";
  if (tensors_list_.size() < kCachedResultThreshold) {
    MS_LOG(DEBUG) << "Tensors size (" << tensors_list_.size() << ") less than " << kCachedResultThreshold
                  << ", no need to load cached";
    return false;
  }

  bool ret = CalcSomasModelHash(graph);
  if (ret) {
    std::string filename = Common::GetCompilerCachePath() + "/somas_meta/somas_graph_" +
                           std::to_string(graph->graph_id()) + "_" + hash_id_ + ".json";
    ret = LoadSomasResult(graph, filename);
    if (ret) {
      MS_LOG(INFO) << "Load Somas Cache file " << filename << " Successfully.";
    }
  } else {
    MS_LOG(ERROR) << "Calculate somas's model hash id failed.";
  }
  MS_LOG(DEBUG) << "Somas LoadSomasCache end.";
  return ret;
}

bool Somas::CalcSomasModelHash(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto model_str = SomasInfo(true);
  hash_id_ = std::to_string(std::hash<std::string>()(model_str));
  MS_LOG(INFO) << "Graph " << graph->graph_id() << "'s SOMAS Model hash id is " << hash_id_;
  std::string filename = Common::GetCompilerCachePath() + "/somas_meta/somas_graph_" +
                         std::to_string(graph->graph_id()) + "_" + hash_id_ + ".info";
  return Common::SaveStringToFile(filename, model_str);
}

bool Somas::SaveSomasResult(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (tensors_list_.size() < kCachedResultThreshold) {
    MS_LOG(DEBUG) << "Tensors size (" << tensors_list_.size() << ") less than " << kCachedResultThreshold
                  << ", no need to save result";
    return false;
  }
  nlohmann::json somas_json;
  somas_json[kGraphId] = graph->graph_id();
  somas_json[kHashId] = hash_id_;
  somas_json[kMemOffset] = mem_offset_;
  somas_json[kNodeSize] = nodes_list_.size();
  somas_json[kTensorSize] = tensors_list_.size();
  somas_json[kContiguousSize] = contiguous_tensors_list_.size();
  somas_json[kRefNodeSize] = ref_node_constraints_.size();
  somas_json[kStreamSize] = streams_list_.size();
  somas_json[kStreamGroupSize] = streams_groups_.size();
  std::vector<nlohmann::json> tensors_json;
  for (auto &tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    nlohmann::json tensor_json;
    tensor_json[kTensorId] = tensor->GetId();
    tensor_json[kSize] = tensor->GetAlignedSize();
    tensor_json[kOriSize] = tensor->GetOriginalSize();
    tensor_json[kLifelongValue] = tensor->lifelong_value_;
    tensor_json[kLifeStart] = tensor->lifetime_.start_;
    tensor_json[kLifeEnd] = tensor->lifetime_.end_;
    tensor_json[kOffset] = tensor->GetOffset();
    tensors_json.emplace_back(tensor_json);
  }
  somas_json[kTensors] = tensors_json;

  std::string filename = Common::GetCompilerCachePath() + "/somas_meta/somas_graph_" +
                         std::to_string(graph->graph_id()) + "_" + hash_id_ + ".json";
  (void)Common::SaveStringToFile(filename, somas_json.dump());
  return true;
}

bool Somas::LoadSomasResult(const session::KernelGraph *graph, const string &filename) {
  std::ifstream somas_json_fs(filename);
  if (!somas_json_fs.is_open()) {
    MS_LOG(INFO) << "Open json file: " << filename << " error, Somas Cache Missed.";
    return false;
  }
  nlohmann::json somas_json;
  try {
    somas_json_fs >> somas_json;
    somas_json_fs.close();
  } catch (std::exception &e) {
    MS_LOG(INFO) << "Parse json file error: " << filename << ", sleep 500ms and retry again.";
    somas_json_fs.close();
    std::this_thread::sleep_for(std::chrono::milliseconds(kRetryIntervalSeconds));
    std::ifstream retry_tmp(filename);
    if (!retry_tmp.is_open()) {
      MS_LOG(INFO) << "Open json file: " << filename << " error, please check kernel_meta.";
      return false;
    }
    retry_tmp >> somas_json;
    retry_tmp.close();
  }

  auto ret = VerifySomasResult(graph, somas_json);
  if (!ret) {
    MS_LOG(WARNING) << "Verify Somas Result Failed.";
    return false;
  }
  auto mem_offset = somas_json[kMemOffset];
  mem_offset_ = mem_offset;
  ret = UpdateTensorsOffset(somas_json[kTensors]);
  return ret;
}

bool Somas::VerifySomasResult(const session::KernelGraph *graph, const nlohmann::json &somas_json) const {
  MS_EXCEPTION_IF_NULL(graph);
  auto graph_id = somas_json[kGraphId];
  auto hash_id = somas_json[kHashId];
  auto node_size = somas_json[kNodeSize];
  auto tensor_size = somas_json[kTensorSize];
  auto contiguous_size = somas_json[kContiguousSize];
  auto ref_node_size = somas_json[kRefNodeSize];
  auto stream_size = somas_json[kStreamSize];
  auto stream_group_size = somas_json[kStreamGroupSize];

  if (graph_id != graph->graph_id()) {
    MS_LOG(WARNING) << "Mismatch graph id " << graph_id << " vs " << graph->graph_id();
    return false;
  }

  if (hash_id != hash_id_) {
    MS_LOG(WARNING) << "Mismatch hash id " << hash_id << " vs " << hash_id_;
    return false;
  }

  if (node_size != nodes_list_.size()) {
    MS_LOG(WARNING) << "Mismatch node size " << node_size << " vs " << nodes_list_.size();
    return false;
  }

  if (tensor_size != tensors_list_.size()) {
    MS_LOG(WARNING) << "Mismatch tensor size " << tensor_size << " vs " << tensors_list_.size();
    return false;
  }

  if (contiguous_size != contiguous_tensors_list_.size()) {
    MS_LOG(WARNING) << "Mismatch contiguous size " << contiguous_size << " vs " << contiguous_tensors_list_.size();
    return false;
  }

  if (ref_node_size != ref_node_constraints_.size()) {
    MS_LOG(WARNING) << "Mismatch ref node size " << ref_node_size << " vs " << ref_node_constraints_.size();
    return false;
  }

  if (stream_size != streams_list_.size()) {
    MS_LOG(WARNING) << "Mismatch stream size " << stream_size << " vs " << streams_list_.size();
    return false;
  }

  if (stream_group_size != streams_groups_.size()) {
    MS_LOG(WARNING) << "Mismatch stream group size " << stream_group_size << " vs " << streams_groups_.size();
    return false;
  }

  return true;
}

bool Somas::UpdateTensorsOffset(const std::vector<nlohmann::json> &tensors_json) {
  bool ret = true;
  for (auto &tensor_json : tensors_json) {
    auto tensor_id = tensor_json[kTensorId];
    auto size = tensor_json[kSize];
    auto ori_size = tensor_json[kOriSize];
    auto lifelong_value = tensor_json[kLifelongValue];
    auto life_start = tensor_json[kLifeStart];
    auto life_end = tensor_json[kLifeEnd];
    auto offset = tensor_json[kOffset];
    auto iter = tensors_map_.find(tensor_id);
    if (iter != tensors_map_.end()) {
      MS_EXCEPTION_IF_NULL(iter->second);
      if (size != iter->second->aligned_size_) {
        MS_LOG(WARNING) << "Mismatch size of tensor " << tensor_id << " " << size << " vs "
                        << iter->second->aligned_size_;
        ret = false;
        break;
      }

      if (ori_size != iter->second->GetOriginalSize()) {
        MS_LOG(WARNING) << "Mismatch original size of tensor " << tensor_id << " " << ori_size << " vs "
                        << iter->second->GetOriginalSize();
        ret = false;
        break;
      }

      if (lifelong_value != iter->second->lifelong_value_) {
        MS_LOG(WARNING) << "Mismatch lifelong value of tensor " << tensor_id << " " << lifelong_value << " vs "
                        << iter->second->lifelong_value_;
        ret = false;
        break;
      }

      if (life_start != iter->second->lifetime_.start_) {
        MS_LOG(WARNING) << "Mismatch life start of tensor " << tensor_id << " " << life_start << " vs "
                        << iter->second->lifetime_.start_;
        ret = false;
        break;
      }

      if (life_end != iter->second->lifetime_.end_) {
        MS_LOG(WARNING) << "Mismatch life start of tensor " << tensor_id << " " << life_end << " vs "
                        << iter->second->lifetime_.end_;
        ret = false;
        break;
      }

      // verify pass, update memory offset
      iter->second->offset_ = offset;
    } else {
      MS_LOG(WARNING) << "Can't find tensor " << tensor_id;
      ret = false;
      break;
    }
  }
  return ret;
}

bool Somas::InitSomasTensors(const session::KernelGraph *graph) {
  MS_LOG(INFO) << "Somas InitSomasTensors start for graph id:" <<graph->graph_id();
  MS_EXCEPTION_IF_NULL(graph);
  InitBasicInfo(graph);
  IndependentNodeOutputProcess(graph);
#ifndef ENABLE_SECURITY
  SummaryInputProcess(graph);
#endif
  RefNodeProcess(graph);
  // TODO:just a workaround, fix it with reasonable way
  YetAnotherRefNodeProcess(graph);
  NonTaskSplitProcess(graph);
  UnReuseNodeProcess(graph);
  GenContiguousList(graph);
  GetNextOutputProcess(graph);

  if (tensors_list_.empty()) {
    MS_LOG(INFO) << "No Tensor from graph " << graph->graph_id();
    return true;
  }

  MS_LOG(INFO) << "Created " << streams_list_.size() << " streams (" << streams_groups_.size() << " groups), "
               << nodes_list_.size() << " nodes, " << tensors_list_.size() << " tensors, and "
               << contiguous_tensors_list_.size() << " contiguous lists";

#ifdef ENABLE_DUMP_IR
  SubModuleId module = SubModuleId::SM_OPTIMIZER;
  std::string name = "somas_pre_processed_info." + std::to_string(graph->graph_id());
  (void)mindspore::RDR::RecordString(module, name, SomasInfo());
  name = "somas_offline_log." + std::to_string(graph->graph_id());
  (void)mindspore::RDR::RecordString(module, name, Offline());
#endif

  if (save_graphs_) {
    std::string file_path = GetSaveGraphsPathName(
      "/somas_pre_processed_info_" + std::to_string(graph->graph_id()) + ".ir", save_graphs_path_);
    DumpSomasInfoIR(file_path);

    std::string offline_file_path =
      GetSaveGraphsPathName("/somas_offline_log_" + std::to_string(graph->graph_id()) + ".ir", save_graphs_path_);
    DumpOfflineIR(offline_file_path);
  }
  MS_LOG(DEBUG) << "Somas InitSomasTensors end.";
  return true;
}

void Somas::InitSomasStreamAndNode(const session::KernelGraph *graph) {
  MS_LOG(INFO) << "Somas InitSomasStreamAndNode start...";
  MS_EXCEPTION_IF_NULL(graph);
  std::vector<CNodePtr> kernel_cnodes;
  streams_list_ = {};
  nodes_list_ = {};
  size_t node_index = 0;
  if (graph->subgraph_multi_call()) {
    kernel_cnodes = graph->mem_reuse_exec_order();
  } else {
    kernel_cnodes = graph->execution_order();
  }
  for (size_t i = 0; i < kernel_cnodes.size(); i++) {
    auto kernel = kernel_cnodes[i];
    MS_EXCEPTION_IF_NULL(kernel);
    SomasStreamPtr stream = GetOrCreateCNodeStream(kernel);

    // Node
    NodeType type = kCommonNode;
    if (common::AnfAlgo::IsCommunicationOp(kernel)) {
      type = kCommunicationNode;
    }
    // һ�� CNode ����һ����Ӧ�� SomasNode
    std::shared_ptr<SomasNode> node = CreateSomasNodeFromCNode(node_index, type, stream, kernel);

    MS_EXCEPTION_IF_NULL(node);
    //node->scope_full_name_ = kernel->fullname_with_scope();
    nodes_list_.push_back(node);
    stream->nodes_.push_back(node);
    auto key = kernel.get();
    auto &nodes = nodes_map_[key];
    nodes.push_back(node);
    node_index++;
  }

  // make nodes_id map
  for (const auto &node : nodes_list_) {
    if (nodes_id_map_.find(node->GetId()) != nodes_id_map_.end()) {
      MS_LOG(EXCEPTION) << "Duplicate node id [" << node->GetId() << "]";
    }
    nodes_id_map_[node->GetId()] = node;
  }
  MS_LOG(INFO) << "Mark node summary: forward_min: " << SomasNode::forward_min
               << ", forward_max: " << SomasNode::forward_max
               << ", backward_min: " << SomasNode::backward_min
               << ", backward_max: " << SomasNode::backward_max
               << ", param_min: " << SomasNode::param_min
               << ", param_max: " << SomasNode::param_max;
}

std::shared_ptr<SomasNode>
Somas::CreateSomasNodeFromCNode(size_t &node_index, const NodeType &type, SomasStreamPtr &stream,
                                std::shared_ptr<CNode> &c_node) {
  auto node = std::make_shared<SomasNode>(node_index, type, stream);
  MS_EXCEPTION_IF_NULL(node);
  node->scope_full_name_ = c_node->fullname_with_scope();
  UpdateSomasNodeOffloadInfo(node_index, c_node, node);
  somas_node_ptr_to_cnode_ptr[node] = c_node;
  MS_LOG(DEBUG) << "Somas node: " << node->scope_full_name_
               << ", forward_min: " << SomasNode::forward_min
               << ", forward_max: " << SomasNode::forward_max
               << ", backward_min: " << SomasNode::backward_min
               << ", backward_max: " << SomasNode::backward_max
               << ", param_min: " << SomasNode::param_min
               << ", param_max: " << SomasNode::param_max;
  return node;
}

/// ���1�� CNode �� SwapMarker(Grad)���ӣ������ö�Ӧ�� SomasNode �� offload_forward_marker_���Ϊ�棬������ȫ��
/// max/min(id of SwapMarker(Grad))
/// \param node_index
/// \param kernel
/// \param node
void Somas::UpdateSomasNodeOffloadInfo(size_t node_index, const std::shared_ptr<CNode> &kernel,
                                       std::shared_ptr<SomasNode> &node) const {
  std::string op_name = common::AnfAlgo::GetCNodeName(kernel);
  if (op_name == "SwapMarker") {
    SomasNode::UpdateForwardOffloadMarkerIndex(node_index);
    node->offload_forward_marker_ = true;
  }
  if (op_name == "SwapMarkerGrad") {
    SomasNode::UpdateBackwardOffloadMarkerIndex(node_index);
    node->offload_backward_marker_ = true;
  }
  if (op_name == "SwapParamMarker"){
//    SomasNode::UpdateParamMarkerIndex(node_index);
    node->offload_param_marker_ = true;
  }
}

SomasStreamPtr Somas::GetOrCreateCNodeStream(const std::shared_ptr<CNode> &kernel) {
  SomasStreamPtr stream;
  auto stream_id = AnfAlgo::GetStreamId(kernel);
  auto it = find_if(streams_list_.begin(), streams_list_.end(),
                    [stream_id](const SomasStreamPtr &s) { return s->GetId() == stream_id; });
  if (it == streams_list_.end()) {
    stream = std::make_shared<SomasStream>(stream_id);
    streams_list_.push_back(stream);
  } else {
    stream = *it;
  }
  return stream;
}

/// ���� Graph ��������� Tensor�� WorkSpace Tensor��
/// \param graph
void Somas::InitSomasOutputAndWorkspaceTensors(const session::KernelGraph *graph) {
  MS_LOG(DEBUG) << "Somas InitSomasOutputAndWorkspaceTensors start...";
  MS_EXCEPTION_IF_NULL(graph);
  tensors_list_ = {};
  size_t tensor_index = 0;
  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel: kernel_cnodes) {
    CreateOutputTensorsOfCNode(kernel, tensor_index);
    CreateWorkSpaceTensorsOfCNode(kernel, tensor_index);
  }
}

void Somas::CreateWorkSpaceTensorsOfCNode(const CNodePtr &c_node, size_t &tensor_index) {
  auto nodes = nodes_map_[c_node.get()];
  auto node = nodes[0];
  auto stream = node->GetStream();
  auto kernel_mod = AnfAlgo::GetKernelMod(c_node);
  auto workspace_sizes = kernel_mod->GetWorkspaceSizeList();
  int workspace_tensor_index = 0;

  for (const auto &size: workspace_sizes) {
    SomasTensorPtr tensor = std::make_shared<SomasTensor>(tensor_index,
                                                          node, stream,
                                                          size, kLifeLongNone);
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->type_ = kWorkspace;
    tensor->lifetime_.start_ = node->GetId();
    tensor->lifetime_.end_ = (nodes.size() > 1) ? nodes.back()->GetId() : node->GetId();
    if (AnfAlgo::WorkspaceAddrExist(c_node, IntToSize(workspace_tensor_index))) {
      tensor->aligned_size_ = 0;
    }
    tensors_list_.push_back(tensor);
    tensors_map_[tensor_index] = tensor;
    stream->tensors_.push_back(tensor);
    std::for_each(nodes.begin(), nodes.end(), [tensor](auto &node) {
      MS_EXCEPTION_IF_NULL(node);
      node->tensors_.insert(tensor);
      node->workspace_tensors_.push_back(tensor);
    });
    tensor_index++;
    workspace_tensor_index++;
  }
}

void Somas::CreateOutputTensorsOfCNode(const CNodePtr &c_node, size_t &tensor_index) {
  auto nodes = nodes_map_[c_node.get()];
  auto node = nodes[0];
  auto stream = node->GetStream();
  auto kernel_mod = AnfAlgo::GetKernelMod(c_node);

  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(stream);
  MS_EXCEPTION_IF_NULL(kernel_mod);

  auto output_sizes = kernel_mod->GetOutputSizeList();
  auto output_index = 0;
  for (const auto &size: output_sizes) {
    // Ϊ CNode ��ÿ��������� 1����Ӧ�� SomasTensor
    auto tensor = CreateOneOutputTensorOfCNode(output_index, size, c_node, tensor_index);

    tensors_list_.push_back(tensor);
    tensors_map_[tensor_index] = tensor;
    stream->tensors_.push_back(tensor);
    // ѭ�� vector ��ʵ����ֻ�� 1 �� SomasNode��
    std::for_each(nodes.begin(), nodes.end(), [tensor](auto &node) {
      MS_EXCEPTION_IF_NULL(node);
      node->tensors_.insert(tensor);
      node->output_tensors_.push_back(tensor);
    });

    tensor_index++;
    output_index++;
  }
}

std::shared_ptr<SomasTensor>
Somas::CreateOneOutputTensorOfCNode(int output_index, const size_t &tensor_size, const CNodePtr &kernel,
                                    size_t &tensor_index) const {
  auto somas_nodes_of_cnode = nodes_map_.at(kernel.get());
  auto node = somas_nodes_of_cnode[0];
  auto stream = node->GetStream();
  // Set all output tensor lifelong to true.
  auto tensor = std::make_shared<SomasTensor>(tensor_index, node,
                                              stream, tensor_size, kLifeLongNone);
  MS_EXCEPTION_IF_NULL(tensor);
  tensor->lifetime_.start_ = node->GetId();
  size_t somas_nodes_num = somas_nodes_of_cnode.size();
  tensor->lifetime_.end_ = somas_nodes_num > 1 ? somas_nodes_of_cnode.back()->GetId() : node->GetId();
  tensor->type_ = kOutputOnly;
  // somas_nodes_num �� pangu alpha 2.6B 8 layers ȫΪ 1.
  MS_LOG(INFO) << "SomasTensor index: " << tensor_index << ", nodes size: " << somas_nodes_num;
  if (AnfAlgo::OutputAddrExist(kernel, IntToSize(output_index))) {
    tensor->aligned_size_ = 0;
  }
  return tensor;
}

void Somas::InitSomasInputTensors(const session::KernelGraph *graph) {
  MS_LOG(DEBUG) << "Somas InitSomasInputTensors start...";
  MS_EXCEPTION_IF_NULL(graph);
  // is_all_nop_node Ϊ�棬��ʾGraph�����в������Ƕ����ݣ�Tensor����ά�ȵı任���������ݱ���û�б仯��
  bool is_all_nop_node = opt::IsAllNopNode(graph);
  static const auto enable_fusion_clear = (common::GetEnv("ENV_FUSION_CLEAR") == "1");
  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel : kernel_cnodes) {
    if (common::AnfAlgo::GetCNodeName(kernel) != kAtomicAddrCleanOpName) {
      InitCommonNodeInputs(is_all_nop_node, kernel);
    } else {
      InitAtomicCleanInputs(enable_fusion_clear, kernel);
    }
  }
}

/// �� 1�� CNode ������ Tensor/Parameter ���г�ʼ����
/// \param is_all_nop_node �Ƿ�ȫΪ����ת������
/// \param kernel CNode �ڵ�
void Somas::InitCommonNodeInputs(bool is_all_nop_node, const CNodePtr &kernel) {
  auto somas_nodes_of_cur_cnode = nodes_map_[kernel.get()];
  auto first_somas_node_of_cur_cnode = somas_nodes_of_cur_cnode[0];
  MS_EXCEPTION_IF_NULL(first_somas_node_of_cur_cnode);
  MS_LOG(INFO) << "Somas node num of CNode:" << somas_nodes_of_cur_cnode.size();

  auto first_somas_node_stream = first_somas_node_of_cur_cnode->GetStream();
  MS_EXCEPTION_IF_NULL(first_somas_node_stream);

  auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
  size_t real_input_index = 0;
  for (size_t i = 0; i < input_tensor_num; i++) {
    session::KernelWithIndex prenode_with_index = GetIthInputKernelOfCNode(i, is_all_nop_node, kernel);
    AnfNodePtr &pre_anf_node_ptr = prenode_with_index.first;

    auto input_node = kernel->input(i + 1);
    if (common::AnfAlgo::CheckPrimitiveType(pre_anf_node_ptr, prim::kPrimMakeTuple)) {
      MS_LOG(EXCEPTION) << "Input node [" << input_node->DebugString() << "]'s input " << i << " is MakeTuple";
    }

    if (!AnfUtils::IsRealCNodeKernel(pre_anf_node_ptr)) {
      // Parameters or special nodes: Ϊ����������� SomasParameter ���ݽṹ��
      HandleNonRealPreNode(kernel, i, real_input_index, prenode_with_index);
      continue;
    }

    auto pre_somas_node = GetIthInputSomasNodeOfCNode(kernel, i, is_all_nop_node);
    auto input_somas_tensor = pre_somas_node->output_tensors_[prenode_with_index.second];
    MS_EXCEPTION_IF_NULL(input_somas_tensor);

    std::for_each(somas_nodes_of_cur_cnode.begin(), somas_nodes_of_cur_cnode.end(),
                  [input_somas_tensor](auto &somas_node) {
                    somas_node->input_tensors_.push_back(input_somas_tensor);
                  });

    if (input_somas_tensor->type_ == kOutputOnly) {
      input_somas_tensor->type_ = kCommon;
    }
    input_somas_tensor->destinationStreams_.insert(first_somas_node_stream);

    SetInputSomasTensorOffloadFlags(somas_nodes_of_cur_cnode, input_somas_tensor);
    MS_LOG(DEBUG) << "check input_somas_tensor id: " << input_somas_tensor->GetId()
                  << ", offload_control: " << input_somas_tensor->offload_control_
                  << ", nodes size: " << somas_nodes_of_cur_cnode.size();

    UpdateInputSomasTensorDestinationsAndLifeTime(somas_nodes_of_cur_cnode, input_somas_tensor);

    UpdateSomasNodeAndStreamAncestors(first_somas_node_of_cur_cnode, pre_somas_node, input_somas_tensor);
    real_input_index++;
  }
  MS_LOG(INFO) << "Common nodes handled over, create paras total nums: " << parameters_map_.size();
}

void Somas::UpdateSomasNodeAndStreamAncestors(std::shared_ptr<SomasNode> &first_somas_node_of_cur_cnode,
                                              std::shared_ptr<SomasNode> &pre_somas_node,
                                              std::shared_ptr<SomasTensor> &input_somas_tensor) const {
  if (first_somas_node_of_cur_cnode != pre_somas_node) {
    first_somas_node_of_cur_cnode->ancestor_nodes_.insert(pre_somas_node);
  }
  auto input_tensor_src_stream = input_somas_tensor->GetSourceStream();
  auto first_node_stream = first_somas_node_of_cur_cnode->GetStream();
  if (input_tensor_src_stream != first_node_stream) {
    first_node_stream->ancestor_streams_.insert(input_tensor_src_stream);
    input_somas_tensor->between_streams_ = true;
  }
}

void Somas::UpdateInputSomasTensorDestinationsAndLifeTime(vector<SomasNodePtr> &somas_nodes_of_cur_cnode,
                                                          std::shared_ptr<SomasTensor> &input_somas_tensor) const {
  for (auto &somas_node: somas_nodes_of_cur_cnode) {
    input_somas_tensor->destinations_.insert(somas_node);
    if (input_somas_tensor->lifetime_.end_ < somas_node->GetId()) {
      input_somas_tensor->lifetime_.end_ = somas_node->GetId();
    }
  }
}

/// ���һ�� SomasNode �� SwapMarker/Grad�ܿأ�min(id of SwapMarker/Grad) &lt node id &lt max(id of SwapMarker/Grad)),
/// ��� SomasNode ������ Tensor �����Ϊ offload tensor�����ڸ���ִ�����С����������� Node ���� Tensor����� 1�� Tensor���յ�
/// forward_marker_ ���Ϊ����Ҫ����ǰ�������� 1���Ը� TensorΪ����Ľڵ� ID &lt max(ID of SwapMarker)��ͬ�� 1�� Tensor���յ�
/// backward_marker_ ���Ϊ����Ҫ���㷴�������� 1���Ը� TensorΪ����Ľڵ� ID &lt max(ID of SwapMarkerGrad)
/// \param somas_nodes_of_cur_cnode CNode��Ӧ������ SomasNode�� vector
/// \param input_somas_tensor CNode ������ Tensor
void Somas::SetInputSomasTensorOffloadFlags(vector<SomasNodePtr> &somas_nodes_of_cur_cnode,
                                            std::shared_ptr<SomasTensor> &input_somas_tensor) const {
  bool tt_offload = TTOffloadEnabled();
  for (auto &somas_node: somas_nodes_of_cur_cnode) {
    if (somas_node->IsControlledByForwardOffload() && tt_offload) {
      MS_LOG(INFO) << "input_somas_tensor id: " << input_somas_tensor->GetId()
                   << ", somas node id: " << somas_node->GetId() << " controlled by SwapMarker node.";
      input_somas_tensor->forward_marker_ = true;
      input_somas_tensor->offload_control_ = true;
    } else if (somas_node->IsControlledByBackwardOffload() && tt_offload) {
      MS_LOG(INFO) << "input_somas_tensor id: " << input_somas_tensor->GetId()
                   << ", somas node id: " << somas_node->GetId() << " controlled by SwapMarkerGrad node.";
      input_somas_tensor->backward_marker_ = true;
      input_somas_tensor->offload_control_ = true;
    } else if (somas_node->IsControlledByOffloadMarker()) {
      MS_LOG(INFO) << "input_somas_tensor id: " << input_somas_tensor->GetId()
                   << ", somas node id: " << somas_node->GetId() << " controlled by SwapMarker or SwapMarkerGrad node.";
      input_somas_tensor-> pt_offload_marker_ = true;
    } else {
      input_somas_tensor-> pt_offload_marker_ = false;
      input_somas_tensor->offload_control_ = false;
      input_somas_tensor->forward_marker_ = false;
      input_somas_tensor->backward_marker_ = false;
      break;
    }
  }
}

std::shared_ptr<SomasNode>
Somas::GetIthInputSomasNodeOfCNode(const CNodePtr &kernel, size_t i, bool is_all_nop_node) {
  session::KernelWithIndex prenode_with_index = GetIthInputKernelOfCNode(i, is_all_nop_node, kernel);
  AnfNodePtr &pre_anf_node_ptr = prenode_with_index.first;
  auto iter = nodes_map_.find(pre_anf_node_ptr.get());
  if (iter == nodes_map_.end()) {
    MS_LOG(EXCEPTION) << "Kernel[" << kernel->fullname_with_scope() << "]'s input " << i << " ["
                      << pre_anf_node_ptr->fullname_with_scope() << "] is not init.";
  }

  auto pre_somas_node = iter->second.at(0);
  // PanguAlpha 2.6B 8 layers ȫ�� 1��
  MS_LOG(INFO) << "Pre Somas node num of pre CNode:" << iter->second.size();
  if (prenode_with_index.second > pre_somas_node->output_tensors_.size()) {
    MS_LOG(EXCEPTION) << "Output index " << prenode_with_index.second << " exceed input node ["
                      << pre_anf_node_ptr->fullname_with_scope() << "]'s outputs size "
                      << pre_somas_node->output_tensors_.size();
  }

  return pre_somas_node;
}

void Somas::HandleNonRealPreNode(const CNodePtr &kernel, size_t i, size_t &real_input_index,
                                 session::KernelWithIndex prenode_with_index) {
  auto op_name = AnfUtils::GetCNodeName(kernel);
  TypeId input_origin_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(kernel, i);
  if ((op_name == kDynamicRNNOpName || op_name == kDynamicGRUV2OpName) && input_origin_type == kMetaTypeNone) {
    return;
  }

  auto nodes = nodes_map_[kernel.get()];
  auto node = nodes[0];
  AnfNodePtr &pre_anf_node_ptr = prenode_with_index.first;

  auto parameter = GetSomasParameter(pre_anf_node_ptr, prenode_with_index.second);
  node->input_parameters_map_[real_input_index] = parameter;
  real_input_index++;
  MS_LOG(INFO) << "Input[" << i << "] of CNode: " << kernel->fullname_with_scope() << " is a parameter.";
  return;
}

session::KernelWithIndex
Somas::GetIthInputKernelOfCNode(size_t i, bool is_all_nop_node, const CNodePtr &kernel) const {
  auto input_node = kernel->input(i + 1);
  MS_EXCEPTION_IF_NULL(input_node);

  if (is_all_nop_node) {
    return common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, false);
  }

  return common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, true);
}

void Somas::InitAtomicCleanInputs(bool enable_fusion_clear, const CNodePtr &kernel) {
  auto node = nodes_map_[kernel.get()].at(0);
  MS_EXCEPTION_IF_NULL(node);
  auto stream = node->GetStream();
  MS_EXCEPTION_IF_NULL(stream);

  auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
  for (size_t i = 0; i < input_tensor_num; i++) {
    MS_EXCEPTION_IF_NULL(kernel->inputs()[i + 1]);
    auto pre_node = kernel->input(i + 1)->cast<CNodePtr>();
    auto iter = nodes_map_.find(pre_node.get());
    if (iter == nodes_map_.end()) {
      MS_LOG(EXCEPTION) << "Kernel[" << kernel->fullname_with_scope() << "]'s input ["
                        << pre_node->fullname_with_scope() << "] is not init.";
    }
    auto pre_somas_node = iter->second.at(0);
    MS_EXCEPTION_IF_NULL(pre_somas_node);
    // set clean output tensors
    if (common::AnfAlgo::HasNodeAttr(kAttrAtomicOutputIndexs, pre_node)) {
      auto clean_output_indexs = common::AnfAlgo::GetNodeAttr<std::vector<size_t>>(pre_node, kAttrAtomicOutputIndexs);
      for (auto index : clean_output_indexs) {
        if (index > pre_somas_node->output_tensors_.size()) {
          MS_LOG(EXCEPTION) << "Output index " << index << " exceed input node [" << pre_node->fullname_with_scope()
                            << "]'s outputs size " << pre_somas_node->output_tensors_.size();
        }
        auto input_somas_tensor = pre_somas_node->output_tensors_[index];
        MS_EXCEPTION_IF_NULL(input_somas_tensor);
        node->input_tensors_.push_back(input_somas_tensor);
        if (enable_fusion_clear) {
          input_somas_tensor->lifelong_value_ = kLifeLongGraphAll;
          MS_LOG(INFO) << "Set " << node->scope_full_name_ << "'s Input node " << pre_somas_node->scope_full_name_
                       << " 's output" << index << " to lifelong";
        }
      }
    }
    // set clean workspace tensors
    if (common::AnfAlgo::HasNodeAttr(kAttrAtomicWorkspaceIndexs, pre_node)) {
      auto clean_workspace_indexs =
        common::AnfAlgo::GetNodeAttr<std::vector<size_t>>(pre_node, kAttrAtomicWorkspaceIndexs);
      for (const auto &index : clean_workspace_indexs) {
        if (index > pre_somas_node->output_tensors_.size()) {
          MS_LOG(EXCEPTION) << "Workspace index " << index << " exceed input node [" << pre_node->fullname_with_scope()
                            << "]'s Workspace size " << pre_somas_node->workspace_tensors_.size();
        }
        auto input_somas_tensor = pre_somas_node->workspace_tensors_[index];
        MS_EXCEPTION_IF_NULL(input_somas_tensor);
        node->input_tensors_.push_back(input_somas_tensor);
        if (enable_fusion_clear) {
          input_somas_tensor->lifelong_value_ = kLifeLongGraphAll;
          MS_LOG(INFO) << "Set " << node->scope_full_name_ << "'s Input node " << pre_somas_node->scope_full_name_
                       << " 's workspace" << index << " to lifelong";
        }
      }
    }
  }
}

void Somas::InitSomasEventInfos() {
  MS_LOG(DEBUG) << "Somas InitSomasEventInfos start...";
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
    SomasTensorPtr tensor =
      std::make_shared<SomasTensor>(output_tensor_index, somas_send, somas_send->GetStream(), 0, kLifeLongNone);
    tensor->lifetime_.start_ = somas_send->GetId();
    tensor->lifetime_.end_ = somas_recv->GetId();
    tensor->type_ = kEventVirtualOutput;
    tensor->destinations_.insert(somas_recv);
    tensor->destinationStreams_.insert(somas_recv->GetStream());
    somas_send->tensors_.insert(tensor);
    somas_send->output_tensors_.push_back(tensor);
    somas_recv->input_tensors_.push_back(tensor);
    somas_recv->ancestor_nodes_.insert(somas_send);
    tensors_list_.push_back(tensor);
    tensors_map_[output_tensor_index] = tensor;
  }
  MS_LOG(DEBUG) << "Somas InitSomasEventInfos end.";
}

SomasParameterPtr Somas::CreateSomasParameter(const AnfNodePtr &node, size_t index) {
  MS_EXCEPTION_IF_NULL(node);
  auto id = parameters_list_.size();
  //��ȡ��̬�ڴ����ʱΪ Parameter������ڴ�
  auto device_addr = AnfAlgo::GetOutputAddr(node, index);
  if (device_addr == nullptr) {
    MS_LOG(EXCEPTION) << "Node " << node->fullname_with_scope() << " has no device address before Somas.";
  }
  auto param = std::make_shared<SomasParameter>(id, node->fullname_with_scope(), index,
                                                device_addr->GetPtr(),device_addr->GetSize());
  parameters_list_.push_back(param);
  para_id_to_device_map_[id] = const_cast<device::DeviceAddress *>(device_addr);
  para_id_to_src_anf_node_map_[id] = node;
  MS_LOG(INFO) << "Created SomasParameter with ID: " << id << " from AnfNode: " << node->fullname_with_scope();
  return param;
}

SomasParameterPtr Somas::GetSomasParameter(const AnfNodePtr &node, size_t index) {
  auto key = node.get();
  auto iter = parameters_map_.find(key);
  if (iter != parameters_map_.end()) {
    auto it = std::find_if(iter->second.begin(), iter->second.end(),
                           [index](const SomasParameterPtr &param) -> bool { return index == param->output_index_; });
    if (it != iter->second.end()) {
      return *it;
    } else {
      auto new_param = CreateSomasParameter(node, index);
      iter->second.push_back(new_param);
      parameters_map_[key].push_back(new_param);
      return new_param;
    }
  } else {
    // �ڴ��ھ�̬�ڴ����ʱȷ�����˴���Ҫ�޸�Ϊ��̬�ڴ棻
    auto param = CreateSomasParameter(node, index);
    parameters_map_[key].push_back(param);
    return param;
  }
}

void Somas::InitBasicInfo(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
#ifdef ENABLE_D
  streams_groups_ = device::ascend::AscendStreamAssign::GetInstance().get_stream_group();
#endif
  InitSomasStreamAndNode(graph);
  InitSomasOutputAndWorkspaceTensors(graph);
  InitSomasInputTensors(graph);//����SomasParameter�ĵط�
  InitSomasEventInfos();

  CreateExtraTensorsFromParameters();

  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);

#ifdef ENABLE_DUMP_IR
  SubModuleId module = SubModuleId::SM_OPTIMIZER;
  std::string name = "somas_initial_info." + std::to_string(graph->graph_id());
  (void)mindspore::RDR::RecordString(module, name, SomasInfo());
#endif

  save_graphs_ = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  save_graphs_path_ = context_ptr->get_param<std::string>(MS_CTX_SAVE_GRAPHS_PATH);
  if (save_graphs_path_.empty()) {
    save_graphs_path_ = ".";
  }
  if (save_graphs_) {
    std::string file_path =
      GetSaveGraphsPathName("/somas_initial_info_" + std::to_string(graph->graph_id()) + ".ir", save_graphs_path_);
    DumpSomasInfoIR(file_path);
  }
}

// �������� GetNext CNode�ڵ��Ӧ�� SomasNode �ڵ��������� SomasTensor ���������� & ���͡�
void Somas::GetNextOutputProcess(const session::KernelGraph *graph) {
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
      for (auto &tensor: getnext_output_tensors) {
        MS_EXCEPTION_IF_NULL(tensor);
        total_size += tensor->GetAlignedSize();
        tensor->lifelong_value_ = kLifeLongGraphAll;
        tensor->type_ = kGetNextOutput;
      }
    }
  }
  MS_LOG(INFO) << "Special Tensor total size: GetNext Output " << total_size;
}

void Somas::IndependentNodeOutputProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t total_size = 0;
  for (const auto &kernel: kernel_cnodes) {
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

#ifndef ENABLE_SECURITY
void Somas::SummaryInputProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  bool summary_exist = graph->summary_node_exist();
  if (!summary_exist) {
    return;
  }

  auto summary_nodes = graph->summary_nodes();
  if (summary_nodes.empty()) {
    return;
  }

  size_t total_summary_size = 0;
  for (auto &node_item : summary_nodes) {
    auto origin_node = node_item.second.first;
    size_t origin_index = IntToSize(node_item.second.second);
    auto item_with_index = common::AnfAlgo::VisitKernelWithReturnType(origin_node, origin_index, true);
    auto node = item_with_index.first;
    size_t index = item_with_index.second;
    auto iter = nodes_map_.find(node.get());
    if (iter != nodes_map_.end()) {
      auto input_node = iter->second.at(0);
      MS_EXCEPTION_IF_NULL(input_node);
      if (index < input_node->output_tensors_.size()) {
        auto tensor = input_node->output_tensors_[index];
        MS_EXCEPTION_IF_NULL(tensor);
        tensor->lifelong_value_ = kLifeLongGraphAll;
        tensor->type_ = kSummaryInput;
        total_summary_size += tensor->GetAlignedSize();
        MS_LOG(INFO) << "Set summary node input tensor's lifelong, node: " << node->fullname_with_scope()
                     << " index: " << index;
      } else {
        MS_LOG(WARNING) << "Index exceed size, node " << node->fullname_with_scope() << " index: " << index
                        << " size: " << input_node->output_tensors_.size();
      }
    } else {
      MS_LOG(WARNING) << "Can't find summary input node " << node->fullname_with_scope() << " index: " << index;
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: SummaryNodes: " << total_summary_size;
}
#endif

void Somas::YetAnotherRefNodeProcess(const session::KernelGraph *graph)  {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(INFO) << "begin YetAnotherRefNodeProcess";
  for (const auto &node: nodes_list_) {
    if (!node->offload_forward_marker_ && !node->offload_backward_marker_ )
      continue;

    MS_LOG(INFO) << "for yet another ref node " << node->scope_full_name_;
    if (node->input_tensors_.empty() || node->output_tensors_.empty()) {
      MS_LOG(INFO) << "for yet another ref node ignore " << node->scope_full_name_;
      continue;
    }

    SomasTensorPtr input_tensor = node->input_tensors_[0];
    SomasTensorPtr output_tensor = node->output_tensors_[0];
    MS_LOG(INFO) << "yet another ref node name " << node->scope_full_name_
                 << ", input tensor id:  " << input_tensor->GetId()
                 << ", output tensor id: " << output_tensor->GetId();

    std::vector<size_t> refnode_input_output;
    bool tt_offload = TTOffloadEnabled();
    if (node->offload_forward_marker_) {
      if (!input_tensor->offload_control_ && tt_offload) {
        input_tensor->offload_control_ = true;
        MS_LOG(INFO) << "The new offload_control_ flag of input tensor: "<< input_tensor->GetId() <<" is true";
      }
      refnode_input_output.push_back(output_tensor->GetId());
      refnode_input_output.push_back(input_tensor->GetId());
      ref_node_yets_.push_back(output_tensor->GetId());
    } else {
      refnode_input_output.push_back(input_tensor->GetId());
      refnode_input_output.push_back(output_tensor->GetId());
    }
    ref_node_constraints_.push_back(refnode_input_output);
  }
}

void Somas::RefNodeProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t total_output_size = 0;
  size_t total_input_size = 0;
  for (const auto &kernel : kernel_cnodes) {
    auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
    if (kernel_mod == nullptr) {
      MS_LOG(WARNING) << "Kernel mode is NULL Of " << kernel->fullname_with_scope();
      continue;
    }
    auto output_sizes = kernel_mod->GetOutputSizeList();
    size_t output_index = 0;
    for (const auto &size : output_sizes) {
      auto out_index = output_index;
      output_index++;
      session::AnfWithOutIndex out_pair(kernel, out_index);
      if (graph->IsInRefOutputMap(out_pair)) {
        auto origin_pair = graph->GetRefCorrespondOutput(out_pair);
        MS_EXCEPTION_IF_NULL(origin_pair.first);
        auto &node = nodes_map_[kernel.get()].at(0);
        MS_EXCEPTION_IF_NULL(node);
        auto output_tensor = node->output_tensors_[out_index];
        MS_EXCEPTION_IF_NULL(output_tensor);
        output_tensor->type_ = kRefNodeOutput;
        total_output_size += size;

        if (AnfUtils::IsRealCNodeKernel(origin_pair.first)) {
          auto ori_node = origin_pair.first->cast<CNodePtr>();
          auto ori_index = origin_pair.second;
          if (nodes_map_.find(ori_node.get()) == nodes_map_.end()) {
            MS_LOG(EXCEPTION)
              << "The ori_node is not included in nodes_map_ constructed from exec_order of graph. Info ori_node: "
              << ori_node->DebugString();
          }
          auto &repeat_node = nodes_map_[ori_node.get()].at(0);
          MS_EXCEPTION_IF_NULL(repeat_node);
          auto input_tensor = repeat_node->output_tensors_[ori_index];
          MS_EXCEPTION_IF_NULL(input_tensor);
          input_tensor->type_ = kRefNodeInput;
          total_input_size += input_tensor->aligned_size_;
          std::vector<size_t> refnode_input_output;
          refnode_input_output.push_back(input_tensor->GetId());
          refnode_input_output.push_back(output_tensor->GetId());
          ref_node_constraints_.push_back(refnode_input_output);
          MS_LOG(INFO) << "RefNode: input " << input_tensor->GetId() << " output " << output_tensor->GetId();
        }
      }
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: RefNode: input " << total_input_size << " output " << total_output_size;
}

void Somas::NonTaskSplitProcess(const session::KernelGraph *graph) {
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

void Somas::UnReuseNodeProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  vector<string> full_name_list = {};
  if (full_name_list.size() == 0) {
    return;
  }

  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel : kernel_cnodes) {
    MS_EXCEPTION_IF_NULL(kernel);
    auto full_name = kernel->fullname_with_scope();
    auto iter = std::find(full_name_list.begin(), full_name_list.end(), full_name);
    if (iter != full_name_list.end()) {
      MS_LOG(INFO) << "Set UnReuse Node in somas, Node:" << full_name;
      auto key = kernel.get();
      auto somas_node = nodes_map_[key].at(0);
      MS_EXCEPTION_IF_NULL(somas_node);
      // input
      auto inputs = somas_node->input_tensors_;
      for (auto &input : inputs) {
        MS_EXCEPTION_IF_NULL(input);
        input->lifelong_value_ = kLifeLongGraphAll;
      }

      // output
      auto outputs = somas_node->output_tensors_;
      MS_LOG(INFO) << "Output size of " << kernel->fullname_with_scope() << " is  " << outputs.size();
      for (auto &output : outputs) {
        MS_EXCEPTION_IF_NULL(output);
        output->lifelong_value_ = kLifeLongGraphAll;
      }

      // workspace
      auto workspaces = somas_node->workspace_tensors_;
      for (auto &workspace : workspaces) {
        MS_EXCEPTION_IF_NULL(workspace);
        workspace->lifelong_value_ = kLifeLongGraphAll;
      }
    }
  }
}

/// ��ȡ Graph ͼ�е�����ͨ����ڵ�� I/O tensor�б�����ÿ�� node ���������б������δ��뵽��contiguous_tensors_list_ �У���
/// AllGather-op9560 �ڵ������tensor��input_t_list = [25,24,23,22,21,20,26,19,18,17,15,14,13,12,11,10,16,9,8,7]��
/// ��� Tensor��output_t_l =[27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,
/// 54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,
/// 89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106],����contiguous_tensors_list_ �м�¼��
/// [input_t_list, output_t_l]
/// \param graph
void Somas::GenContiguousList(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  for (const auto &node : nodes_list_) {
    MS_EXCEPTION_IF_NULL(node);
    if (node->GetType() != kCommunicationNode) {
      continue;
    }

    // Contiguous input(SomaNode����������tensors�У���һ�������1���Ķ���size�� +512B
    if ((!node->input_tensors_.empty()) && (!node->input_tensors_[0]->contiguous_)) {
      if (node->input_tensors_[0]->aligned_size_) {
        node->input_tensors_[0]->aligned_size_ += kGapSize;
      }
      if (node->input_tensors_[node->input_tensors_.size() - 1]->aligned_size_) {
        node->input_tensors_[node->input_tensors_.size() - 1]->aligned_size_ += kGapSize;
      }
      std::vector<size_t> inputs;
      for (const auto &input_tensor : node->input_tensors_) {
        MS_EXCEPTION_IF_NULL(input_tensor);
        comm_input_total_size_ += input_tensor->aligned_size_;
        input_tensor->contiguous_ = true;
        inputs.push_back(input_tensor->GetId());
      }
      // ÿ��SomasNode����������tensor����1��������tensor�������ǵ����� tensorID���뵽 contiguous_tensors_list_��
      contiguous_tensors_list_.push_back(inputs);
    }

    // Contiguous output
    if ((!node->output_tensors_.empty()) && (!node->output_tensors_[0]->contiguous_)) {
      if (node->output_tensors_[0]->aligned_size_) {
        node->output_tensors_[0]->aligned_size_ += kGapSize;
      }
      if (node->output_tensors_[node->output_tensors_.size() - 1]->aligned_size_) {
        node->output_tensors_[node->output_tensors_.size() - 1]->aligned_size_ += kGapSize;
      }
      std::vector<size_t> outputs;
      for (const auto &output_tensor : node->output_tensors_) {
        MS_EXCEPTION_IF_NULL(output_tensor);
        comm_output_total_size_ += output_tensor->aligned_size_;
        output_tensor->contiguous_ = true;
        outputs.push_back(output_tensor->GetId());
      }
      contiguous_tensors_list_.push_back(outputs);
    }
  }
}

void Somas::ComputeConflictPairs() {
  if (tensors_list_.empty()) {
    MS_LOG(INFO) << "No Tensor for Conflict computing";
    return;
  }

  MS_LOG(INFO) << "Start Conflict Computing (Bitset Model)";
  auto start_conflict = std::chrono::system_clock::now();
  std::sort(nodes_list_.begin(), nodes_list_.end(), NodeSort);
  UpdateNodeAncestors();
  UpdateTensorDestinations();
  UpdateControlNode();
//  UpdateTensorSwapParamMarkerControlFlags();

  MS_LOG(INFO) << "Start Bitset";
  vector<DynamicBitSet> nodes_dependency = CalculateSomasNodesDependency();

  MS_LOG(INFO) << "Start Tensor Relation Computing";
  CalculateTensorReuseMatrix(nodes_dependency);

  MS_LOG(INFO) << "End Tensor Relation Computing";
  auto end_conflict = std::chrono::system_clock::now();
  MS_LOG(INFO) << "End Conflict Computing (Bitset Model)(time taken "
               << std::chrono::duration_cast<std::chrono::milliseconds>(end_conflict - start_conflict).count()
               << "ms)";
}

void Somas::CalculateTensorReuseMatrix(const vector<DynamicBitSet> &nodes_dependency) {
  size_t count = tensors_list_.back()->GetId() + 1;
  for (size_t i = 0; i < count; i++) {
    reuse_matrix_.emplace_back(count);
  }

  if (tensors_list_.size() < kParallelComputeSizeThreshold) {
    ComputeMultiTensorConflicts(tensors_list_, tensors_list_, nodes_dependency, &reuse_matrix_);
  } else {
    MS_LOG(INFO) << "Tensor Num " << tensors_list_.size() << " is larger than " << kParallelComputeSizeThreshold;
    MS_LOG(INFO) << "Enter Multi-Thread Mode...";
    size_t process_num = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
    MS_LOG(INFO) << "Threads Num is " << process_num;

    int64_t start_index = 0;
    int64_t total_size = tensors_list_.size();
    int64_t job_size = total_size / process_num;
    if (job_size == 0) {
      job_size = total_size;
    }
    std::vector<common::Task> tasks;
    while (start_index < total_size) {
      int64_t end_index = (start_index + job_size) > total_size ? total_size : start_index + job_size;
      auto jobs = std::vector<SomasTensorPtr>(tensors_list_.begin() + start_index, tensors_list_.begin() + end_index);
      auto task = [this, jobs, &nodes_dependency]() {
        this->ComputeMultiTensorConflicts(jobs, tensors_list_, nodes_dependency, &reuse_matrix_);
        return common::SUCCESS;
      };
      tasks.emplace_back(task);
      start_index += job_size;
    }

    common::ThreadPool::GetInstance().SyncRun(tasks);
  }
}

vector<DynamicBitSet> Somas::CalculateSomasNodesDependency() {
  std::vector<DynamicBitSet> nodes_dependency;

  size_t count = nodes_list_.back()->GetId() + 1;
  for (size_t i = 0; i < count; i++) {
    nodes_dependency.emplace_back(count);
  }

  MS_LOG(INFO) << "Start Path Computing";
  // Loop to compute ancestor paths via bitset for time dependence
  for (const auto &node: nodes_list_) {
    for (const auto &ancestor: node->ancestor_nodes_) {
      nodes_dependency[node->GetId()].SetBitTrue(ancestor->GetId());
      //�������ݣ�������ڵ�������ĳ�ڵ㣬���ӽڵ�Ҳ�����ڸýڵ�
      Union(&nodes_dependency[node->GetId()], &nodes_dependency[ancestor->GetId()]);
    }
  }
  MS_LOG(INFO) << "End Path Computing";
  return nodes_dependency;
}

void Somas::UpdateTensorDestinations() {
  // Loop to avoid tensors with empty destinations (add itself)
  for (const auto &tensor: tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->destinations_.size() == 0) {
      auto src_node = tensor->GetSourceNode();
      if (src_node) {
        tensor->destinations_.insert(src_node);
      }
    }
  }

  // Loop to compute max destinations in each stream
  for (const auto &tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->ComputeMaxDestinationId();
  }
}

void Somas::UpdateNodeAncestors() {
  // Loop to add edges within each stream (node order within stream)
  // ���� stream �е� node ������ node ���¡�
  for (const auto &stream: streams_list_) {
    MS_EXCEPTION_IF_NULL(stream);
    auto &nodes = stream->nodes_;
    std::sort(nodes.begin(), nodes.end(), NodeSort);
    for (size_t i = 1; i < nodes.size(); i++) {
      const auto &previous_node = nodes[i - 1];
      const auto &current_node = nodes[i];
      MS_EXCEPTION_IF_NULL(current_node);
      current_node->ancestor_nodes_.insert(previous_node);
    }
  }

  // Loop to add edges from end to beginning of next group
  // ÿ�� stream Group �е��������� stream �нڵ�����ȹ�ϵ���¡�
  for (const auto &group: streams_groups_) {
    for (size_t i = 1; i < group.size(); i++) {
      size_t previous_stream = group[i - 1];
      size_t current_stream = group[i];

      auto it =
        std::find_if(streams_list_.begin(), streams_list_.end(),
                     [previous_stream](const SomasStreamPtr &stream) {
                       return stream->GetId() == previous_stream;
                     });
      if (it == streams_list_.end()) {
        continue;
      }
      auto &last_node_in_prev_stream = (*it)->nodes_.back();

      it = std::find_if(streams_list_.begin(), streams_list_.end(),
                        [current_stream](const SomasStreamPtr &stream) {
                          return stream->GetId() == current_stream;
                        });
      if (it == streams_list_.end()) {
        continue;
      }
      auto &first_node_in_cur_stream = (*it)->nodes_.front();

      first_node_in_cur_stream->ancestor_nodes_.insert(last_node_in_prev_stream);
    }
  }
}

void Somas::ComputeMultiTensorConflicts(const std::vector<SomasTensorPtr> &calc_tensors_list,
                                        const std::vector<SomasTensorPtr> &all_tensors_list,
                                        const vector<DynamicBitSet> &nodes_dependency,
                                        std::vector<DynamicBitSet> *tensor_relation) const {
  auto start = std::chrono::system_clock::now();
  MS_LOG(INFO) << "Start Computing Conflicts Pairs, tensors list size is " << calc_tensors_list.size();
  for (size_t i = 0; i < calc_tensors_list.size(); i++) {
    auto calc_tensor = calc_tensors_list[i];
    MS_EXCEPTION_IF_NULL(calc_tensor);
    MS_LOG(INFO)
        << "compute calc for " << calc_tensor->GetId() << ", source node name " << calc_tensor->source_op_name_;
    if (calc_tensor->IsLifelong() || calc_tensor->IsSemiLifelongEnd() || calc_tensor->IsRefOverlap() ||
        calc_tensor->GetAlignedSize() == 0) {
      MS_LOG(INFO)
          << "dont calc for " << calc_tensor->GetId() << ", source node name: " << calc_tensor->source_op_name_
          << ", liflong: " << calc_tensor->IsLifelong() << ", semilife end: " << calc_tensor->IsSemiLifelongEnd()
          << ", refoverlap: " << calc_tensor->IsRefOverlap() << ", aligned size: " << calc_tensor->GetAlignedSize();
      continue;
    }

    ComputeOneTensorConflicts(calc_tensor, all_tensors_list, nodes_dependency, tensor_relation);
  }
  auto end = std::chrono::system_clock::now();
  MS_LOG(INFO) << "End Computing Conflicts Pairs (time taken "
               << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << "ms)";
}

void Somas::ComputeOneTensorConflicts(const std::shared_ptr<SomasTensor> &calc_tensor,
                                      const std::vector<SomasTensorPtr> &all_tensors_list,
                                      const vector<DynamicBitSet> &nodes_dependency,
                                      std::vector<DynamicBitSet> *tensor_relation) const {
  MS_EXCEPTION_IF_NULL(calc_tensor);
  size_t pt_reuse_pair_num = 0;
  size_t marker_node_num = forward_control_nodes_list_.size();
  size_t first_controller_id = 65536;
  size_t last_controller_id = 0;
  bool first_marker_as_controller_op = GetFirstMarkerAsControllerOpFlag();
  if (!first_marker_as_controller_op && marker_node_num >= 2) {
    first_controller_id = forward_control_nodes_list_[1]->GetId();
  } else if (marker_node_num > 0){
    first_controller_id = forward_control_nodes_list_[0]->GetId();
  }
  size_t marker_grad_node_num = backward_control_nodes_list_.size();
//  size_t last_controller_id = first_marker_as_controller_op ?
//                          backward_control_nodes_list_[marker_grad_node_num-1]->GetId() : backward_control_nodes_list_[marker_grad_node_num-2]->GetId();
  if (marker_grad_node_num > 0) {
    last_controller_id = backward_control_nodes_list_[marker_grad_node_num-1]->GetId();
  }
  size_t filter_small_param_threshold = GetThresholdForFilteringSmallParam();

  for (size_t j = 0; j < all_tensors_list.size(); j++) {
    auto target_tensor = all_tensors_list[j];
    MS_EXCEPTION_IF_NULL(target_tensor);

    if ((*tensor_relation)[calc_tensor->GetId()].IsBitTrue(target_tensor->GetId()) ||
        (*tensor_relation)[target_tensor->GetId()].IsBitTrue(calc_tensor->GetId())) {
      MS_LOG(DEBUG) << "No action, calc_tensor id:" << calc_tensor->GetId()
                    << ", target_tensor id: " << target_tensor->GetId();
      continue;
    }

    if (calc_tensor == target_tensor || target_tensor->IsLifelong() || target_tensor->IsSemiLifelongStart() ||
        target_tensor->IsRefOverlap() || target_tensor->GetAlignedSize() == 0) {
      continue;
    }
    size_t calc_tensor_src_node_id = calc_tensor->GetSourceNode()->GetId();
    size_t target_tensor_src_node_id = target_tensor->GetSourceNode()->GetId();
    MS_LOG(DEBUG) << "head of calc_tensor id: " << calc_tensor->GetId()
                  << ", target_tensor id: " << target_tensor->GetId()
                  << ", calc_src_node id: " << calc_tensor_src_node_id
                  << ", target_src_node: " << target_tensor_src_node_id
                  << ", calc tensor is parameter: " << calc_tensor->IsParameter()
                  << ", target tensor is parameter: " << target_tensor->IsParameter();//time consuming.
    // ������ͬһ���ڵ������ Tensor �޷�����
    if (calc_tensor_src_node_id == target_tensor_src_node_id) {
      continue;
    }
    // offload �� offload ���� tensor ���ܸ���
    if (calc_tensor->offload_control_ != target_tensor->offload_control_) {
      continue;
    }

    // Para tensor & para tensor ���ܸ���, Para tensor & �� MarkerControlled tensor ���ܸ���
    if ((calc_tensor->IsParameter() && target_tensor->IsParameter()) ||
        (!calc_tensor->IsControlledByMarker() && target_tensor->IsParameter()) ||
        (calc_tensor->IsParameter() && !target_tensor->IsControlledByMarker())
        ) {
      continue;
    }

    // P reuses T
    if (target_tensor->IsParameter()) {
      if (target_tensor->aligned_size_ <= filter_small_param_threshold) {
        continue;
      }
      size_t calc_tensor_life_start = calc_tensor->lifetime_.start_;
      size_t calc_tensor_life_end = calc_tensor->lifetime_.end_;
      if (!(first_controller_id < calc_tensor_life_start && calc_tensor_life_end < last_controller_id)) {
        continue;
      }

      if (TensorStreamInMarkerStreamGroup(calc_tensor) &&
          AllParaTensorDestNodesDependOnAllCalcTensorDestNode(calc_tensor, target_tensor, nodes_dependency)) {
        MS_LOG(DEBUG) << "Tensor: " << calc_tensor->GetId() << ", is marked: " << calc_tensor->IsControlledByMarker()
                     << " & para tensor: " << target_tensor->GetId() << " (TP)can reuse.";
        (*tensor_relation)[calc_tensor->GetId()].SetBitTrue(target_tensor->GetId());
        (*tensor_relation)[target_tensor->GetId()].SetBitTrue(calc_tensor->GetId());
        pt_reuse_pair_num++;
      }
      continue;
    }

    // T reuses P
    if (calc_tensor->IsParameter()) {
      if (calc_tensor->aligned_size_ <= filter_small_param_threshold) {
        continue;
      }
      size_t tgt_tensor_life_start = target_tensor->lifetime_.start_;
      size_t tgt_tensor_life_end = target_tensor->lifetime_.end_;
      if (!(first_controller_id < tgt_tensor_life_start && tgt_tensor_life_end < last_controller_id)) {
        continue;
      }

      if (AllCalcTensorDestNodesInDependencyOfTargetTensorSrcNode(calc_tensor, target_tensor_src_node_id,
                                                                  nodes_dependency)) {
        (*tensor_relation)[calc_tensor->GetId()].SetBitTrue(target_tensor->GetId());
        (*tensor_relation)[target_tensor->GetId()].SetBitTrue(calc_tensor->GetId());
        MS_LOG(DEBUG) << "Para tensor: " << calc_tensor->GetId() << " & tensor: " << target_tensor->GetId()
                     << ", is marked: " << calc_tensor->IsControlledByMarker() << " (PT)can reuse.";
        pt_reuse_pair_num++;
      }
      continue;
    }

    // ������ offload Tensor ֮��ĸ����ж�
    if ((!calc_tensor->offload_control_ && !target_tensor->offload_control_)) {
      if (AllCalcTensorDestNodesInDependencyOfTargetTensorSrcNode(calc_tensor, target_tensor_src_node_id,
                                                                  nodes_dependency)) {
        // calc_tensor and target_tensor have dependencies so they can reuse each other
        (*tensor_relation)[calc_tensor->GetId()].SetBitTrue(target_tensor->GetId());
        (*tensor_relation)[target_tensor->GetId()].SetBitTrue(calc_tensor->GetId());
      }
      continue;
    }
    // ���� offload Tensor ֮�临���߼��ж�, ���� offload tensor ������������ص������ߴ�С������޷����á�


    if (AreTwoMarkedTensorsLifeTimeOverLapped(calc_tensor, target_tensor)
        || calc_tensor->GetAlignedSize() != target_tensor->GetAlignedSize()) {
      continue;
    }
    // ǰ�򴫲����̸��������ж�
    bool fwd_all_in_dependency = AllCalcTensorMaxFwdDestNodesInDependencyOfTargetTensorSrcNode(calc_tensor,
                                                                                               target_tensor,
                                                                                               nodes_dependency);
    // ������̸��������ж�
    bool bwd_all_in_dependency = AllTargetTensorMaxBwdDestNodesInDependencyOfCalcTensorSrcNode(calc_tensor,
                                                                                               target_tensor,
                                                                                               nodes_dependency);
    if (fwd_all_in_dependency && bwd_all_in_dependency) {
      // calc_tensor and target_tensor have dependencies so they can reuse each other
      (*tensor_relation)[calc_tensor->GetId()].SetBitTrue(target_tensor->GetId());
      (*tensor_relation)[target_tensor->GetId()].SetBitTrue(calc_tensor->GetId());
      MS_LOG(INFO) << "reuse total ok, calc_tensor id :" << calc_tensor->GetId()
                   << ", target_tensor id: " << target_tensor->GetId()
                   << ", offload_control: " << target_tensor->offload_control_
                   <<", is parameter: " << target_tensor->IsParameter();
    }
  }
  MS_LOG(DEBUG) << "PT reuse pair num=" << pt_reuse_pair_num;
}

bool Somas::AreTwoMarkedTensorsLifeTimeOverLapped(const std::shared_ptr<SomasTensor> &calc_tensor,
                                                  const std::shared_ptr<SomasTensor> &target_tensor) const {
  int delta1 = calc_tensor->fwd_ctrl_chk_swapped_out_index - target_tensor->fwd_ctrl_start_swapout_index;
  int delta2 = target_tensor->bwd_ctrl_index_should_chk_swapped_in - calc_tensor->bwd_ctrl_swapin_pre_tensor_index;
  int delta3 = target_tensor->fwd_ctrl_chk_swapped_out_index - calc_tensor->fwd_ctrl_start_swapout_index;
  int delta4 = calc_tensor->bwd_ctrl_index_should_chk_swapped_in - target_tensor->bwd_ctrl_swapin_pre_tensor_index;
  bool life_time_full_contained = (delta1 > 0 && delta2 > 0) || (delta3 > 0 && delta4 > 0);
  if (!life_time_full_contained) {
    return true;
  }

  size_t index1 = calc_tensor->fwd_ctrl_start_swapout_index % SWAP_INTERVAL;
  size_t index2 = target_tensor->fwd_ctrl_start_swapout_index % SWAP_INTERVAL;
  if (index1 != index2 || calc_tensor->secondary_index_ != target_tensor->secondary_index_) {
    return true;
  }
  return false;
}

bool Somas::AllTargetTensorMaxBwdDestNodesInDependencyOfCalcTensorSrcNode(
  const std::shared_ptr<SomasTensor> &calc_tensor,
  const std::shared_ptr<SomasTensor> &target_tensor,
  const vector<DynamicBitSet> &nodes_dependency) const {
  bool all_in_dependency = true;
  size_t calc_tensor_bwd_min_dst_node_id = calc_tensor->offload_source_node_->GetId();

  for (const auto &dst_map: target_tensor->offload_backward_max_destinations_) {
    const auto &tgt_tensor_bwd_max_dst_node = dst_map.second;
    MS_EXCEPTION_IF_NULL(tgt_tensor_bwd_max_dst_node);

    size_t tgt_tensor_bwd_max_dst_node_id = tgt_tensor_bwd_max_dst_node->GetId();
    if (!nodes_dependency[calc_tensor_bwd_min_dst_node_id].IsBitTrue(tgt_tensor_bwd_max_dst_node_id)) {
      MS_LOG(DEBUG) << "offload no reuse 1, tgt_tensor id: " << target_tensor->GetId()
                    << ", calc_dst_node: " << calc_tensor->GetId()
                    << ", target_tensor id: " << tgt_tensor_bwd_max_dst_node_id
                    << ", target_src_node: " << calc_tensor_bwd_min_dst_node_id;
      return false;
    } else if (calc_tensor_bwd_min_dst_node_id == tgt_tensor_bwd_max_dst_node_id) {
      // calc_tensor is target_tensor's source node's input, can't reuse
      MS_LOG(DEBUG) << "offload no reuse 2, tgt_tensor id: " << target_tensor->GetId()
                    << ", calc_dst_node: " << calc_tensor->GetId()
                    << ", target_tensor id: " << tgt_tensor_bwd_max_dst_node_id
                    << ", target_src_node: " << calc_tensor_bwd_min_dst_node_id;
      return false;
    } else {
      MS_LOG(INFO) << "offload reuse ok, tgt_tensor id: " << target_tensor->GetId()
                   << ", calc_dst_node: " << calc_tensor->GetId()
                   << ", target_tensor id: " << tgt_tensor_bwd_max_dst_node_id
                   << ", target_src_node: " << calc_tensor_bwd_min_dst_node_id;
      all_in_dependency = true;
    }
  }
  return all_in_dependency;
}

bool Somas::AllCalcTensorMaxFwdDestNodesInDependencyOfTargetTensorSrcNode(
  const std::shared_ptr<SomasTensor> &calc_tensor,
  const std::shared_ptr<SomasTensor> &target_tensor,
  const vector<DynamicBitSet> &nodes_dependency) const {
  size_t target_tensor_src_node_id = target_tensor->GetSourceNode()->GetId();
  bool all_in_dependency = true;

  for (const auto &dst_map: calc_tensor->offload_forward_max_destinations_) {
    const auto &calc_tensor_fwd_max_dst_node = dst_map.second;
    MS_EXCEPTION_IF_NULL(calc_tensor_fwd_max_dst_node);
    if (nodes_dependency[target_tensor_src_node_id].IsBitTrue(calc_tensor_fwd_max_dst_node->GetId()) == false) {
      // calc_tensor's consumer is not in target_tensor's source node's dependency, not sure this consumer is done or
      // not when target_tensor produced
      MS_LOG(DEBUG) << "no reuse 1, calc_tensor id: " << calc_tensor->GetId()
                    << ", target_tensor id: " << target_tensor->GetId()
                    << ", calc_dst_node: " << calc_tensor_fwd_max_dst_node->GetId()
                    << ", target_src_node: " << target_tensor_src_node_id;
      return false;
    } else if (target_tensor_src_node_id == calc_tensor_fwd_max_dst_node->GetId()) {
      // calc_tensor is target_tensor's source node's input, can't reuse
      MS_LOG(DEBUG) << "no reuse 2, calc_tensor id :" << calc_tensor->GetId()
                    << ", target_tensor id: " << target_tensor->GetId()
                    << ", calc_dst_node: " << calc_tensor_fwd_max_dst_node->GetId()
                    << ", target_src_node: " << target_tensor_src_node_id;
      return false;
    } else {
      // calc_tensor's consumer is in target_tensor's source node's dependency, this consumer is done when
      // target_tensor produced
      MS_LOG(INFO) << "reuse ok, calc_tensor id: " << calc_tensor->GetId()
                   << ", target_tensor id: " << target_tensor->GetId()
                   << ", calc_dst_node: " << calc_tensor_fwd_max_dst_node->GetId()
                   << ", target_src_node: " << target_tensor_src_node_id
                   << ", offload_control: " << target_tensor->offload_control_;
      all_in_dependency = true;
    }
  }
  return all_in_dependency;
}

bool Somas::AllCalcTensorDestNodesInDependencyOfTargetTensorSrcNode(
  const std::shared_ptr<SomasTensor> &calc_tensor,
  size_t target_tensor_src_node_id,
  const vector<DynamicBitSet> &nodes_dependency) const {
  bool all_in_dependency = true;
  for (const auto &dst_map: calc_tensor->max_destinations_) {
    const auto &calc_tensor_dst_node = dst_map.second;
    MS_EXCEPTION_IF_NULL(calc_tensor_dst_node);
    if (!nodes_dependency[target_tensor_src_node_id].IsBitTrue(calc_tensor_dst_node->GetId())) {
      // calc_tensor's consumer is not in target_tensor's source node's dependency, not sure this consumer is done or
      // not when target_tensor produced
      return false;
    } else if (target_tensor_src_node_id == calc_tensor_dst_node->GetId()) {
      // calc_tensor is target_tensor's source node's input, can't reuse
      return false;
    } else {
      // calc_tensor's consumer is in target_tensor's source node's dependency, this consumer is done when
      // target_tensor produced
      all_in_dependency = true;
    }
  }
  return all_in_dependency;
}

bool Somas::NodeSort(const SomasNodePtr &node1, const SomasNodePtr &node2) {
  return node1->GetId() < node2->GetId();
}

template<typename InputIt>
std::string join(InputIt first, InputIt last, const std::string& separator = ",") {
  std::ostringstream result;
  if (first != last) {
    result << *first;
    while (++first != last) {
      result << separator << *first;
    }
  }
  return result.str();
}

bool Somas::Assign(const session::KernelGraph *graph) {
  MS_LOG(DEBUG) << "Somas Assign start...";
  if (tensors_list_.empty()) {
    MS_LOG(INFO) << "No Tensor for Assigner";
    return true;
  }

  // Ref Node Preprocessing
  UpdateRefTensorsConflict();
  /*
   *  ���� GetContiguousListContainRefTensor
   *  ����ֵ map��¼�� ComOp I/O Tensor ID Pair �� contiguous_tensors_list_ ��������λ�ã�
   *  ���� 1�� ComOp1 �� I/O tensor ID��2��4�� ComOp2�� I/O Tensor ID 9,15
   *  ���� 2�� contiguous_tensors_list_: [[1,2],[3,5],[10,101],[4,6], [5,9],[1001,15],....]
   *                             index:   0     1      2       3      4     5
   *  �򷵻�ֵΪ��{0:3, 4:5..}
   */
  std::map<size_t, size_t> contiguous_list_with_ref_index_map = GetContiguousListContainRefTensor();
  vector<vector<size_t>> contiguous_tensors_list_removed = contiguous_tensors_list_;
  std::set<vector<size_t>> contiguous_tensors_list_to_remove;
  // ѭ��Ч����contiguous_tensors_list_to_remove = {[4,6],[1001,15]...} ,��� tensor ���� list ����¼������
  for (const auto &ref_list_pair : contiguous_list_with_ref_index_map) {
    contiguous_tensors_list_to_remove.insert(contiguous_tensors_list_[ref_list_pair.second]);
  }

  // remove the contiguous list which all tensors' align size is 0
  // ѭ�������contiguous_tensors_list_������ tensor_id_list ��������� tensor ���� size��Ϊ 0����� Tensor ID list��׷�Ӽ�¼����
  for (auto contiguous_list : contiguous_tensors_list_) {
    bool all_tensors_zero_aligned_size = true;
    for (auto tensor_id : contiguous_list) {
      auto tensor = tensors_list_[tensor_id];
      MS_EXCEPTION_IF_NULL(tensor);
      if (tensor->aligned_size_ != 0) {
        all_tensors_zero_aligned_size = false;
        break;
      }
    }

    if (all_tensors_zero_aligned_size) {
      contiguous_tensors_list_to_remove.insert(contiguous_list);
    }
  }

  /*
   * ѭ�������contiguous_tensors_list_removed�м�¼���Ƴ� contiguous_tensors_list_to_remove ������ item��tensor_id_list)��
   * �Ľ�����磺[[1,2],[3,5],[10,101],[5,9],....]�����е� contiguous_tensors ������Ƴ���ȫ�� align_size Ϊ 0 �� tensor_id_list
   * ���Ƴ���
   */
  for (const auto &contiguous_list : contiguous_tensors_list_to_remove) {
    auto iterator =
      std::find(contiguous_tensors_list_removed.begin(), contiguous_tensors_list_removed.end(), contiguous_list);
    if (iterator != contiguous_tensors_list_removed.end()) {
      contiguous_tensors_list_removed.erase(iterator);
    } else {
      MS_LOG(WARNING) << "Could not find contiguous list to remove for ref";
    }
  }
  MS_LOG(INFO) << "End Solving Preprocessing for Ref Node";
  UpdateRefOverlapTensorsConflicts();

#ifdef SOMAS_DEBUG
  // Compute number of constraints for each tensor
  auto tensors_num = tensors_list_.size();
  for (auto tensor1 : tensors_list_) {
    auto ones_num = reuse_matrix_[tensor1->GetId()].CountOnesNum();
    tensor1->num_constraints_ = tensors_num - ones_num;
  }
#endif

  // Prepare solver info
  MS_LOG(INFO) << "Start Loop to create solver info";
  for (auto tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->GetSolverTensorDesc() != nullptr) {
      SomasSolverTensorDescPtr pSolverTensor = tensor->GetSolverTensorDesc();
      (void)solver_tensor_desc_map_.emplace(pSolverTensor->index_, pSolverTensor);
    }
  }
  MS_LOG(INFO) << "End Loop to create solver info";

  MS_LOG(INFO) << "Start Solving";
  if (solver_tensor_desc_map_.empty()) {
    MS_LOG(INFO) << "solver_tensor_desc_list is empty.";
    return true;
  }

  //////////////////////////////////////////////////////////////////////////////////////////////////////////////
  MS_LOG(INFO) << "Debugging info print start....";
  for (const auto &cont_tensors: contiguous_tensors_list_removed) {
    MS_LOG(INFO)<< "---------------------------------------------------------------------------------------";
    MS_LOG(INFO)<< join(cont_tensors.begin(), cont_tensors.end());
  }
  MS_LOG(INFO) << "Debugging info print end....";
  //////////////////////////////////////////////////////////////////////////////////////////////////////////////
  somas_solver_ = std::make_shared<SomasSolverPre>();
  auto status =
    somas_solver_->Solving(graph, &solver_tensor_desc_map_, &reuse_matrix_, contiguous_tensors_list_removed, false);
  MS_LOG(INFO) << "End Solving";
  if (status != SUCCESS) {
    GenGraphStatisticInfo();
    MS_LOG(EXCEPTION) << "SOMAS Solving Failed.";
  }

  MS_LOG(INFO) << "mem_base_addr_:" << mem_base_addr_ ;
  // Update solver_tensor_desc offset to tensors list
  for (const auto &tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->SetOffset();
  }

  UpdateRefTensorsOffset();
  UpdateContiguousTensorsOffset(contiguous_list_with_ref_index_map);

  // Set mem_offset_ value by solver result
  MS_LOG(INFO) << "before solver, mem_offset_=" << mem_offset_;
  mem_offset_ = static_cast<size_t>(somas_solver_->GetMaxOffset());
  MS_LOG(INFO) << "Somas Assign end, mem_offset_=" << mem_offset_;
  return true;
}

void Somas::AssignAddressPtrForAllParameters() {
  MS_LOG(INFO) << "mem_base_addr_:" << static_cast<void *>(mem_base_addr_);
  for (const auto &tensor : tensors_list_) {
    if (tensor->IsParameter()){
      size_t para_id = tensor_id_to_para_id_map_[tensor->GetId()];
      device::DeviceAddress *para_dev = para_id_to_device_map_[para_id];
      void* tensor_addr = static_cast<void *>(mem_base_addr_ + tensor->GetOffset());
      for (const auto &para: parameters_list_) {
        if (para->id_ == para_id){
          para->addr_ = tensor_addr;
          break;
        }
      }
      para_dev->set_ptr(tensor_addr);
      MS_LOG(DEBUG) << "Assign addr of para:" << para_id << " , with tensor id:" << tensor->GetId()
                   << " address, offset: " << tensor->GetOffset();
    }
  }
}

size_t Somas:: GetTensorActualAlignedSize(SomasTensorPtr tensor) {
    if (tensor->GetAlignedSize() > 0) {
        return tensor->GetAlignedSize();
    }
    // ref node tensor's actual aligned_size is the ref_base_tensor's aligned_size
    size_t tensor_actual_aligned_size = 0;
    for (auto ref_node_list : ref_node_constraints_) {
        size_t tid_0 = ref_node_list[0];
        auto iter = std::find(ref_node_list.begin(), ref_node_list.end(), tensor->GetId());
        if (iter != ref_node_list.end()) {
            auto find_ref_base_tensor = std::find_if(tensors_list_.begin(), tensors_list_.end(),
                                                     [tid_0](SomasTensorPtr stp) {
                                                         return stp->GetId() == tid_0;
                                                     });
            auto ref_base_tensor = *find_ref_base_tensor;
            MS_EXCEPTION_IF_NULL(ref_base_tensor);
            tensor_actual_aligned_size = ref_base_tensor->GetAlignedSize();
            break;
        }
    }
    return tensor_actual_aligned_size;
}

void Somas::GetParaReuseMappingFromTensorOffsetAfterSomasSolved() {
  for (const auto &src_tensor : tensors_list_) {
    for (const auto &tgt_tensor : tensors_list_) {
      if (!src_tensor->IsParameter() || tgt_tensor->IsParameter()) {
        continue;
      }
      size_t p_start = src_tensor->GetOffset();
      size_t p_end = p_start + src_tensor->GetAlignedSize();
      size_t t_start = tgt_tensor->GetOffset();
      size_t t_aligned_size = GetTensorActualAlignedSize(tgt_tensor);
      size_t  t_end = t_start + t_aligned_size;
      if (tgt_tensor->contiguous_) {  // ͨ��tensorǰ��kGapSize��С��Ԥ��
          t_start -= kGapSize;
      }
      if ((p_start <= t_start && t_start < p_end) || (t_start <= p_start && p_start < t_end)) {
        pt_reuse_mapping_[src_tensor->GetId()].push_back(tgt_tensor->GetId());
      }
    }
  }
}

void Somas::PrintPTReuseInfo(uint32_t graph_id) {
  std::stringstream ss;
  for (const auto &mapping: pt_reuse_mapping_) {
    ss << "Para tensor id: " << mapping.first << ", reused with tensors:";
    auto reused_tensors = mapping.second;
    std::sort(reused_tensors.begin(), reused_tensors.end(),
              [](size_t tid_a, size_t tid_b){return tid_a < tid_b;});
    for (const auto &tensor_id: reused_tensors) {
      ss << tensor_id << ", ";
    }
    ss << std::endl;
  }
  MS_LOG(INFO) << "Graph: " << graph_id << ", " << pt_reuse_mapping_.size() <<  " PT reuse summary:\n" << ss.str();
}

/// ���� Map��¼�� ComOp I/O Tensor ID Pair ��contiguous_tensors_list_ ��������λ�ã��磺{0:3, 4:5..}
/// ���� ComOp1 �� I/O tensor ID��2��4�� ComOp2�� I/O Tensor ID 9,15
/// contiguous_tensors_list_: [[1,2],[3,5],[10,101],[4,6], [5,9],[1001,15],....]
///                     index:   0     1      2       3      4     5
/// \return 1 �� Map
std::map<size_t, size_t> Somas::GetContiguousListContainRefTensor() {
  // key: contiguous list index with ref node input; value: contiguous list index with ref node output
  std::map<size_t, size_t> contiguous_list_with_ref_index_map;
  // ���ظ�ʽ��{2:4, 9:15...}
  // ��ʾ ComOp1 ��I/O tensor ID �ֱ��� 2��4��ComOp2�� I/O Tensor ID �ֱ��� 9,15
  std::map<size_t, size_t> ref_tensors_in_contiguous_map = GetRefTensorsInContiguousList();
  std::map<size_t, std::map<size_t, std::set<size_t>>> contiguous_ref_list_error_check_map;
  for (const auto &ref_pair : ref_tensors_in_contiguous_map) {
    size_t ref_first = ref_pair.first;
    size_t ref_second = ref_pair.second;
    bool found_first = false;
    bool found_second = false;
    size_t index_first = 0;
    size_t index_second = 0;
    size_t index_in_list_first = 0;
    size_t index_in_list_second = 0;
    for (size_t index = 0; index < contiguous_tensors_list_.size() && (!found_first || !found_second); index++) {
      if (!found_first) {
        auto iterator_first =
          std::find(contiguous_tensors_list_[index].begin(), contiguous_tensors_list_[index].end(), ref_first);
        if (iterator_first != contiguous_tensors_list_[index].end()) {
          index_first = index;
          index_in_list_first = iterator_first - contiguous_tensors_list_[index].begin();
          found_first = true;
        }
      }
      if (!found_second) {
        auto iterator_second =
          std::find(contiguous_tensors_list_[index].begin(), contiguous_tensors_list_[index].end(), ref_second);
        if (iterator_second != contiguous_tensors_list_[index].end()) {
          index_second = index;
          index_in_list_second = iterator_second - contiguous_tensors_list_[index].begin();
          found_second = true;
        }
      }
    }

    if (!found_first) {
      MS_LOG(WARNING) << "Contiguous ref tensor " << ref_first << " not found in any contiguous list";
    }
    if (!found_second) {
      MS_LOG(WARNING) << "Contiguous ref tensor " << ref_second << " not found in any contiguous list";
    }
    if (contiguous_list_with_ref_index_map.find(index_first) == contiguous_list_with_ref_index_map.end() ||
        contiguous_list_with_ref_index_map[index_first] == index_second) {
      // ӳ���ϵ��{����tensor��contiguous_tensors_list_���������tensor �� contiguous_tensors_list_����}
      contiguous_list_with_ref_index_map[index_first] = index_second;
      // Checking for error cases
      if (index_in_list_first != index_in_list_second) {
        MS_LOG(WARNING) << "Inconsistency in contiguous ref: tensor " << ref_first << " in position "
                        << index_in_list_first << " of contiguous list " << index_first << " and tensor " << ref_second
                        << " in position " << index_in_list_second << " of contiguous list " << index_second;
      }
      contiguous_ref_list_error_check_map[index_first][index_second].insert(index_in_list_first);
    } else {
      MS_LOG(WARNING) << "Contiguous list " << index_first << " associated (ref node) with two other contiguous lists: "
                      << contiguous_list_with_ref_index_map[index_first] << " and " << index_second;
    }
  }

  for (auto check_list_pair : contiguous_ref_list_error_check_map) {
    auto first_list = check_list_pair.first;
    auto index_set_map = check_list_pair.second;
    for (auto index_set : index_set_map) {
      auto second_list = index_set.first;
      if (contiguous_tensors_list_[first_list].size() != contiguous_tensors_list_[second_list].size()) {
        MS_LOG(WARNING) << "Contiguous lists " << first_list << " and " << second_list
                        << " considered in ref do not have the same size";
      }
      for (size_t x = 0; x < contiguous_tensors_list_[second_list].size(); x++) {
        if (contiguous_ref_list_error_check_map[first_list][second_list].count(x) == 0) {
          MS_LOG(WARNING) << "Contiguous lists " << first_list << " and " << second_list
                          << " considered in ref: ref pair at in-lists index " << x << " has not been considered";
        }
      }
    }
  }
  return contiguous_list_with_ref_index_map;
}

/// ����1�� Map��ÿ��Pair��¼��ͨ���������͵� RefNode�� I/O Tensor(contiguous_����Ϊ true) ID���磺{2:4, 9:15...}
/// ��ʾ ComOp1 ��I/O tensor ID �ֱ��� 2��4��ComOp2�� I/O Tensor ID �ֱ��� 9,15
/// \return
std::map<size_t, size_t> Somas::GetRefTensorsInContiguousList() {
  // key: refnode input value: refnode output
  std::map<size_t, size_t> ref_tensors_in_contiguous_map;
  for (auto ref_node_list : ref_node_constraints_) {
    // Count contiguous tensors in ref list
    auto contiguous_in_ref_list = std::count_if(ref_node_list.begin(), ref_node_list.end(),
                                                [this](size_t tid) { return tensors_map_[tid]->contiguous_; });
    // Keep info about contiguous and check for errors
    if (ref_node_list.size() > kRefNodeTensorNum && contiguous_in_ref_list > 0) {
      MS_LOG(WARNING) << "Ref node of size greater than two with at least one contiguous tensor in";
    }
    if (ref_node_list.size() == kRefNodeTensorNum && contiguous_in_ref_list == 1) {
      MS_LOG(WARNING) << "Ref node of size two with only one contiguous tensor" << ref_node_list[0] << ":"
                      << tensors_map_[ref_node_list[0]]->contiguous_ << ", " << ref_node_list[1] << ":"
                      << tensors_map_[ref_node_list[1]]->contiguous_;
    }
    if (ref_node_list.size() == kRefNodeTensorNum && contiguous_in_ref_list == kRefNodeTensorNum) {
      ref_tensors_in_contiguous_map[ref_node_list[0]] = ref_node_list[1];
    }
  }
  return ref_tensors_in_contiguous_map;
}

void Somas::UpdateContiguousTensorsOffset(const std::map<size_t, size_t> &contiguous_ref_list_map) {
  // Handle contiguous ref node
  for (auto ref_list_pair : contiguous_ref_list_map) {
    size_t index_first = ref_list_pair.first;
    size_t index_second = ref_list_pair.second;
    for (size_t x = 0; x < contiguous_tensors_list_[index_second].size(); x++) {
      tensors_map_[contiguous_tensors_list_[index_second][x]]->offset_ =
        tensors_map_[contiguous_tensors_list_[index_first][x]]->offset_;
    }
  }

  // Contiguous gaps postprocessing
  for (auto list : contiguous_tensors_list_) {
    tensors_map_[list[0]]->offset_ += kGapSize;
    tensors_map_[list[0]]->aligned_size_ -= kGapSize;
  }
}

void Somas::UpdateRefTensorsOffset() {
  // Ref Node Postprocessing
  MS_LOG(INFO) << "\nStart Solving Postprocessing for Ref Node";
  // Set offset for rest of ref node list (ignored by solver due to ref node preprocessing)
  for (auto ref_node_list : ref_node_constraints_) {
    for (size_t i = 1; i < ref_node_list.size(); ++i) {
      tensors_map_[ref_node_list[i]]->offset_ = tensors_map_[ref_node_list[0]]->offset_;
    }
  }
}

void Somas::UpdateRefOverlapTensorsConflicts() {
  // Ref Overlap Preprocessing
  MS_LOG(INFO) << "Start Solving Preprocessing for Ref Overlap";
  // In ConflictComputing(), by use of ref_overlap_ flag, each tensor in a ref_overlap_list has all entries 1 in
  // cannot_reuse_ array Here, we allow reuse only among tensors in same list
  for (auto ref_overlap_list : ref_overlap_constraints_) {
    for (size_t tid_1 : ref_overlap_list) {
      for (size_t tid_2 : ref_overlap_list) {
        reuse_matrix_[tid_1].SetBitTrue(tid_2);
        reuse_matrix_[tid_2].SetBitTrue(tid_1);
      }
    }
  }
  MS_LOG(INFO) << "End Solving Preprocessing for Ref Overlap";
}

void Somas::UpdateRefTensorsConflict() {
  // Keep all constraints for first tensor in list
  for (auto ref_node_list : ref_node_constraints_) {
    size_t tid_0 = ref_node_list[0];
    for (SomasTensorPtr tensor : tensors_list_) {
      if (reuse_matrix_[tid_0].IsBitTrue(tensor->GetId()) == false) {
        continue;
      }
      auto iter1 = std::find(ref_node_yets_.begin(), ref_node_yets_.end(), tid_0);
      auto iter2 = std::find(ref_node_yets_.begin(), ref_node_yets_.end(), tensor->GetId());
      for (size_t tid : ref_node_list) {
        if (iter1 == ref_node_yets_.end()){  // ��marker���ӵ������ԭ���߼�����ref_node_list����һ�����ܺ�tensor����ʱ����refnode���ڴ�Ͳ�����tensor���ڴ渴��
          if (reuse_matrix_[tid].IsBitTrue(tensor->GetId()) == false) {
            reuse_matrix_[tid_0].SetBitFalse(tensor->GetId());
            reuse_matrix_[tensor->GetId()].SetBitFalse(tid_0);
            break;
          }
        } else { // marker���ӵ��������ref_node_list����һ���������marker���ӵ����tensor����ʱ����refnode���ڴ�Ų�����tensor���ڴ渴��
            if (reuse_matrix_[tid].IsBitTrue(tensor->GetId()) == false && iter2 == ref_node_yets_.end()) {
             reuse_matrix_[tid_0].SetBitFalse(tensor->GetId());
             reuse_matrix_[tensor->GetId()].SetBitFalse(tid_0);
             MS_LOG(INFO) << "Marker output tensor id: " << tid_0 << ", ref tensor id: " << tid << ", can not reuse tensor id: " << tensor->GetId() << std::endl;
             break;
           }
         }
      }
    }
    // Set rest to size 0, so that solver ignores them (if not contiguous)
    for (size_t i = 1; i < ref_node_list.size(); ++i) {
      if (!tensors_map_[ref_node_list[i]]->contiguous_) {
        tensors_map_[ref_node_list[i]]->aligned_size_ = 0;
      }
    }
  }
}

std::string Somas::GetSplitName(const std::string &scope_name) const {
  auto index = scope_name.rfind('/');
  if (index == std::string::npos) {
    return scope_name;
  } else {
    if (index < scope_name.size() - 1) {
      auto split_name = scope_name.substr(index + 1);
      return split_name;
    }
    return scope_name;
  }
}

std::string Somas::SomasInfo(bool calc_hash) const {
  std::ostringstream oss;
  if (!calc_hash) {
    DumpParameters(oss);
  }
  DumpTensors(oss);
  DumpNodes(oss);

  oss << "\n\nAll Stream Groups:\n\n";
  for (const auto &stream_group : streams_groups_) {
    for (const auto &stream : stream_group) {
      oss << "stm" << stream << " ";
    }
    oss << "\n";
  }

  if (!ref_node_constraints_.empty()) {
    oss << "\n\nAll Ref Node Info:\n\n";
    for (const auto &ref_in_out : ref_node_constraints_) {
      oss << "refnode input-output:";
      for (const auto &item : ref_in_out) {
        oss << "%" << item << "T ";
      }
      oss << "\n";
    }
  }

  for (const auto &event : event_map_) {
    std::pair<CNodePtr, CNodePtr> send_recv_pair = event.second;
    std::string send_split_name = GetSplitName(send_recv_pair.first->fullname_with_scope());
    std::string recv_split_name = GetSplitName(send_recv_pair.second->fullname_with_scope());
    oss << "event_id:" << event.first << " send:" << send_split_name << " recv:" << recv_split_name;
    oss << "\n";
  }

  return oss.str();
}

void Somas::DumpNodes(std::ostringstream &oss) const {
  oss << "\n\nAll Nodes:\n\n";
  for (const auto &node : nodes_list_) {
    MS_EXCEPTION_IF_NULL(node);
    auto scope_name = node->scope_full_name_;
    // std::string split_name = GetSplitName(scope_name);
    std::string split_name = scope_name;
    oss << "$" << node->GetId() << "\t" << split_name << "\t" << static_cast<int>(node->GetType()) << "\t";
    auto input_num = node->input_tensors_.size() + node->input_parameters_map_.size();
    oss << "inputs[";
    size_t tensor_index = 0;
    for (size_t input_index = 0; input_index < input_num; input_index++) {
      auto iter = node->input_parameters_map_.find(input_index);
      if (iter != node->input_parameters_map_.end()) {
        auto para_id = iter->second->id_;
        if (para_id_to_tensor_id_map_.find(para_id) != para_id_to_tensor_id_map_.end()){
          auto para_trans_to_tensor_id =  para_id_to_tensor_id_map_.at(para_id);
          oss << "%" << para_id << "P-"<< "%" << para_trans_to_tensor_id << "T, ";
        } else {
          oss << "%" << para_id << "P" << ", ";
        }
      } else {
        oss << "%" << node->input_tensors_[tensor_index]->GetId() << "T"
            << ", ";
        tensor_index++;
      }
    }

    oss << "]";
    oss << "\toutputs[";
    for (const auto &out : node->output_tensors_) {
      MS_EXCEPTION_IF_NULL(out);
      oss << "%" << out->GetId() << "T"
          << ", ";
    }
    oss << "]";
    oss << "\tworkspace[";
    for (const auto &wk : node->workspace_tensors_) {
      MS_EXCEPTION_IF_NULL(wk);
      oss << "%" << wk->GetId() << "T"
          << ", ";
    }
    oss << "]";
    oss << "\tstreamID["
        << "@" << node->GetStream()->GetId() << "]\n";
  }
}

void Somas::DumpTensors(std::ostringstream &oss) const {
  oss << "\n\nAll Tensors:\n\n";
  oss << "index:"
      << "\tsize:"
      << "\treal_size:"
      << "\toffset:"
      << "\taddr:"
      << "\ttype:"
      << "\tlifelong:"
      << "\tlife_start:"
      << "\tlife_end:"
      << "\tsource node name:"
      << "\tfrom para:\n";

  for (const auto &tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    auto src_node = tensor->GetSourceNode();
    auto scope_name = tensor->IsParameter() ? tensor->source_op_name_ : src_node->scope_full_name_;
    // std::string split_name = GetSplitName(scope_name);
    std::string split_name = scope_name;
    oss << "%" << tensor->GetId() << "T"
        << "\t"
        << "#" << tensor->GetAlignedSize() << "S"
        << "\t"
        << "#" << tensor->GetOriginalSize() << "S"
        << "\t"
        << "&" << tensor->GetOffset() << ""
        << "\t"
        << "&" << static_cast<void *>(tensor->GetOffset() + mem_base_addr_) << "\t"
        << tensor_type_name_map[tensor->type_] << "\t" << tensor->IsLifelong() << "\t" << tensor->lifetime_.start_
        << "\t" << tensor->lifetime_.end_ << "\t" << split_name << "\t" << tensor->GetParaId() << "\n";
  }
}

void Somas::DumpParameters(std::ostringstream &oss) const {
  oss << "All Parameters:\n\n";
  oss << "index:"
      << "\tsize:"
      << "\tstart_addr:"
      << "\tsource node name:"
      << "\tnode out index:\n";

  for (const auto &param : parameters_list_) {
    MS_EXCEPTION_IF_NULL(param);
    oss << "%" << param->id_ << "P"
        << "\t"
        << "#" << param->size_ << "S"
        << "\t"
        << "&" << param->addr_ << "\t" << param->source_node_name_ << "\t" << param->output_index_ << "\n";
  }
}

void Somas::DumpSomasInfoIR(const string filename) const { (void)Common::SaveStringToFile(filename, SomasInfo()); }

std::string Somas::Offline() const {
  std::ostringstream oss;

  for (auto tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    auto src_node = tensor->GetSourceNode();
    auto src_stm = tensor->GetSourceStream();
    if (tensor->IsOutputOnly() || tensor->type_ == TensorType::kRefNodeOutput) {
      oss << "Somas EDGE ERROR src=n" << (src_node ? src_node->GetId() : -1)
          << ", srcstm=" << (src_stm ? src_stm->GetId() : -1) << ", dst=nc"
          << ", dststm=nc"
          << ", workspace=0, size=" << tensor->GetOriginalSize()
          << ", lifelong=" << static_cast<int>(tensor->lifelong_value_) << ", tid=" << tensor->GetId()
          << ", start=" << tensor->lifetime_.start_ << ", end=" << tensor->lifetime_.end_ << std::endl;
    } else {
      std::map<size_t, size_t> dest_infos;
      for (SomasNodePtr dest_node: tensor->destinations_) {
        (void) dest_infos.emplace(dest_node->GetId(), dest_node->GetStream()->GetId());
      }

      for (auto dest_info: dest_infos) {
        oss << "Somas EDGE src=n" << (src_node ? src_node->GetId() : -1)
            << ", srcstm=" << (src_stm ? src_stm->GetId() : -1) << ", dst=n" << dest_info.first
            << ", dststm=" << dest_info.second << ", workspace=" << static_cast<int>(tensor->type_ == kWorkspace)
            << ", size=" << tensor->GetOriginalSize() << ", lifelong=" << static_cast<int>(tensor->lifelong_value_)
            << ", tid=" << tensor->GetId() << ", start=" << tensor->lifetime_.start_
            << ", end=" << tensor->lifetime_.end_ << std::endl;
      }
    }
  }
  for (vector<size_t> tList : contiguous_tensors_list_) {
    oss << "Somas CONTIGUOUS";
    for (size_t tid : tList) {
      oss << " " << tid;
    }
    oss << std::endl;
  }
  for (const auto &group : streams_groups_) {
    oss << "Somas GROUP";
    for (int64_t sid : group) {
      oss << " " << sid;
    }
    oss << std::endl;
  }
  return oss.str();
}

void Somas::DumpOfflineIR(const string filename) const {
  MS_LOG(INFO) << "Printing somas-log-from-graph log: " << filename;
  (void)Common::SaveStringToFile(filename, Offline());
}

std::string Somas::SomasMemory() const {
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

  std::map<size_t, std::map<size_t, SomasTensorPtr>> mem_list;

  for (const auto &output_tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(output_tensor);
    size_t key = output_tensor->offset_;
    auto iter = mem_list.find(key);
    if (iter == mem_list.end()) {
      std::map<size_t, SomasTensorPtr> id_tensor_map;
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
      if (place_tensor->GetSourceNode() != nullptr) {
        scope_name = place_tensor->GetSourceNode()->scope_full_name_;
        src_stm_id = place_tensor->GetSourceNode()->GetStream()->GetId();
      } else {
        scope_name = "Somas Tensor";
      }

      std::string split_name = GetSplitName(scope_name);
      oss << "#" << mem_map[place_tensor->GetOffset()] << "\t" << place_tensor->GetOffset() << "\t"
          << place_tensor->GetOffset() + place_tensor->GetAlignedSize() << "\t%" << place_tensor->GetId() << "T\t"
          << place_tensor->GetOriginalSize() << "\t" << place_tensor->GetAlignedSize() << "\t&"
          << static_cast<void *>(place_tensor->GetOffset() + mem_base_addr_) << "\t&"
          << static_cast<void *>(place_tensor->GetOffset() + mem_base_addr_ + place_tensor->GetAlignedSize())
          << "\t"
          << tensor_type_name_map[place_tensor->type_] << "\t" << split_name << "\tstm" << src_stm_id << "\t"
          << place_tensor->lifetime_.start_ << "\t" << place_tensor->lifetime_.end_ << "\n";
    }
  }
  return oss.str();
}

void Somas::DumpSomasMemoryIR(const string &filename) const { (void)Common::SaveStringToFile(filename, SomasMemory()); }

size_t Somas::CalcLowerBound() const {
  size_t max_node_id = std::accumulate(tensors_list_.begin(), tensors_list_.end(), 0, [](size_t max_id, auto tensor) {
    return std::max(max_id, tensor->lifetime_.end_);
  });

  std::map<size_t, size_t> lifetime_lb;
  for (size_t time = 0; time <= max_node_id; time++) {
    lifetime_lb[time] = 0;
  }

  size_t lower, upper;
  for (const auto &tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->lifelong_value_ == kLifeLongGraphAll) {
      lower = 0;
      upper = max_node_id;
    } else {
      lower = tensor->lifetime_.start_;
      upper = tensor->lifetime_.end_;
    }

    for (size_t time = lower; time <= upper; time++) {
      lifetime_lb[time] += tensor->GetAlignedSize();
    }
  }

  size_t max_lifetime = 0;
  for (size_t time = 0; time <= max_node_id; time++) {
    if (max_lifetime < lifetime_lb[time]) {
      max_lifetime = lifetime_lb[time];
    }
  }
  return max_lifetime;
}

void Somas::GenGraphStatisticInfo() {
  lower_bound_ = CalcLowerBound();
  for (const auto &tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    upper_bound_ += tensor->aligned_size_;
    if (tensor->type_ == kWorkspace) {
      workspace_total_size_ += tensor->aligned_size_;
    }
    if (tensor->lifelong_value_ == kLifeLongGraphAll) {
      lifelong_all_total_size_ += tensor->aligned_size_;
    } else if (tensor->lifelong_value_ == kLifeLongGraphStart) {
      lifelong_start_total_size_ += tensor->aligned_size_;
    } else if (tensor->lifelong_value_ == kLifeLongGraphEnd) {
      lifelong_end_total_size_ += tensor->aligned_size_;
    }
  }

  const double giga = 1024. * 1024. * 1024.;
  MS_LOG(INFO) << "Lower Bound: " << lower_bound_ << " (" << lower_bound_ / giga
               << " GB), Upper Bound: " << upper_bound_ << " (" << upper_bound_ / giga << " GB)";

  MS_LOG(INFO) << "\nTotal Dynamic Size (Upper Bound):\t" << upper_bound_ << "\n"
               << "Theoretical Optimal Size (Lower Bound):\t" << lower_bound_ << "\n"
               << "Total Workspace Size:\t" << workspace_total_size_ << "\n"
               << "Total Communication Input Tensor Size:\t" << comm_input_total_size_ << "\n"
               << "Total Communication Output Tensor Size:\t" << comm_output_total_size_ << "\n"
               << "Total LifeLong All Tensor Size:\t" << lifelong_all_total_size_ << "\n"
               << "Total LifeLong Start Tensor Size:\t" << lifelong_start_total_size_ << "\n"
               << "Total LifeLong End Tensor Size:\t" << lifelong_end_total_size_ << "\n"
               << "Reused Size(Allocate Size):\t" << mem_offset_ << "\n"
               << "Total Size(Allocate Size + Offload Size):\t" << GetTotalMemSize() << "\n\n\n";
}

uint8_t *Somas::GetNodeOutputPtr(const AnfNodePtr &node, size_t index) const {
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

uint8_t *Somas::GetNodeWorkSpacePtr(const AnfNodePtr &node, size_t index) const {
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
#ifndef ENABLE_SECURITY
void Somas::ConvertToProfilingNode(uint32_t graph_id) const {
#ifdef ENABLE_D
  auto graph_node = MemoryProfiling::GetInstance().GetGraphMemoryNode(graph_id);
  if (graph_node == nullptr) {
    graph_node = MemoryProfiling::GetInstance().AddGraphMemoryNode(graph_id);
    MS_LOG(INFO) << "Add graph memory node for dynamic memory profiling, graph id is " << graph_id;
  }

  for (const auto &tensor : tensors_list_) {
    TensorMemory tensor_memory;
    tensor_memory.SetTensorId(tensor->GetId());
    tensor_memory.SetAlignedSize(tensor->GetAlignedSize());
    tensor_memory.SetType(tensor_type_name_map[tensor->type_]);
    tensor_memory.SetLifeStart(tensor->lifetime_.start_);
    tensor_memory.SetLifeEnd(tensor->lifetime_.end_);
    tensor_memory.SetLifeLong(life_long_name_map[tensor->lifelong_value_]);
    graph_node->AddTensorMemory(tensor_memory);
  }

  for (const auto &node : nodes_list_) {
    NodeMemory node_memory;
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

SomasStreamPtr Somas::GetSomasStream(size_t stream_id) const {
  auto it = std::find_if(streams_list_.begin(), streams_list_.end(),
                         [stream_id](const SomasStreamPtr &stream) { return stream->GetId() == stream_id; });
  if (it != streams_list_.end()) {
    return *(it);
  } else {
    return nullptr;
  }
}

SomasNodePtr Somas::GetSomasNode(size_t node_id) const {
  auto it = nodes_id_map_.find(node_id);
  if (it == nodes_id_map_.end()) {
    return nullptr;
  } else {
    return it->second;
  }
}

void Somas::CreateExtraTensorsFromParameters() {
  size_t tensor_index = tensors_list_.size();
  size_t old_tensor_num = tensor_index;
  std::set<size_t> somas_para_ids;
  MS_LOG(INFO) << "node num:" << nodes_list_.size();
  for (const auto &node : nodes_list_) {
    SomasStreamPtr para_stream = node->GetStream();
    MS_LOG(INFO) << "node para num:" << node->input_parameters_map_.size();
    if (node->input_parameters_map_.empty()){
      continue;
    }
    for (const auto &index_para_pair: node->input_parameters_map_) {
      auto somas_para = index_para_pair.second;
      auto para_id = somas_para->id_;
      string para_scope_name = para_id_to_src_anf_node_map_[para_id]->fullname_with_scope();
      if (para_scope_name.find("adam_") == para_scope_name.npos){
        continue;
      }
      device::DeviceAddress *para_dev = para_id_to_device_map_[para_id];
      if (para_dev->GetPtr() != nullptr) {
        continue;
      }

      node->SetHasAdamPara(true);
      if (somas_para_ids.find(para_id) != somas_para_ids.end()){
        MS_LOG(INFO) << "Found para_id" << para_id;
        continue;
      }
      somas_para_ids.insert(para_id);
      MS_LOG(DEBUG) << "creating tensor: " << tensor_index
                   << " for para: " << para_id
                   << " and node scope: "  << para_scope_name << " start.";
      SomasTensorPtr tensor = std::make_shared<SomasTensor>(tensor_index,
                                                            para_scope_name, nullptr,
                                                            somas_para->size_, kLifeLongNone);
      MS_LOG(DEBUG) << "init tensor for para: " << para_id << " end.";

      tensor->type_ = kParameter; // newly added type for parameter.
      tensor->destinations_.insert(node);
      tensor->destinationStreams_.insert(node->GetStream());
      tensor->max_destinations_[para_stream] = node;
      tensor->lifetime_.start_ = node->GetId();
      tensor->lifetime_.end_ = node->GetId();
      tensor->source_op_name_ = somas_para->source_node_name_;
      tensor->SetCommonAlignSize();
      UpdateParaTensorInfoAccordingToOtherNodes(tensor, para_id, node->GetId());
      tensors_list_.emplace_back(tensor);
      tensors_map_[tensor_index] = tensor;
      tensor_id_to_para_id_map_[tensor_index] = para_id;
      para_id_to_tensor_id_map_[para_id] = tensor_index;
      tensor->SetParaId(para_id);
      // Assuming para is produced by the node that first using it as input para.
      // TODO: fixme: This assumption is incorrect obviously.
      for (const auto &node: nodes_list_) {
        if (node->GetId() == tensor->lifetime_.start_){
          tensor->SetSourceStream(node->GetStream());
          tensor->SetSourceNode(node);
          break;
        }
      }
      MS_LOG(INFO) << "==================enter para tensor dest lanes==================";
      std::stringstream ss1;
      for (const auto &dest_node: tensor->destinations_) {
        auto dest_node_id = dest_node->GetId();
        ss1 << dest_node_id << ", ";
      }
      MS_LOG(INFO) << "Para:" <<para_id <<" dest nodes: " << ss1.str();
      MS_LOG(INFO) << "==================exit para tensor dest lanes==================";

      tensor_index++;
    }
  }
  MS_LOG(INFO) << "Created total extra: " << tensors_list_.size() - old_tensor_num
               << " tensors for parameters.";
}

void Somas::UpdateParaTensorLifeTime(SomasTensorPtr para_tensor){
  size_t life_start = para_tensor->lifetime_.start_;
  size_t life_end = para_tensor->lifetime_.end_;

  for (const auto &node : nodes_list_) {
    for (const auto &index_para_pair: node->input_parameters_map_) {
       if (index_para_pair.second->id_ == para_tensor->GetParaId()){
         break;
       }
       if (node->GetId() < life_start){
         life_start = node->GetId();
       }
       if (node->GetId() > life_end){
         life_end = node->GetId();
       }
    }
  }
  para_tensor->lifetime_.start_ = life_start;
  para_tensor->lifetime_.end_ = life_end;
  return;
}

void Somas::UpdateParaTensorInfoAccordingToOtherNodes(SomasTensorPtr para_tensor, size_t para_id,
                                                      size_t first_dest_node_id) {
  for (const auto &cur_node: nodes_list_) {
    size_t cur_node_id = cur_node->GetId();
    if (cur_node_id == first_dest_node_id) {
      continue;
    }

    for (auto index_para_pair: cur_node->input_parameters_map_) {
      if (index_para_pair.second->id_ != para_id) {
        continue;
      }
      para_tensor->destinations_.insert(cur_node);
      const SomasStreamPtr &dest_stream = cur_node->GetStream();

      para_tensor->destinationStreams_.insert(dest_stream);
      if (para_tensor->max_destinations_.find(dest_stream) == para_tensor->max_destinations_.end()
          || (para_tensor->max_destinations_[dest_stream]->GetId() < cur_node_id)) {
        para_tensor->max_destinations_[dest_stream] = cur_node;
      }

      if (cur_node_id > para_tensor->lifetime_.end_) {
        para_tensor->lifetime_.end_ = cur_node_id;
      }
      if (cur_node_id < para_tensor->lifetime_.start_){
        para_tensor->lifetime_.start_ = cur_node_id;
      }
    }
  }
}

size_t Somas::FindMarkerStreamGroup() const {
  for (size_t idx = 0; idx < streams_groups_.size(); idx++) {
    const auto &group = streams_groups_[idx];
    for (size_t i = 1; i < group.size(); i++) {
      size_t stream_id = group[i];
      auto it = std::find_if(streams_list_.begin(), streams_list_.end(),
                             [stream_id](const SomasStreamPtr &stream) {
                                 return stream->GetId() == stream_id;
                             });
      if (it == streams_list_.end()) {
        continue;
      }
      auto nodes = (*it)->nodes_;
      for (auto &node: nodes) {
        if (node->scope_full_name_.find("SwapMarker") != node->scope_full_name_.npos) {
          return idx;
        }
      }
    }
  }
  return SIZE_MAX;
}

bool Somas::TensorStreamInMarkerStreamGroup(const std::shared_ptr<SomasTensor> &tensor) const {
  size_t marker_stream_idx = FindMarkerStreamGroup();
  assert(marker_stream_idx < SIZE_MAX);
  SomasNodePtr tensor_src_node = tensor->GetSourceNode();
  size_t stream_id = tensor_src_node->GetStream()->GetId();
  auto marker_stream_group = streams_groups_[marker_stream_idx];
  auto it = std::find(marker_stream_group.begin(), marker_stream_group.end(), stream_id);
  if (it == marker_stream_group.end()) {
    return false;
  }
  for (const auto &tensor_dst_node: tensor->destinations_) {
    stream_id = tensor_dst_node->GetStream()->GetId();
    it = std::find(marker_stream_group.begin(), marker_stream_group.end(), stream_id);
    if (it == marker_stream_group.end()) {
      return false;
    }
  }
  return true;
}

bool Somas::AllParaTensorDestNodesDependOnAllCalcTensorDestNode(const std::shared_ptr<SomasTensor> &tensor,
                                                                std::shared_ptr<SomasTensor> para_tensor,
                                                                const vector<DynamicBitSet> &nodes_dependency) const {
  for (const auto &tgt_para_dst_node: para_tensor->destinations_) {
    MS_EXCEPTION_IF_NULL(tgt_para_dst_node);
    for (const auto &calc_tensor_dest_node: tensor->destinations_) {
      // if one node use the cal tensor and para as its inputs, they can not reuse each other.
      if (calc_tensor_dest_node->GetId() == tgt_para_dst_node->GetId()){
        return false;
      }
      if (!nodes_dependency[tgt_para_dst_node->GetId()].IsBitTrue(calc_tensor_dest_node->GetId())) {
        return false;
      }
    }
  }
  return true;
}

bool Somas::AllCalcTensorDestNodesInDependencyOfTargetTensorDestNode(const std::shared_ptr<SomasTensor> &calc_tensor,
                                                                     const std::shared_ptr<SomasTensor> &target_tensor,
                                                                     const vector<DynamicBitSet> &nodes_dependency) const {
  for (const auto &cal_tensor_dest_node: calc_tensor->destinations_) {
    bool cal_tensor_dest_node_depend_by_tgt_para_tensor_dest_node = false;
    for (const auto &tgt_tensor_dest_node: target_tensor->destinations_) {
      if (cal_tensor_dest_node->GetId() == tgt_tensor_dest_node->GetId()){
        return false;
      }
      if (nodes_dependency[tgt_tensor_dest_node->GetId()].IsBitTrue(cal_tensor_dest_node->GetId())){
        cal_tensor_dest_node_depend_by_tgt_para_tensor_dest_node = true;
        break;
      }
    }

    if (!cal_tensor_dest_node_depend_by_tgt_para_tensor_dest_node){
      return false;
    }
  }
  return true;
}

void Somas::UpdateTensorSwapParamMarkerControlFlags() {
  for (const auto &tensor: tensors_list_) {
    size_t tensor_src_node_id = tensor->GetSourceNode()->GetId();

    if (tensor_src_node_id > SomasNode::forward_min) {
      tensor->pt_offload_marker_ = true;
    }
  }
}

void Somas::AssignPTReuseTensorToMarkerNode() {
  swap_marker_can_start_swapout_paras.resize(forward_control_nodes_list_.size());
  swap_marker_should_chk_swapped_out_paras.resize(forward_control_nodes_list_.size());
  swap_marker_can_start_swapin_paras.resize(forward_control_nodes_list_.size());

  marker_grad_can_start_swapin_paras.resize(backward_control_nodes_list_.size());
  marker_grad_should_chk_swapped_in_paras.resize(backward_control_nodes_list_.size());
//  marker_grad_can_start_swapout_paras.resize(backward_control_nodes_list_.size());

  size_t para_ctrl_node_num = param_control_nodes_list_.size();
//  para_marker_can_start_swapin_paras.resize(para_ctrl_node_num);
//  param_marker_should_chk_swapped_in_paras.resize(para_ctrl_node_num);
  para_marker_can_start_swapout_paras.resize(para_ctrl_node_num);
  for (const auto &para_tensors_pair: pt_reuse_mapping_) {
    size_t para_tensor_id = para_tensors_pair.first;
    auto find_para_tensor_res = std::find_if(tensors_list_.begin(), tensors_list_.end(),
                                             [para_tensor_id](SomasTensorPtr stp) {
                                               return stp->GetId() == para_tensor_id;
                                             });
    auto para_tensor = *find_para_tensor_res;
    MS_EXCEPTION_IF_NULL(para_tensor);

    vector<size_t> reused_tensor_ids = para_tensors_pair.second;

    std::pair<size_t, size_t> reuse_mem_life_range = GetPTReuseMemLifeRange(reused_tensor_ids);
    size_t reuse_mem_start = reuse_mem_life_range.first;
    size_t reuse_mem_end = reuse_mem_life_range.second;

    MS_LOG(INFO) << "Para tensor id: " << para_tensor_id
                 << " reused tensors node start: " << reuse_mem_start
                 << " node end: " << reuse_mem_end;
    // �ҵ�ȷ�� para tensor�Ѿ�������ϵ� marker node
    size_t chk_para_swapped_out_marker_node_id = FindMarkerNodeCheckingParaTensorSwappedOutDone(para_tensor,
                                                                                                reuse_mem_start);
    assert(chk_para_swapped_out_marker_node_id < SIZE_MAX);

    // �ҵ���ʼ���� para tensor�� marker node
    size_t swapout_para_marker_node_id = FindMarkerNodeStartSwappingOutParaTensor(para_tensor,
                                                                                  chk_para_swapped_out_marker_node_id,
                                                                                  1);
    assert(swapout_para_marker_node_id);
    if (swapout_para_marker_node_id == chk_para_swapped_out_marker_node_id) {
      MS_LOG(INFO) << "Para tensor id: " << para_tensor_id
                   << " will be swapped out and checked swapped out done by the same swap marker node: "
                   << swapout_para_marker_node_id;
    }
    size_t para_marker_node_num = FindParaMarkerNodeStartSwappingOutParaTensor(para_tensor);
    assert(para_marker_node_num < SIZE_MAX);
//    swap_marker_can_start_swapout_paras[0].push_back(para_tensor);
//    swap_marker_should_chk_swapped_out_paras[0].push_back(para_tensor);
    size_t bwd_ctrl_node_num = backward_control_nodes_list_.size();
    MS_LOG(INFO) << "Backward control node num:" << bwd_ctrl_node_num;
//    marker_grad_can_start_swapin_paras[bwd_ctrl_node_num - 1].push_back(para_tensor);
//    marker_grad_should_chk_swapped_in_paras[bwd_ctrl_node_num - 1].push_back(para_tensor);
    // �ҵ���ʼ���� para tensor�� marker grad node��
//    para_marker_can_start_swapin_paras[0].push_back(para_tensor);
//    param_marker_should_chk_swapped_in_paras[0].push_back(para_tensor);
    size_t id_of_bwd_node_swapping_in_para_tensor = FindMarkerNodeStartSwappingInParaTensor(para_tensor, reuse_mem_end);
    assert(id_of_bwd_node_swapping_in_para_tensor < SIZE_MAX);

    // �ҵ�ȷ�ϻ��� para tensor��ɵ� marker grad node��
    marker_grad_should_chk_swapped_in_paras[bwd_ctrl_node_num - 1].push_back(para_tensor);
    if (id_of_bwd_node_swapping_in_para_tensor == backward_control_nodes_list_[bwd_ctrl_node_num - 1]->GetId()) {
      MS_LOG(INFO) << "Para tensor id: " << para_tensor_id
                   << " will be swapped in and checked swapped in done by the same last swap marker grad node: "
                   << id_of_bwd_node_swapping_in_para_tensor;
    }
//    bool found_marker_grad_chk_swapping_in_para_done =
//      FindMarkerNodeCheckingSwapInParaTensorDone(para_tensor, id_of_bwd_node_swapping_in_para_tensor);
//    assert(found_marker_grad_chk_swapping_in_para_done);

//    bool found_para_marker_start_swapping_out_para = FindParaMarkerNodeStartSwappingOutParaTensor(para_tensor);
//    assert(found_para_marker_start_swapping_out_para);
//    MS_LOG(INFO) << "Para tensor id: " << para_tensor_id
//                 << " found_para_marker_start_swapping_out_para: " << found_para_marker_start_swapping_out_para;
  }
}

size_t Somas::FindMarkerNodeCheckingParaTensorSwappedOutDone(std::shared_ptr<SomasTensor> para_tensor,
                                                             size_t reuse_mem_start) {
//  size_t param_marker_node_num = param_control_nodes_list_.size();
//  MS_LOG(INFO) << "para ctrl node num: " << param_marker_node_num
//               << " reuse mem start:" << reuse_mem_start;

//  for (int i = param_marker_node_num - 1; i >= 0; i--) {
//    size_t cur_para_ctrl_node_id = param_control_nodes_list_[i]->GetId();
//    if (reuse_mem_start > cur_para_ctrl_node_id) {
//      param_marker_should_chk_swapped_in_paras[i].push_back(para_tensor);
//      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
//                   << " should be checked swapped out by para swap marker node: " << cur_para_ctrl_node_id;
//      return cur_para_ctrl_node_id;
//    }
//  }

//  size_t bwd_ctrl_node_num = backward_control_nodes_list_.size();
//  for (int i = bwd_ctrl_node_num - 1; i >= 0; i--) {
//    SomasNodePtr cur_bwd_ctrl_node = backward_control_nodes_list_[i];
//    size_t cur_bwd_ctrl_node_id = cur_bwd_ctrl_node->GetId();
//    if (reuse_mem_start > cur_bwd_ctrl_node_id) {
//      marker_grad_should_chk_swapped_in_paras[i].push_back(para_tensor);
//      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
//                   << " should be checked swapped out by marker grad node: " << cur_bwd_ctrl_node_id;
//      return cur_bwd_ctrl_node_id;
//    }
//  }

  size_t fwd_ctrl_node_num = forward_control_nodes_list_.size();
  for (int i = fwd_ctrl_node_num - 1; i >= 0; i--) {
    size_t cur_fwd_ctrl_node_id = forward_control_nodes_list_[i]->GetId();
    if (reuse_mem_start > cur_fwd_ctrl_node_id) {
      swap_marker_should_chk_swapped_out_paras[i].push_back(para_tensor);

      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
                   << " will be checked swapped out by swap marker node: " << cur_fwd_ctrl_node_id;
      return cur_fwd_ctrl_node_id;
    }
  }
  return SIZE_MAX;
}

size_t Somas::FindMarkerNodeStartSwappingOutParaTensor(std::shared_ptr<SomasTensor> para_tensor,
                                                       size_t pre_marker_node_id, size_t interval) {
//  size_t bwd_ctrl_node_num = backward_control_nodes_list_.size();
//  for (int i = bwd_ctrl_node_num - 1; i >= 0; i--) {
//    SomasNodePtr cur_bwd_ctrl_node = backward_control_nodes_list_[i];
//    size_t cur_bwd_ctrl_node_id = cur_bwd_ctrl_node->GetId();
//    if (cur_bwd_ctrl_node_id <= pre_marker_node_id - interval) {
//      marker_grad_can_start_swapout_paras[i].push_back(para_tensor);
//      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
//                   << " will be swapped out by swap grad marker node: " << cur_bwd_ctrl_node_id;
//      return cur_bwd_ctrl_node_id;
//    }
//  }
//  MS_LOG(INFO) << "Not found swapping out para tensor: " << para_tensor->GetId() << " in marker grad nodes.";

  size_t fwd_ctrl_node_num = forward_control_nodes_list_.size();
  for (int i = fwd_ctrl_node_num - 1; i >= 0; i--) {
    size_t cur_fwd_ctrl_node_id = forward_control_nodes_list_[i]->GetId();
    if (cur_fwd_ctrl_node_id <= pre_marker_node_id - interval) {
      swap_marker_can_start_swapout_paras[i].push_back(para_tensor);
      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
                   << " will be swapped out by swap marker node: " << cur_fwd_ctrl_node_id;
      return cur_fwd_ctrl_node_id;
    }
  }
  MS_LOG(INFO) << "Not found swapping out para tensor: " << para_tensor->GetId() << " in swap marker nodes.";

  size_t first_fwd_ctrl_node_id = forward_control_nodes_list_[0]->GetId();
  swap_marker_can_start_swapout_paras[0].push_back(para_tensor);
  MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
               << " will be swapped out by first swap marker node: " << first_fwd_ctrl_node_id;
  return first_fwd_ctrl_node_id;
}

size_t Somas::FindMarkerNodeStartSwappingInParaTensor(std::shared_ptr<SomasTensor> para_tensor,
                                                    size_t reuse_mem_end){
//  size_t swap_marker_node_num = backward_control_nodes_list_.size();
//  for (size_t i = 0; i < swap_marker_node_num; ++i) {
//    SomasNodePtr cur_swap_marker_node = forward_control_nodes_list_[i];
//    if (cur_swap_marker_node->GetId() > reuse_mem_end) {
//      swap_marker_can_start_swapin_paras[i].push_back(para_tensor);
//      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
//                   << " will be swapped in by swap marker node: " << cur_swap_marker_node->GetId();
//      return true;
//    }
//  }
  size_t marker_grad_node_num = backward_control_nodes_list_.size();
  for (size_t i = 0; i < marker_grad_node_num; ++i) {
    SomasNodePtr marker_grad_node = backward_control_nodes_list_[i];
    if (marker_grad_node->GetId() > reuse_mem_end) {
      marker_grad_can_start_swapin_paras[i].push_back(para_tensor);
      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
                   << " will be swapped in by marker grad node: " << marker_grad_node->GetId();
      return marker_grad_node->GetId() ;
    }
  }
  return SIZE_MAX;
//  size_t param_marker_node_num = param_control_nodes_list_.size();
//  for (size_t i = 0; i < param_marker_node_num; ++i) {
//    SomasNodePtr cur_para_ctrl_node = param_control_nodes_list_[i];
//    if (cur_para_ctrl_node->GetId() > reuse_mem_end) {
//      para_marker_can_start_swapin_paras[i].push_back(para_tensor);
//      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
//                   << " will be swapped in by para swap marker node: " << cur_para_ctrl_node->GetId();
//      return true;
//    }
//  }
}

std::pair<size_t, size_t> Somas::GetPTReuseMemLifeRange(vector<size_t> &reused_tensor_ids) {
  size_t reuse_mem_start= SIZE_MAX;
  size_t reuse_mem_end= 0;
  assert(reused_tensor_ids.size() > 0);
  for (const auto &reuse_tensor_id: reused_tensor_ids) {
    auto find_res = std::find_if(tensors_list_.begin(),
                                 tensors_list_.end(), [reuse_tensor_id](SomasTensorPtr tensor_ptr){
        return tensor_ptr->GetId() == reuse_tensor_id;
      });
    SomasTensorPtr first_tensor_ptr = *find_res;
    MS_EXCEPTION_IF_NULL(first_tensor_ptr);
    if (reuse_mem_end < first_tensor_ptr->lifetime_.end_){
      reuse_mem_end = first_tensor_ptr->lifetime_.end_;
    }
    if (reuse_mem_start > first_tensor_ptr->lifetime_.start_){
      reuse_mem_start = first_tensor_ptr->lifetime_.start_;
    }
  }
  return std::make_pair(reuse_mem_start, reuse_mem_end);
}

bool Somas::FindMarkerNodeCheckingSwapInParaTensorDone(SomasTensorPtr para_tensor,
                                                       size_t id_of_bwd_ctrl_node_start_swapping_in_para) {
  for (int i = backward_control_nodes_list_.size() - 1; i >= 0; i--) {
    auto cur_bwd_ctrl_node_id = backward_control_nodes_list_[i]->GetId();
    if (cur_bwd_ctrl_node_id >= id_of_bwd_ctrl_node_start_swapping_in_para) {
      marker_grad_should_chk_swapped_in_paras[i].push_back(para_tensor);
      MS_LOG(INFO) << "Para tensor id: " << para_tensor->GetId()
                   << " will be checked swapped in done by marker grad node: " << cur_bwd_ctrl_node_id;
      return true;
    }
  }

  return false;
}

size_t Somas::FindParaMarkerNodeStartSwappingOutParaTensor(SomasTensorPtr para_tensor) {
  for (size_t i = 0; i < param_control_nodes_list_.size(); i++) {
    para_marker_can_start_swapout_paras[i].push_back(para_tensor);
    MS_LOG(INFO) << "Para tensor: " << para_tensor->GetId()
                 << " should be swapped out by para marker node:"
                 << param_control_nodes_list_[i]->GetId();
  }
  return param_control_nodes_list_.size();
}

#endif
}  // namespace somas
}  // namespace mindspore
