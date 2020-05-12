/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "device/ascend/ascend_stream_assign.h"

#include <algorithm>
#include <utility>

#include "ir/manager.h"
#include "utils/context/ms_context.h"
#include "common/utils.h"
#include "session/anf_runtime_algorithm.h"
#include "device/kernel_adjust.h"
#include "predict/generator/utils/ir_model_util.h"
#include "pre_activate/common/helper.h"
#include "utils/utils.h"

namespace mindspore {
namespace device {
namespace ascend {
const uint32_t kHcomMaxTask = 5;
const uint32_t kCommonMaxTask = 350;
const uint32_t kIndependFirstStreamId = 1024;

void AscendStreamAssign::AssignStream(const shared_ptr<session::KernelGraph> &graph_ptr) {
  if (IsTaskSink()) {
    Reset();
    CheckBeforeStreamAssign(graph_ptr);
    GetAllReduceInfo(graph_ptr);
    AssignAllNodesStream(graph_ptr);
    UpdateIndependentStreamId(graph_ptr);
    FindHcomParallelStreams(graph_ptr);
    InsertStreamActive(graph_ptr);
    InsertSendRecvForHcomParallel(graph_ptr);
    InsertSendRecvForIndependent(graph_ptr);
    UpdateEventId(graph_ptr);
    GetNeedActiveStreams(graph_ptr);

    MS_LOG(INFO) << "after finish stream assign";
    PrintGraphExeOrders(graph_ptr);

    // Get info for D Model
    generator::IRModelUtil::GetInstance().set_event_num(total_event_num());
    generator::IRModelUtil::GetInstance().set_stream_num(total_common_stream_num() + total_independ_stream_num());
    // Init to 1,temporarily
    generator::IRModelUtil::GetInstance().set_batch_num(1);
  }
}

// section 0
void AscendStreamAssign::CheckBeforeStreamAssign(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  std::set<uint32_t> streams;
  uint32_t max_stream = 0;
  uint32_t min_stream = kInvalidStreamId;
  auto cnode_ptr_list = graph_ptr->execution_order();
  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    CNodePtr cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    uint32_t stream_id = AnfAlgo::GetStreamId(cur_cnode_ptr);
    if (stream_id == kInvalidStreamId) {
      continue;
    }

    (void)streams.emplace(stream_id);
    if (stream_id > max_stream) {
      max_stream = stream_id;
    }
    if (stream_id < min_stream) {
      min_stream = stream_id;
    }
  }

  if (!streams.empty()) {
    if (min_stream != 0) {
      MS_LOG(EXCEPTION) << "before stream assign, assigned stream should start from 0";
    }
    if (max_stream != (streams.size() - 1)) {
      MS_LOG(EXCEPTION) << "before stream assign, assigned stream should be consecutive";
    }
    total_common_stream_num_ = streams.size() - 1;
    first_stream_id_ = min_stream;
  }
}

void AscendStreamAssign::GetAllReduceInfo(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  CNodePtr cur_cnode_ptr = nullptr;
  auto cnode_ptr_list = graph_ptr->execution_order();
  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    if (IsHcom(cur_cnode_ptr)) {
      auto primitive = AnfAlgo::GetCNodePrimitive(cur_cnode_ptr);
      MS_EXCEPTION_IF_NULL(primitive);
      int fusion = GetValue<int>(primitive->GetAttr(kAttrFusion));
      if (fusion == 0) {
        // not fusion allreduce, don't deal
        MS_LOG(INFO) << "allrecue is not fusion allrecue, don't deal";
        continue;
      }
      MS_LOG(INFO) << "allreduce fusion type:" << fusion;
      CnodeKey allreduce_key = cur_cnode_ptr.get();
      last_fusion_allreduce_key_ = allreduce_key;
    }
  }
}

// section 1
void AscendStreamAssign::AssignAllNodesStream(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  auto cnode_ptr_list = graph_ptr->execution_order();
  CNodePtr pre_cnode_ptr = nullptr;
  uint32_t cur_index = 0;
  uint32_t cur_stream_id = 0;
  if (first_stream_id_ != kInvalidStreamId) {
    cur_stream_id = total_common_stream_num_ + 1;
  }

  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    CNodePtr cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    if (AnfAlgo::GetStreamId(cur_cnode_ptr) != kInvalidStreamId) {
      continue;
    }
    if (IsIndependentNode(cur_cnode_ptr)) {
      AssignIndependentStreamId(cur_cnode_ptr);
      continue;
    }
    if (pre_cnode_ptr == nullptr) {
      ++cur_index;
      pre_cnode_ptr = cur_cnode_ptr;
      AnfAlgo::SetStreamId(cur_stream_id, cur_cnode_ptr.get());
      if (first_stream_id_ == kInvalidStreamId) {
        first_stream_id_ = cur_stream_id;
      }
      if (IsHcom(cur_cnode_ptr)) {
        hcom_stream_list_.emplace(cur_stream_id);
      }
      continue;
    }

    AssignCommonStreamId(cur_cnode_ptr, &pre_cnode_ptr, &cur_index, &cur_stream_id);
  }
  SetCommonStreamNum(cur_stream_id);
  total_independ_stream_num_ = cur_independent_id_ - kIndependFirstStreamId + 1;
  MS_LOG(INFO) << "stream nums:common:" << total_common_stream_num_ << ",independ:" << total_independ_stream_num_;
}

void AscendStreamAssign::AssignIndependentStreamId(const CNodePtr &cur_cnode_ptr) {
  MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
  auto it = independent_stream_map_.find(cur_independent_id_);
  if (it == independent_stream_map_.end()) {
    AnfAlgo::SetStreamId(cur_independent_id_, cur_cnode_ptr.get());
    independent_stream_map_.insert(std::make_pair(cur_independent_id_, 1));
  } else {
    if (it->second < kCommonMaxTask) {
      AnfAlgo::SetStreamId(it->first, cur_cnode_ptr.get());
      it->second++;
    } else {
      cur_independent_id_++;
      AnfAlgo::SetStreamId(cur_independent_id_, cur_cnode_ptr.get());
      independent_stream_map_.insert(std::make_pair(cur_independent_id_, 1));
    }
  }
}

bool AscendStreamAssign::IsIndependentNode(const CNodePtr &node_ptr) {
  MS_EXCEPTION_IF_NULL(node_ptr);
  if (AnfAlgo::GetKernelType(node_ptr) != AICPU_KERNEL) {
    return false;
  }

  if (AnfAlgo::GetCNodeName(node_ptr) == kGetNextOpName) {
    MS_LOG(INFO) << "GetNext should not be independent node";
    return false;
  }

  uint32_t input_nums = AnfAlgo::GetInputTensorNum(node_ptr);
  if (input_nums == 0) {
    MS_LOG(INFO) << "node " << node_ptr->fullname_with_scope() << " is independent, as inputs nums is zero";
    return true;
  }

  auto inputs = node_ptr->inputs();
  for (size_t i = 1; i < inputs.size(); i++) {
    if (!inputs[i]->isa<ValueNode>()) {
      return false;
    }
  }
  MS_LOG(INFO) << "node " << node_ptr->fullname_with_scope() << " is independent, as inputs is all value node";
  return true;
}

void AscendStreamAssign::AssignCommonStreamId(const CNodePtr &cur_cnode_ptr, CNodePtr *pre_cnode_ptr,
                                              uint32_t *cur_index, uint32_t *cur_stream_id) {
  MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
  MS_EXCEPTION_IF_NULL(*pre_cnode_ptr);
  bool over_max_hcom_task = (IsHcom(cur_cnode_ptr) && (*cur_index) % kHcomMaxTask == 0);
  bool over_max_common_task = (!IsHcom(cur_cnode_ptr) && (*cur_index) % kCommonMaxTask == 0);
  bool pre_common_cur_hcom = (IsHcom(cur_cnode_ptr) && !IsHcom(*pre_cnode_ptr));
  bool pre_hcom_cur_common = (!IsHcom(cur_cnode_ptr) && IsHcom(*pre_cnode_ptr));
  if (over_max_hcom_task || over_max_common_task || pre_common_cur_hcom || pre_hcom_cur_common) {
    *cur_index = 0;
    ++(*cur_stream_id);
  }

  ++(*cur_index);
  AnfAlgo::SetStreamId(*cur_stream_id, cur_cnode_ptr.get());
  *pre_cnode_ptr = cur_cnode_ptr;

  // record ll hcom streams as hcom stream has different stream flag
  if (IsHcom(cur_cnode_ptr)) {
    auto it = std::find(hcom_stream_list_.begin(), hcom_stream_list_.end(), *cur_stream_id);
    if (it == hcom_stream_list_.end()) {
      MS_LOG(INFO) << "hcom stream id:" << *cur_stream_id;
      hcom_stream_list_.emplace(*cur_stream_id);
    }
  }
}

void AscendStreamAssign::SetCommonStreamNum(uint32_t cur_stream_id) {
  if (first_stream_id_ == kInvalidStreamId) {
    MS_LOG(INFO) << "cur common node size is zero";
    total_common_stream_num_ = 0;
  } else {
    total_common_stream_num_ = cur_stream_id + 1;
  }
}

// section 2:
void AscendStreamAssign::UpdateIndependentStreamId(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_LOG(INFO) << "start";
  MS_EXCEPTION_IF_NULL(graph_ptr);
  auto cnode_ptr_list = graph_ptr->execution_order();
  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    CNodePtr cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    uint32_t cur_stream_id = AnfAlgo::GetStreamId(cur_cnode_ptr);
    if (cur_stream_id >= kIndependFirstStreamId) {
      uint32_t update_id = cur_stream_id - kIndependFirstStreamId + total_common_stream_num_;
      AnfAlgo::SetStreamId(update_id, cur_cnode_ptr.get());
    }

    // update AtomicAddrClean stream same witch the next node
    if (i > 0 && AnfAlgo::GetCNodeName(cnode_ptr_list[i - 1]) == "AtomicAddrClean") {
      MS_LOG(INFO) << "update AtomicAddrClean stream id from[" << AnfAlgo::GetStreamId(cnode_ptr_list[i - 1])
                   << "] to [" << AnfAlgo::GetStreamId(cur_cnode_ptr) << "]";
      AnfAlgo::SetStreamId(AnfAlgo::GetStreamId(cur_cnode_ptr), cnode_ptr_list[i - 1].get());
    }
  }

  // update independent_id_
  cur_independent_id_ = cur_independent_id_ - kIndependFirstStreamId + total_common_stream_num_;
  MS_LOG(INFO) << "end";
}

// section 3
void AscendStreamAssign::FindHcomParallelStreams(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  CNodePtr cur_cnode_ptr = nullptr;
  CNodePtr pre_cnode_ptr = nullptr;
  uint32_t pre_stream_id = UINT32_MAX;
  auto cnode_ptr_list = graph_ptr->execution_order();
  for (uint32_t i = 0; i < cnode_ptr_list.size(); ++i) {
    cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    uint32_t cur_stream_id = AnfAlgo::GetStreamId(cur_cnode_ptr);
    if (i == 0) {
      pre_cnode_ptr = cur_cnode_ptr;
      pre_stream_id = cur_stream_id;
      continue;
    }

    bool pre_hcom = IsHcom(pre_cnode_ptr);
    bool diff_stream = (pre_stream_id != cur_stream_id);
    if (diff_stream && pre_hcom) {
      bool fusion_flag = IsFusionHcom(pre_cnode_ptr);
      CnodeKey hcom_key = pre_cnode_ptr.get();
      if (fusion_flag && hcom_key != last_fusion_allreduce_key_) {
        inner_parallel_streams_.emplace_back(std::vector<uint32_t>{pre_stream_id, cur_stream_id});
      }
    }

    pre_cnode_ptr = cur_cnode_ptr;
    pre_stream_id = cur_stream_id;
  }
}

// section 4
void AscendStreamAssign::InsertStreamActive(const std::shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_LOG(INFO) << "start";
  MS_EXCEPTION_IF_NULL(graph_ptr);
  std::vector<CNodePtr> update_cnode_list;
  CNodePtr cur_cnode_ptr = nullptr;
  CNodePtr pre_cnode_ptr = nullptr;
  uint32_t pre_stream_id = UINT32_MAX;

  auto cnode_ptr_list = graph_ptr->execution_order();
  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    uint32_t cur_stream_id = AnfAlgo::GetStreamId(cur_cnode_ptr);
    if (IsIndependentNode(cur_cnode_ptr)) {
      update_cnode_list.emplace_back(cur_cnode_ptr);
      continue;
    }

    bool inner_active = false;
    if (pre_cnode_ptr != nullptr) {
      inner_active = pre_stream_id != cur_stream_id && AnfAlgo::GetCNodeName(pre_cnode_ptr) != kStreamSwitchOpName &&
                     AnfAlgo::GetCNodeName(pre_cnode_ptr) != kSendOpName;
    }

    bool processed = IsProcessedStream(cur_stream_id);
    // 1)inner stream assign, need insert active op
    if (inner_active && !processed) {
      MS_LOG(INFO) << "Inner insert active op, self stream id[" << pre_stream_id << "]";
      CNodePtr active_ptr = KernelAdjust::GetInstance().CreateStreamActiveOp(graph_ptr);
      update_cnode_list.emplace_back(active_ptr);
      // 1.set stream id
      AnfAlgo::SetStreamId(pre_stream_id, active_ptr.get());
      // 2.set active stream ids
      std::vector<uint32_t> active_index_list;
      GetParallelStream(cur_stream_id, pre_stream_id, &active_index_list);
      AnfAlgo::SetNodeAttr(kAttrActiveStreamList, MakeValue<std::vector<uint32_t>>(active_index_list), active_ptr);
    }

    update_cnode_list.emplace_back(cur_cnode_ptr);
    processed_streams_.emplace(cur_stream_id);
    pre_stream_id = cur_stream_id;
    pre_cnode_ptr = cur_cnode_ptr;
  }
  graph_ptr->set_execution_order(update_cnode_list);
  MS_LOG(INFO) << "end";
}

bool AscendStreamAssign::IsProcessedStream(uint32_t stream_id) {
  auto it = std::find(processed_streams_.begin(), processed_streams_.end(), stream_id);
  if (it != processed_streams_.end()) {
    return true;
  }
  return false;
}

void AscendStreamAssign::GetParallelStream(uint32_t cur_stream_id, uint32_t stream_acitve_id,
                                           vector<uint32_t> *parallel_streams) {
  for (size_t i = 0; i < inner_parallel_streams_.size(); i++) {
    const auto &cur_parallel_streams = inner_parallel_streams_[i];
    auto it = std::find(cur_parallel_streams.begin(), cur_parallel_streams.end(), cur_stream_id);
    if (it != cur_parallel_streams.end()) {
      MS_LOG(INFO) << "stream id:" << cur_stream_id << " is parallel stream";
      for (size_t j = 0; j < cur_parallel_streams.size(); j++) {
        if (cur_parallel_streams[j] == stream_acitve_id) {
          MS_LOG(INFO) << "one of parallel stream id" << cur_parallel_streams[j]
                       << "is same with streamacvite stream id" << stream_acitve_id;
          continue;
        }
        (*parallel_streams).emplace_back(cur_parallel_streams[j]);
        processed_streams_.emplace(cur_parallel_streams[j]);
      }
      return;
    }
  }

  processed_streams_.emplace(cur_stream_id);
  (*parallel_streams).push_back(cur_stream_id);
}

// section5
void AscendStreamAssign::InsertSendRecvForHcomParallel(const shared_ptr<mindspore::session::KernelGraph> &graph_ptr) {
  MS_LOG(INFO) << "start";
  MS_EXCEPTION_IF_NULL(graph_ptr);
  auto cnode_ptr_list = graph_ptr->execution_order();
  vector<CNodePtr> cnodes = cnode_ptr_list;
  uint32_t cur_event_id = 0;
  auto it = cnodes.begin();
  while (it != cnodes.end() && (it + 1) != cnodes.end()) {
    MS_EXCEPTION_IF_NULL(*it);
    MS_EXCEPTION_IF_NULL(*(it + 1));
    if (IsHcom(*it) && !IsHcom(*(it + 1))) {
      bool is_fusion = IsFusionHcom(*it);
      if (!is_fusion) {
        ++it;
        continue;
      }
      CnodeKey hcom_key = (*it).get();
      if (hcom_key == last_fusion_allreduce_key_) {
        ++it;
        continue;
      }
      CNodePtr send_cnode_ptr = CreateSendApplyKernel(graph_ptr, cur_event_id, AnfAlgo::GetStreamId(*it));
      it = cnodes.insert(it + 1, send_cnode_ptr);

      auto target = FindTargetOp(it, cnodes.end(), *(it - 1));
      if (target == cnodes.end()) {
        MS_LOG(WARNING) << "hcom node[" << (*(it - 1))->fullname_with_scope()
                        << "] can't find target for insert recv op, no insert send/recv";
        it = cnodes.erase(it);
        continue;
      }

      // deal recv op
      uint32_t stream_id = AnfAlgo::GetStreamId(*target);
      CNodePtr recv_cnode_ptr = CreateRecvApplyKernel(graph_ptr, cur_event_id, stream_id);
      (void)cnodes.insert(target, recv_cnode_ptr);
      ++cur_event_id;
    }
    ++it;
  }
  graph_ptr->set_execution_order(cnodes);
  total_event_num_ = cur_event_id;
  MS_LOG(INFO) << "after insert send/recv for hcom parallel, total event nums[" << total_event_num_ << "]";
  MS_LOG(INFO) << "end";
}

void AscendStreamAssign::UpdateEventId(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_LOG(INFO) << "start";
  MS_EXCEPTION_IF_NULL(graph_ptr);
  CNodePtr cur_cnode_ptr = nullptr;
  // key:virutal event id, value:real event id
  std::unordered_map<uint32_t, uint32_t> event_id_map;
  uint32_t event_id;
  auto cnode_ptr_list = graph_ptr->execution_order();
  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    if (AnfAlgo::GetCNodeName(cur_cnode_ptr) == kSendOpName || AnfAlgo::GetCNodeName(cur_cnode_ptr) == kRecvOpName) {
      auto primitive = AnfAlgo::GetCNodePrimitive(cur_cnode_ptr);
      MS_EXCEPTION_IF_NULL(primitive);
      event_id = GetValue<uint32_t>(primitive->GetAttr(kAttrEventId));
      // before stream assign, send/recv event_id assign from kFirstEventId
      if (event_id < kFirstEventId) {
        continue;
      }
      auto it = event_id_map.find(event_id);
      if (it == event_id_map.end()) {
        event_id_map.insert(std::make_pair(event_id, total_event_num_));
        AnfAlgo::SetNodeAttr(kAttrEventId, MakeValue<uint32_t>(total_event_num_), cur_cnode_ptr);
        total_event_num_++;
      } else {
        AnfAlgo::SetNodeAttr(kAttrEventId, MakeValue<uint32_t>(it->second), cur_cnode_ptr);
      }
    }
  }
}

void AscendStreamAssign::GetNeedActiveStreams(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  CNodePtr cur_cnode_ptr = nullptr;
  auto cnode_ptr_list = graph_ptr->execution_order();
  // 1)stream witch kStreamNeedActivedFirst attr should be actived;
  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    auto primitive = AnfAlgo::GetCNodePrimitive(cur_cnode_ptr);
    MS_EXCEPTION_IF_NULL(primitive);
    auto value_ptr = primitive->GetAttr(kStreamNeedActivedFirst);
    if (value_ptr == nullptr) {
      continue;
    }

    auto need_active = GetValue<bool>(value_ptr);
    if (need_active) {
      auto stream_id = AnfAlgo::GetStreamId(cur_cnode_ptr);
      MS_LOG(INFO) << "stream id:" << stream_id << " is need actived at first";
      need_first_active_streams_.push_back(stream_id);
    }
  }

  // 2)first stream should be actived first;
  need_first_active_streams_.emplace_back(first_stream_id_);
  // 3)independent stream should be actived first;
  for (const auto &item : independent_stream_map_) {
    need_first_active_streams_.emplace_back(item.first);
  }
}

CNodePtr AscendStreamAssign::CreateSendApplyKernel(const std::shared_ptr<session::KernelGraph> &graph_ptr,
                                                   uint32_t event_id, uint32_t stream_id) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  auto send_op = std::make_shared<Primitive>(kSendOpName);
  MS_EXCEPTION_IF_NULL(send_op);
  auto send_apply = std::make_shared<ValueNode>(send_op);
  MS_EXCEPTION_IF_NULL(send_apply);
  std::vector<AnfNodePtr> send_input_list = {send_apply};
  CNodePtr send_node_ptr = graph_ptr->NewCNode(send_input_list);
  MS_EXCEPTION_IF_NULL(send_node_ptr);
  kernel::KernelBuildInfo::KernelBuildInfoBuilder selected_kernel_builder;
  selected_kernel_builder.SetKernelType(KernelType::RT_KERNEL);
  AnfAlgo::SetSelectKernelBuildInfo(selected_kernel_builder.Build(), send_node_ptr.get());
  AnfAlgo::SetNodeAttr(kAttrEventId, MakeValue(event_id), send_node_ptr);
  auto abstract_none = std::make_shared<abstract::AbstractNone>();
  MS_EXCEPTION_IF_NULL(abstract_none);
  send_node_ptr->set_abstract(abstract_none);
  AnfAlgo::SetStreamId(stream_id, send_node_ptr.get());
  return send_node_ptr;
}

CNodePtr AscendStreamAssign::CreateRecvApplyKernel(const std::shared_ptr<session::KernelGraph> &graph_ptr,
                                                   uint32_t event_id, uint32_t stream_id) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  auto recv_op = std::make_shared<Primitive>(kRecvOpName);
  MS_EXCEPTION_IF_NULL(recv_op);
  auto recv_apply = std::make_shared<ValueNode>(recv_op);
  MS_EXCEPTION_IF_NULL(recv_apply);
  std::vector<AnfNodePtr> recv_input_list = {recv_apply};
  CNodePtr recv_node_ptr = graph_ptr->NewCNode(recv_input_list);
  MS_EXCEPTION_IF_NULL(recv_node_ptr);
  kernel::KernelBuildInfo::KernelBuildInfoBuilder selected_kernel_builder;
  selected_kernel_builder.SetKernelType(KernelType::RT_KERNEL);
  AnfAlgo::SetSelectKernelBuildInfo(selected_kernel_builder.Build(), recv_node_ptr.get());
  AnfAlgo::SetNodeAttr(kAttrEventId, MakeValue(event_id), recv_node_ptr);
  AnfAlgo::SetStreamId(stream_id, recv_node_ptr.get());
  auto abstract_none = std::make_shared<abstract::AbstractNone>();
  MS_EXCEPTION_IF_NULL(abstract_none);
  recv_node_ptr->set_abstract(abstract_none);
  return recv_node_ptr;
}

vector<CNodePtr>::iterator AscendStreamAssign::FindTargetOp(vector<CNodePtr>::iterator begin,
                                                            vector<CNodePtr>::iterator end, const CNodePtr &node) {
  while (begin != end) {
    auto inputs = (*begin)->inputs();
    for (size_t i = 1; i < inputs.size(); i++) {
      auto input = inputs[i];
      if (opt::IsNopNode(input)) {
        CNodePtr cnode = input->cast<CNodePtr>();
        auto new_inputs = cnode->inputs();
        for (size_t j = 1; j < new_inputs.size(); j++) {
          auto new_real_input = AnfAlgo::VisitKernel(new_inputs[j], 0);
          if (node == new_real_input.first) {
            MS_LOG(INFO) << "Nop node find target op[" << (*begin)->DebugString() << "]";
            return begin;
          }
        }
      } else {
        auto real_input = AnfAlgo::VisitKernel(input, 0);
        if (node == real_input.first) {
          MS_LOG(INFO) << "find target op[" << (*begin)->DebugString() << "]";
          return begin;
        }
      }
    }
    ++begin;
  }
  return end;
}  // namespace ascend

void AscendStreamAssign::InsertSendRecvForIndependent(const shared_ptr<session::KernelGraph> &graph_ptr) {
  MS_LOG(INFO) << "start";
  MS_EXCEPTION_IF_NULL(graph_ptr);
  auto cnode_ptr_list = graph_ptr->execution_order();
  vector<CNodePtr> cnodes = cnode_ptr_list;
  uint32_t cur_event_id = total_event_num_;
  auto it = cnodes.begin();
  while (it != cnodes.end()) {
    MS_EXCEPTION_IF_NULL(*it);
    if (IsIndependentNode(*it)) {
      MS_LOG(INFO) << "deal independent op[" << (*it)->DebugString() << "]";
      CNodePtr send_cnode_ptr = CreateSendApplyKernel(graph_ptr, cur_event_id, AnfAlgo::GetStreamId(*it));
      it = cnodes.insert(it + 1, send_cnode_ptr);

      auto target = FindTargetOp(it, cnodes.end(), *(it - 1));
      if (target == cnodes.end()) {
        MS_LOG(DEBUG) << "independ node[" << (*(it - 1))->fullname_with_scope()
                      << "] can't find target for insert recv op, no insert send/recv";
        it = cnodes.erase(it);
        continue;
      }

      // deal recv op
      uint32_t stream_id = AnfAlgo::GetStreamId(*target);
      CNodePtr recv_cnode_ptr = CreateRecvApplyKernel(graph_ptr, cur_event_id, stream_id);
      (void)cnodes.insert(target, recv_cnode_ptr);
      ++cur_event_id;
    }
    ++it;
  }
  graph_ptr->set_execution_order(cnodes);
  total_event_num_ = cur_event_id;
  MS_LOG(INFO) << "total event nums[" << total_event_num_ << "]";
  MS_LOG(INFO) << "end";
}

bool AscendStreamAssign::IsTaskSink() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->enable_task_sink()) {
    MS_LOG(INFO) << "task sink mode is not enable";
    return false;
  } else {
    MS_LOG(INFO) << "task sink mode is enable";
    return true;
  }
}

void AscendStreamAssign::GetWaitStreams(vector<uint32_t> *wait_active_stream_list) {
  if (total_common_stream_num_ == 0) {
    MS_LOG(INFO) << "total_common_stream_num is zero";
    return;
  }

  // common stream:active first common stream
  for (uint32_t i = 0; i < total_common_stream_num_; i++) {
    auto it = std::find(need_first_active_streams_.begin(), need_first_active_streams_.end(), i);
    if (it == need_first_active_streams_.end()) {
      MS_LOG(INFO) << "wait common stream id = " << i;
      (*wait_active_stream_list).push_back(i);
    }
  }
}

uint32_t AscendStreamAssign::GetTotalStreamNum() const { return total_common_stream_num_ + total_independ_stream_num_; }

bool AscendStreamAssign::IsHcom(const CNodePtr &apply_kernel) {
  MS_EXCEPTION_IF_NULL(apply_kernel);
  return AnfAlgo::GetKernelType(apply_kernel) == HCCL_KERNEL;
}

bool AscendStreamAssign::IsFusionHcom(const CNodePtr &cur_cnode_ptr) {
  MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
  bool is_hcom = IsHcom(cur_cnode_ptr);
  if (!is_hcom) {
    MS_LOG(EXCEPTION) << "current cnode is not hcom node";
  }
  auto primitive = AnfAlgo::GetCNodePrimitive(cur_cnode_ptr);
  MS_EXCEPTION_IF_NULL(primitive);
  int fusion = GetValue<int>(primitive->GetAttr(kAttrFusion));
  if (fusion == 0) {
    return false;
  }

  return true;
}

void AscendStreamAssign::GetHcomStreams(std::vector<uint32_t> *streams) {
  for (const auto &stream : hcom_stream_list_) {
    (*streams).emplace_back(stream);
  }
}

void AscendStreamAssign::Reset() {
  last_fusion_allreduce_key_ = nullptr;
  first_stream_id_ = kInvalidStreamId;
  cur_independent_id_ = kIndependFirstStreamId;
  total_common_stream_num_ = 0;
  total_independ_stream_num_ = 0;
  total_event_num_ = 0;

  independent_stream_map_.clear();
  processed_streams_.clear();
  hcom_stream_list_.clear();
  need_first_active_streams_.clear();
  inner_parallel_streams_.clear();
}

void AscendStreamAssign::PrintGraphExeOrders(const shared_ptr<mindspore::session::KernelGraph> &graph_ptr) {
  MS_EXCEPTION_IF_NULL(graph_ptr);
  auto cnode_ptr_list = graph_ptr->execution_order();
  for (size_t i = 0; i < cnode_ptr_list.size(); ++i) {
    CNodePtr cur_cnode_ptr = cnode_ptr_list[i];
    MS_EXCEPTION_IF_NULL(cur_cnode_ptr);
    if (AnfAlgo::GetCNodeName(cur_cnode_ptr) == kSendOpName || AnfAlgo::GetCNodeName(cur_cnode_ptr) == kRecvOpName) {
      auto primitive = AnfAlgo::GetCNodePrimitive(cur_cnode_ptr);
      MS_LOG(INFO) << "node name[" << AnfAlgo::GetCNodeName(cur_cnode_ptr) << "], logic id["
                   << AnfAlgo::GetStreamDistinctionLabel(cur_cnode_ptr.get()) << "], stream id["
                   << AnfAlgo::GetStreamId(cur_cnode_ptr) << "], event_id["
                   << GetValue<uint32_t>(primitive->GetAttr(kAttrEventId)) << "]";
    } else {
      MS_LOG(INFO) << "node name[" << cur_cnode_ptr->fullname_with_scope() << "], logic id["
                   << AnfAlgo::GetStreamDistinctionLabel(cur_cnode_ptr.get()) << "], stream id["
                   << AnfAlgo::GetStreamId(cur_cnode_ptr) << "]";
    }
  }
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
