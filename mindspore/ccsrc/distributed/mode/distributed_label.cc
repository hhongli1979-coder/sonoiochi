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

#include <string>
#include <memory>
#include <unordered_map>
#include "include/backend/distributed/mode/distributed_label.h"

namespace mindspore {
namespace distributed {
const std::string &DistLabel::role() const { return ms_role_; }

bool RankLabel::IsRootLabel() { return rank_id_ == IntToUint(0); }

uint32_t RankLabel::AssignedProcNum() {
  // For rank label, it's only assigned with 1 process.
  return IntToUint(1);
}

bool RankLabel::WeakEqual(const DistLabelPtr &l) {
  MS_EXCEPTION_IF_NULL(l);
  if (ms_role_ != l->role()) {
    return false;
  }
  RankLabelPtr rank_label_ptr = std::dynamic_pointer_cast<RankLabel>(l);
  if (rank_label_ptr != nullptr) {
    uint32_t rank_id = rank_label_ptr->rank_id();
    return rank_id == rank_id_;
  }

  RankListLabelPtr rank_list_label_ptr = std::dynamic_pointer_cast<RankListLabel>(l);
  if (rank_list_label_ptr != nullptr) {
    RankList rank_list = rank_list_label_ptr->rank_list();
    if (rank_id_ >= *rank_list.begin() && rank_id_ <= *rank_list.rbegin()) {
      return true;
    } else {
      return false;
    }
  }
  return false;
}

std::string RankLabel::ToString() {
  if (str_.empty()) {
    str_ = ms_role_ + "_" + std::to_string(rank_id_);
  }
  return str_;
}

const uint32_t &RankLabel::rank_id() const { return rank_id_; }

bool RankListLabel::IsRootLabel() {
  return std::find(rank_list_.begin(), rank_list_.end(), IntToUint(0)) != rank_list_.end();
}

uint32_t RankListLabel::AssignedProcNum() {
  uint32_t start_rank = *(rank_list_.begin());
  uint32_t end_rank = *(rank_list_.rbegin());
  return end_rank - start_rank + IntToUint(1);
}

bool RankListLabel::WeakEqual(const DistLabelPtr &l) {
  MS_EXCEPTION_IF_NULL(l);
  if (ms_role_ != l->role()) {
    return false;
  }
  RankLabelPtr rank_label_ptr = std::dynamic_pointer_cast<RankLabel>(l);
  if (rank_label_ptr != nullptr) {
    uint32_t rank_id = rank_label_ptr->rank_id();
    if (rank_id >= *rank_list_.begin() && rank_id <= *rank_list_.rbegin()) {
      return true;
    } else {
      return false;
    }
  }

  RankListLabelPtr rank_list_label_ptr = std::dynamic_pointer_cast<RankListLabel>(l);
  if (rank_list_label_ptr != nullptr) {
    RankList rank_list = rank_list_label_ptr->rank_list();
    return rank_list == rank_list_;
  }
  return false;
}

std::string RankListLabel::ToString() {
  if (str_.empty()) {
    std::string rank_list_str = "";
    for (const uint32_t &rank : rank_list_) {
      rank_list_str += "_" + std::to_string(rank);
    }
    str_ = ms_role_ + rank_list_str;
  }
  return str_;
}

const RankList &RankListLabel::rank_list() const { return rank_list_; }

std::shared_ptr<LabelFactory> LabelFactory::instance() {
  if (instance_ == nullptr) {
    instance_.reset(new (std::nothrow) LabelFactory());
    MS_EXCEPTION_IF_NULL(instance_);
  }
  return instance_;
}

DistLabelPtr LabelFactory::ParseDistLabel(const AnfNodePtr &node, bool use_rank_label, bool use_rank_list_label) {
  if (use_rank_list_label) {
    MS_LOG(DEBUG) << "Setting node with rank list label is not supported for now.";
    return nullptr;
  }

  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    MS_LOG(EXCEPTION) << "Only cnode has distributed label.";
  }
  CNodePtr cnode = node->cast<CNodePtr>();

  DistLabelPtr label = nullptr;
  if (use_rank_label) {
    uint32_t rank_id;
    std::string ms_role;
    if (common::AnfAlgo::IsCallNode(node)) {
      // Get attributes from cnode's attrs of this call node.
      if (cnode->HasAttr(kOpLabelRankId) && cnode->HasAttr(kOpLabelRole)) {
        rank_id = GetValue<uint32_t>(cnode->GetAttr(kOpLabelRankId));
        ms_role = GetValue<std::string>(cnode->GetAttr(kOpLabelRole));
        label = std::make_shared<RankLabel>(rank_id, ms_role);
      }
    } else {
      // If this is normal cnode with primitive, get attributes from primitive.
      if (common::AnfAlgo::HasNodeAttr(kOpLabelRankId, cnode) && common::AnfAlgo::HasNodeAttr(kOpLabelRole, cnode)) {
        rank_id = common::AnfAlgo::GetNodeAttr<uint32_t>(cnode, kOpLabelRankId);
        ms_role = common::AnfAlgo::GetNodeAttr<std::string>(cnode, kOpLabelRole);
        label = std::make_shared<RankLabel>(rank_id, ms_role);
      }
    }
  }
  return label;
}

DistLabelPtr LabelFactory::ParseDistLabel(const FuncGraphPtr &fg, bool use_rank_label, bool use_rank_list_label) {
  if (use_rank_label) {
    MS_LOG(DEBUG) << "Setting func_graph with rank label is not supported for now.";
    return nullptr;
  }

  MS_EXCEPTION_IF_NULL(fg);
  DistLabelPtr label = nullptr;
  if (use_rank_list_label) {
    if (fg->get_attr(kAttrRankList) != nullptr) {
      RankList rank_list = GetValue<RankList>(fg->get_attr(kAttrRankList));
      std::string ms_role = kEnvRoleOfWorker;
      label = std::make_shared<RankListLabel>(rank_list, ms_role);
    }
  }
  return label;
}

DistLabelPtr LabelFactory::GenerateDefaultLabel(const FuncGraphSet &fgs, bool use_rank_label,
                                                bool use_rank_list_label) {
  // Only one of use_rank_label or use_rank_list_label is true, which should be assured by caller.
  DistLabelPtr default_label = nullptr;
  // If using rank label, set default to rank 0.
  if (use_rank_label) {
    default_label = std::make_shared<RankLabel>(IntToUint(0));
    return default_label;
  }

  // If using use_rank_list_label, user must set label with root rank(rank 0), because we can't create a rank list label
  // without further information.
  if (use_rank_list_label) {
    for (const FuncGraphPtr &fg : fgs) {
      MS_EXCEPTION_IF_NULL(fg);
      DistLabelPtr label = ParseDistLabel(fg, use_rank_label, use_rank_list_label);
      if (label != nullptr && label->IsRootLabel()) {
        // Each label's value must be mutually exclusive.
        // For example, rank 0 can't be in different labels.
        if (default_label != nullptr && default_label->ToString() != label->ToString()) {
          MS_LOG(EXCEPTION) << "Graphs have different labels with root rank, which is not supported: "
                            << default_label->ToString() << " and " << label->ToString();
        }
        default_label = label;
      }
    }
    // Throw exception if no label with root rank is found.
    if (default_label == nullptr) {
      MS_LOG(EXCEPTION) << "There's no user-setting label with rook rank.";
    }
  }
  return default_label;
}

bool LabelFactory::IsSameLabel(const DistLabelPtr &label1, const DistLabelPtr &label2) {
  if (label1->ToString() == label2->ToString()) {
    return true;
  }
  return label1->WeakEqual(label2);
}
}  // namespace distributed
}  // namespace mindspore
