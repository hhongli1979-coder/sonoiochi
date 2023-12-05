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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_LABEL_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_LABEL_H_

#include <string>
#include <memory>
#include <unordered_map>
#include "ir/func_graph.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/distributed/constants.h"

namespace mindspore {
namespace distributed {
// For 'AnfNode'(Primitive) and 'FuncGraph'(Cell), they could be marked with 'distributed labels' set by python API
// 'place' by user. DistLabel describes on which processes this 'AnfNode' or 'FuncGraph' is executed. Distributed graph
// partitioner splits DAG according to this label.
class DistLabel {
 public:
  explicit DistLabel(const std::string &role) : ms_role_(role), str_("") {}
  virtual ~DistLabel() = default;

  // Whether this label contains root rank(rank 0), which will be set to nodes or graphs that has no user-set labels.
  virtual bool IsRootLabel() = 0;

  // Returns how many processes this label is assigned to.
  virtual uint32_t AssignedProcNum() = 0;

  // Return wheather this label could be considered the same as the given label.
  virtual bool WeakEqual(const std::shared_ptr<DistLabel> &l) = 0;

  virtual std::string ToString() = 0;

  const std::string &role() const;

 protected:
  std::string ms_role_;
  // Store the serialized string.
  std::string str_;
};
using DistLabelPtr = std::shared_ptr<DistLabel>;

// We abstract RankLabel to denote distributed label constructed by one rank id. This means 'AnfNode' or 'FuncGraph' is
// executed on process with this rank id.
class RankLabel : public DistLabel {
 public:
  explicit RankLabel(uint32_t rank_id, const std::string &role = kEnvRoleOfWorker)
      : DistLabel(role), rank_id_(rank_id) {}
  ~RankLabel() override = default;

  bool IsRootLabel() override;
  uint32_t AssignedProcNum() override;
  bool WeakEqual(const DistLabelPtr &l) override;
  std::string ToString() override;

  const uint32_t &rank_id() const;

 private:
  uint32_t rank_id_;
};

// In MPMD execution mode, one 'FuncGraph' will be assigned to multiple processes(with model parallel), so we abstract
// RankListLabel for this case. RankListLabel denotes distributed label constructed by a rank list representing multiple
// processes.
class RankListLabel : public DistLabel {
 public:
  explicit RankListLabel(const RankList &rank_list, const std::string &role = kEnvRoleOfWorker)
      : DistLabel(role), rank_list_(rank_list) {}
  ~RankListLabel() override = default;

  bool IsRootLabel() override;
  uint32_t AssignedProcNum() override;
  bool WeakEqual(const DistLabelPtr &l) override;
  std::string ToString() override;

  const RankList &rank_list() const;

 private:
  RankList rank_list_;
};

using RankLabelPtr = std::shared_ptr<RankLabel>;
using RankListLabelPtr = std::shared_ptr<RankListLabel>;

// Maps of node/graph to distributed label. After dyeing graph, 'GraphPartitionLabels' should be generated.
using GraphLabels = std::unordered_map<FuncGraphPtr, DistLabelPtr>;
using NodeLabels = std::unordered_map<AnfNodePtr, DistLabelPtr>;
struct GraphPartitionLabels {
  GraphLabels g_labels_;
  NodeLabels n_labels_;
};

// Distributed label factory that is responsible for creating labels according to node/graph's attributes, generating
// this process's default label, etc.
class LabelFactory {
 public:
  static std::shared_ptr<LabelFactory> instance();
  ~LabelFactory() = default;

  // Parse distributed labels for AnfNode/FuncGraph according to user setting.
  // That is to say, if user does not call python API 'place', these two methods return nullptr.
  DistLabelPtr ParseDistLabel(const AnfNodePtr &node, bool use_rank_label, bool use_rank_list_label);
  DistLabelPtr ParseDistLabel(const FuncGraphPtr &fg, bool use_rank_label, bool use_rank_list_label);

  // Generate default label for the nodes/graphs that is not labeled by python API 'place'.
  DistLabelPtr GenerateDefaultLabel(const FuncGraphSet &fgs, bool use_rank_label, bool use_rank_list_label);

  // Judge whether two labels represent same processes.
  bool IsSameLabel(const DistLabelPtr &label1, const DistLabelPtr &label2);

 private:
  LabelFactory() = default;
  DISABLE_COPY_AND_ASSIGN(LabelFactory)

  inline static std::shared_ptr<LabelFactory> instance_{nullptr};
};
}  // namespace distributed
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DISTRIBUTED_LABEL_H_
