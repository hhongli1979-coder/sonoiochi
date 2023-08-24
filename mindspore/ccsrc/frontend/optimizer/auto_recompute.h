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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_AUTO_RECOMPUTE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_AUTO_RECOMPUTE_H_

#include "ir/anf.h"
#include "ir/func_graph.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
struct SubGraph {
  std::set<size_t> node_ids;
  size_t first_target;
};
struct CandidateInfo {
  size_t id;
  size_t first_target;
  size_t size;
};

class ARTensor {
 public:
  ARTensor(size_t source_node_id, size_t original_size)
      : source_node_id_(source_node_id), original_size_(original_size) {}
  ARTensor(const ARTensor &) = delete;
  ARTensor &operator=(const ARTensor &) = delete;
  ~ARTensor() = default;
  std::pair<size_t, size_t> lifetime_;
  std::set<size_t> destination_nodes_;
  size_t source_node_id_{0};
  size_t original_size_{0};
};
using ARTensorPtr = std::shared_ptr<ARTensor>;

class ARNode {
 public:
  ARNode(CNodePtr origin_cnode, size_t id, std::string full_name)
      : origin_cnode_(origin_cnode), id_(id), scope_full_name_(full_name) {}
  ARNode(const ARNode &) = delete;
  ARNode &operator=(const ARNode &) = delete;
  ~ARNode() = default;
  CNodePtr origin_cnode_;
  size_t id_;
  std::string scope_full_name_;
  bool fix_{false};
  bool comm_{false};
  bool grad_{false};
  std::set<size_t> input_node_id_;
  std::set<size_t> output_node_id_;
  std::vector<ARTensorPtr> input_tensors_;
  std::vector<ARTensorPtr> output_tensors_;
};
using ARNodePtr = std::shared_ptr<ARNode>;

class AutoRecompute {
 private:
  void InitBasicInfo(const FuncGraphManagerPtr &mng, const std::vector<CNodePtr> &cnodes);
  common::KernelWithIndex GetVisitKernelWithReturnType(const AnfNodePtr &ori_node, size_t ori_index);
  void InitNodeDependency();
  bool FindNextNode(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline, size_t &choose);
  void InitCkptSet(std::set<size_t> &ckpt_set);
  size_t GetCkptSize(const std::set<size_t> &ckpt_set);
  void DoRecompute();
  void DoRecompute1();
  void CalStaticMemSize(const FuncGraphPtr &graph);
  bool HandleCurrentPeak(std::set<size_t> &ckpt_set, std::set<size_t> &mark_set, size_t bdline);
  size_t GetCkptSize(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline);
  void GetPeakInfo(std::set<size_t> &mark_set, std::set<size_t> &ckpt_set, std::pair<size_t, size_t> &peak);
  void GetAllSubGraphs(const std::set<size_t> &mark_set, std::vector<std::set<size_t>> &sub_graphs);

 public:
  void Run(const FuncGraphPtr &graph);

 private:
  size_t expect_reduce_ = 0;
  size_t target_ = 0;
  size_t last_grad_ = 0;
  std::vector<ARNodePtr> node_list_;
  std::vector<ARTensorPtr> tensor_list_;
  mindspore::HashMap<void *, std::vector<ARNodePtr>> nodes_map_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_AUTO_RECOMPUTE_H_
