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

class ARTensor {
 public:
  ARTensor(size_t source_node_id, size_t original_size)
      : source_node_id_(source_node_id), original_size_(original_size) {}
  ARTensor(const ARTensor &) = delete;
  ARTensor &operator=(const ARTensor &) = delete;
  ~ARTensor() = default;
  std::pair <size_t, size_t> lifetime_;
  std::set<size_t> destination_nodes_;
  size_t source_node_id_{0};
  size_t original_size_{0};
};
using ARTensorPtr = std::shared_ptr<ARTensor>;

class ARNode {
 public:
  ARNode(CNodePtr origin_cnode, size_t origin_id, std::string fullname)
      : origin_cnode_(origin_cnode), origin_id_(origin_id), fullname_(fullname) {}
  ARNode(const ARNode &) = delete;
  ARNode &operator=(const ARNode &) = delete;
  ~ARNode() = default;
  CNodePtr origin_cnode_;
  size_t origin_id_;
  std::string fullname_;
  std::vector<ARTensorPtr> input_tensors_;
  std::vector<ARTensorPtr> output_tensors_;
  std::set<size_t> input_node_id_;
  std::set<size_t> output_node_id_;
  bool fix_{false};
  bool comm_{false};
  bool grad_{false};
  bool ignore_{false};
};
using ARNodePtr = std::shared_ptr<ARNode>;

class AutoRecompute {
 public:
  void Run(const FuncGraphPtr &graph);
  // void set_dynamic_size(size_t value) {
  //   dynamic_size_ = value;
  // }
  // const size_t dynamic_size() const{
  //   return dynamic_size_;
  // }
  //
  // void set_last_grad(size_t value) {
  //   last_grad_ = value;
  // }
  // const size_t last_grad() const{
  //   return last_grad;
  // }
 private:
  void CalStaticMemSize(const FuncGraphPtr &graph);
  void InitBasicInfo(const FuncGraphManagerPtr &mng, const std::vector<CNodePtr> &cnodes);
  common::KernelWithIndex GetVisitKernelWithReturnType(const AnfNodePtr &ori_node, size_t ori_index);
  // size_t GetMicroSize(const FuncGraphPtr &graph);
  size_t GetPeakNum(const FuncGraphPtr &graph);
  void DoRecompute1();
  void DoRecompute2(const FuncGraphPtr &graph);
  size_t GetPeak(std::set<size_t> &mark_set, std::set<size_t> &ckpt_set, size_t position);
  bool FindNextNode(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline, size_t &choose);
  size_t GetCkptSize(const std::set<size_t> &ckpt_set);
  size_t GetCkptSize(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline);
  void InitNodeDependency();
  bool HandleCurrentPeak(std::set<size_t> &ckpt_set, std::set<size_t> &mark_set, size_t bdline);
  void GetPeakInfo(std::set<size_t> &mark_set, std::set<size_t> &ckpt_set, std::pair<size_t, size_t> &peak);
  size_t dynamic_size_ = 0;
  size_t last_grad_ = 0;
  std::vector<ARNodePtr> arnode_list_;
  mindspore::HashMap<void *, std::vector<ARNodePtr>> nodes_map_;
};

}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_AUTO_RECOMPUTE_H_