/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_GRAPH_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_GRAPH_H_

#include <functional>
#include <memory>
#include <string>
#include <map>
#include <vector>

#include "backend/common/session/kernel_graph.h"

// #include "plugin/device/ascend/optimizer/ffts_plus/modify/op_cut/op_cut.h"

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"

namespace mindspore::opt::pgm {

using BlockId = size_t;
using PreOptNodeId = uint32_t;
using ThreadId = uint64_t;
using InputGraphId = size_t;
using InputGraph = session::KernelGraph;
struct CutPlan {};  // TODO(samuelbt) to remove when we can import op_cut.h

struct CoreTypeInfo {
  CoreType core_type;
  std::string name;
};

struct Block {
  BlockId id_;
  std::vector<size_t> family;
  CoreType type_;
  Time weight_;
};

class Thread {
 public:
  Thread(const std::string &node_name, PreOptNodeId node_id, size_t thread_idx) {
    this->id_ = {0};
    this->ids_.node_id = node_id;
    this->ids_.thread_idx = uint32_t(thread_idx);
    this->name_ = node_name + "_" + std::to_string(this->id_);
  }
  // TODO(samuelbt) constructor with handling the parents and children

  ThreadId GetId() const { return this->id_; }
  uint32_t GetThreadIdx() const { return this->ids_.thread_idx; }
  PreOptNodeId GetPonId() const { return this->ids_.node_id; }
  size_t GetNumParents() const { return this->parents_.size(); }
  const std::string &GetName() const { return this->name_; }
  const std::vector<std::shared_ptr<Thread>> &GetChildren() const { return this->children_; }
  const std::vector<Block> &GetBlocks() const { return this->blocks_; }

  void SetId(ThreadId id) { this->id_ = id; }
  void AddParent(const std::shared_ptr<Thread> &parent) { this->parents_.push_back(parent); }
  void AddChild(const std::shared_ptr<Thread> &child) { this->children_.push_back(child); }
  void AddBlock(Block block) { this->blocks_.push_back(block); }

 private:
  struct ThreadIds {
    uint32_t thread_idx;
    uint32_t node_id;
  };

  union {
    ThreadIds ids_;
    ThreadId id_;
  };
  std::string name_;
  std::vector<Tensor> inp_slices_;
  std::vector<Tensor> out_slices_;

  std::vector<std::weak_ptr<Thread>> parents_;
  std::vector<std::shared_ptr<Thread>> children_;
  // size_t num_parents_;
  std::vector<Block> blocks_;
};

// The node of the PreOptGraph
class PreOptNode {
 public:
  PreOptNode() = default;
  PreOptNode(PreOptNodeId id, CoreTypeInfo core_type_info, std::string name, const std::vector<Tensor> &inputs,
             const std::vector<Tensor> &outputs, std::vector<std::shared_ptr<PreOptNode>> parents,
             std::vector<std::weak_ptr<PreOptNode>> children, const CutPlan &cut_plan);

  PreOptNodeId GetId() const { return this->id_; }
  CoreTypeInfo GetCoreTypeInfo() const { return this->core_type_info_; }
  const std::string &GetName() const { return this->name_; }

  const std::vector<std::weak_ptr<PreOptNode>> &Children() const { return this->children_; }

  CutPlan GetCutPlan() const;
  int32_t GetPeakMem() const;
  int32_t GetPeakMemThreadWindow(int32_t windows_size, int32_t thread_size) const;
  int32_t GetPeakMemThreadWindowBudget(int32_t windows_size, int32_t thread_size) const;
  int32_t GetMaxThreadDim() const;
  size_t GetContextNum() const;
  bool IsBatchReduce() const;
  void AddChild(std::weak_ptr<PreOptNode> &&child);
  bool IsValidThreadWindow(int32_t windows_size,
                           int32_t thread_size) const;  // TODO(samuelbt) here ? NodeSliceInfo possibility

  const std::vector<Tensor> &GetInputs() const;
  const std::vector<Tensor> &GetOutputs() const;

  const std::vector<std::shared_ptr<PreOptNode>> &GetParents() const;
  const std::vector<std::weak_ptr<PreOptNode>> &GetChildren() const;

 private:
  PreOptNodeId id_;  // Mindspore Id
  std::string name_;
  CoreTypeInfo core_type_info_;

  std::vector<Tensor> inputs_;
  std::vector<Tensor> outputs_;

  std::vector<std::shared_ptr<PreOptNode>> parents_;
  std::vector<std::weak_ptr<PreOptNode>> children_;

  CutPlan cut_plan_;
};

class PreOptGraph {
 public:
  // Takes a KernelGraph and Transforms it to PreOptGraph
  explicit PreOptGraph(const InputGraph &);

  const std::vector<std::shared_ptr<PreOptNode>> &GetNodes() const { return this->pre_opt_nodes_; }
  InputGraphId GetId() const { return this->id_; }
  size_t GetNumNodes() const { return this->pre_opt_nodes_.size(); }
  size_t GetNumThreads() const {
    assert(this->threads_.has_value());
    return this->threads_.value().size();
  }

  const PreOptNode &GetNode(PreOptNodeId pre_opt_node_id) const;
  const Thread &GetThread(ThreadId thread_id) const;
  const Thread &GetThread(uint32_t thread_idx) const;

  void TopologicalSorting(std::function<void()> sorting_algorithm);

  // Will populate the threads_ variable member by applying the cut in the pre opt nodes
  void ApplyPolicy(Policy policy);

 private:
  InputGraphId id_;
  std::map<ThreadId, size_t> threads_ids_;
  std::optional<std::vector<Thread>> threads_;  // populated after policy is applied
  std::map<PreOptNodeId, size_t> nodes_ids_;
  std::vector<std::shared_ptr<PreOptNode>> pre_opt_nodes_;
};

}  // namespace mindspore::opt::pgm
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_GRAPH_H_
