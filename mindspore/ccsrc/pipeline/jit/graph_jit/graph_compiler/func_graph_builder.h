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

#ifndef MINDSPORE_JIT_GRAPH_FUNC_GRAPH_BUILDER_H_
#define MINDSPORE_JIT_GRAPH_FUNC_GRAPH_BUILDER_H_

#include "ir/func_graph.h"
#include "pipeline/jit/graph_jit/graph_compiler/ir/ir_mutator.h"

namespace mindspore {
namespace jit {
namespace graph {
namespace py = pybind11;

class MindNode : public ir::Node {
 public:
  explicit MindNode(const AnfNodePtr &node) : Node(ir::kKindIntrinsic), node_(node) {}

  // Destructor.
  virtual ~MindNode() override = default;
  JIT_DECLARE_PARENT(MindNode, Node);

  const AnfNodePtr &GetNode() const { return node_; }

  /**
   * \brief Get the description of this Mind Node.
   * \return The description.
   */
  virtual std::string ToString() const override { return node_->DebugString(); }

 private:
  AnfNodePtr node_;
};

using MindNodePtr = std::shared_ptr<MindNode>;

// FuncGraphBuilder to convert ir graph to function graph
class FuncGraphBuilder : public ir::IRMutator {
 public:
  explicit FuncGraphBuilder(const ir::FunctionNodePtr &func)
      : func_(func), func_graph_(std::make_shared<FuncGraph>()) {}
  virtual ~FuncGraphBuilder() = default;
  static FuncGraphPtr BuildFuncGraph(const ir::FunctionNodePtr &func, const py::tuple &args, const py::dict &kwargs);
  FuncGraphPtr Build(const py::tuple &args, const py::dict &kwargs);

  FuncGraphManagerPtr GetFuncGraphManager() const { return func_graph_mgr_; }
  void SetFuncGraphManager(const FuncGraphManagerPtr &manger) { func_graph_mgr_ = manger; }

  // overloadable Mutate function.
  virtual ir::NodePtr Mutate_(const ir::ParameterPtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::FunctionNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::ValuePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::BinaryOperationPtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::NegativeNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::NotNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::InvertNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::ReturnNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::CastNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::FormatNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::AddNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::SubNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::MulNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::DivNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::BitwiseNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::IsNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::ContainsNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::StoreNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::CompareNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::LoadNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::BuildNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::CallNodePtr &node) override;
  virtual ir::NodePtr Mutate_(const ir::UpdateNodePtr &node) override;

 private:
  CNodePtr MergeList(const AnfNodePtrList &elements);
  CNodePtr ConvertValueDictionaryToCNode(const AnfNodePtr &node);
  CNodePtr MergeDict(AnfNodePtrList &elements);

  const ir::FunctionNodePtr func_;
  py::tuple args_;
  py::dict kwargs_;
  FuncGraphPtr func_graph_;
  FuncGraphManagerPtr func_graph_mgr_;
  bool enable_tuple_broaden_;

  // Store variable's name, variable's node.
  std::map<std::string, AnfNodePtr> assigned_vars_;
};

using FuncGraphBuilderPtr = std::shared_ptr<FuncGraphBuilder>;
}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif  // MINDSPORE_JIT_GRAPH_FUNC_GRAPH_BUILDER_H_
