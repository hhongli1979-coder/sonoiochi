
/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PRE_ACTIVATE_PASS_FUSE_GRAPH_UTIL_H_
#define MINDSPORE_CCSRC_PRE_ACTIVATE_PASS_FUSE_GRAPH_UTIL_H_

#include <set>
#include <string>
#include <vector>
#include <list>
#include <unordered_map>
#include <memory>
#include "backend/optimizer/common/optimizer.h"
#include "backend/session/kernel_graph.h"
#include "backend/kernel_compiler/kernel.h"

namespace mindspore {
namespace opt {
enum FusePhase { kFusePhaseBeforeKernelSelect = 0, kFusePhaseAfterKernelSelect };

const int MAX_FUSE_OP_MUM = 16;

const std::unordered_map<std::string, kernel::FusionType> fusion_type_maps = {
  {"CONVLUTION", kernel::FusionType::CONVLUTION}, {"ELEMWISE", kernel::FusionType::ELEMWISE},
  {"COMMREDUCE", kernel::FusionType::COMMREDUCE}, {"SEGMENT", kernel::FusionType::SEGMENT},
  {"DYNAMIC", kernel::FusionType::DYNAMIC},       {"OPAQUE", kernel::FusionType::OPAQUE},
};

kernel::FusionType GetFusionType(const std::string &pattern);

class FuseGraphKernelInfo {
 public:
  FuseGraphKernelInfo() = default;
  ~FuseGraphKernelInfo() = default;
  void Init(const CNodePtr &fuse_cnode);
  kernel::FusionType GetGraphKernelFusionType() const { return fusion_type_; }
  void SetCalStepNum(int cal_step_num) { cal_step_num_ = cal_step_num; }
  int GetCalStepNum() const { return cal_step_num_; }
  void SetGraphKernelName(std::string kernel_name) { graph_kernel_name_ = kernel_name; }
  std::string GetGraphKernelName() const { return graph_kernel_name_; }
  void InsertFuseNode(const CNodePtr &node, bool is_forward = true);
  const std::list<CNodePtr> &GetFuseNodes() const { return fuse_nodes_; }

 private:
  void InitWithGraphKernelNode(const FuncGraphPtr &fg);

 private:
  kernel::FusionType fusion_type_ = kernel::FusionType::OPAQUE;
  int cal_step_num_ = 0;
  std::string graph_kernel_name_ = "";
  CNodePtr fuse_node_ = nullptr;
  std::list<CNodePtr> fuse_nodes_;
};

class FuseBase {
 public:
  FuseBase(std::shared_ptr<session::KernelGraph> kernel_graph, FusePhase fuse_phase)
      : fuse_phase_(fuse_phase),
        kernel_graph_(kernel_graph),
        fuse_cnode_(nullptr),
        mng_(nullptr),
        graph_kernel_info_(nullptr) {}
  ~FuseBase() {
    if (graph_kernel_info_ != nullptr) {
      delete graph_kernel_info_;
    }
  }
  void Fuse();

 protected:
  virtual void Init() = 0;
  // check forward node will be fused
  virtual bool IsForwardFused(const AnfNodePtr &node) = 0;
  // check forward node will be fused
  virtual bool IsBackwardFused(const AnfNodePtr &node) = 0;
  virtual std::vector<CNodePtr> GetToDoList() { return kernel_graph_->execution_order(); }
  virtual void FuseNodes(const std::vector<AnfNodePtr> &fuse_nodes) = 0;
  virtual std::vector<AnfNodePtr> FindFuseCNodes(const CNodePtr &cnode);
  AnfNodePtr CreateNewFuseCNode(const std::shared_ptr<session::KernelGraph> &kernel_graph, const FuncGraphPtr &fg,
                                const AnfNodePtrList &inputs, const AnfNodePtrList &outputs, KernelType kernel_type);
  void ReplaceNewFuseCNode(const std::shared_ptr<session::KernelGraph> &kernel_graph, const AnfNodePtr &new_fuse_cnode,
                           const AnfNodePtrList &outputs);
  bool IsMakeTupleOut(const AnfNodePtr &out, AnfNodePtrList *real_outs);

 private:
  IncludeType IncludeFusedNodeForward(const AnfNodePtr &node);
  IncludeType IncludeFusedNodeBackward(const AnfNodePtr &node);
  void TopoSortForNodeList(std::vector<AnfNodePtr> *lst);
  bool CheckCircle(const std::set<AnfNodePtr> &fused_op_set, const AnfNodePtr &check_node,
                   std::set<AnfNodePtr> *cached_unconnected_set);
  std::vector<AnfNodePtr> RemoveCircle(const std::vector<AnfNodePtr> &fused_op, bool is_backward = true);
  AbstractBasePtr GetOutputAbstract(const AnfNodePtr &node, size_t output_idx);

 protected:
  FusePhase fuse_phase_;
  std::shared_ptr<session::KernelGraph> kernel_graph_;
  CNodePtr fuse_cnode_;  // fuse the forward and backword from fuse_cnode
  FuncGraphManagerPtr mng_;
  FuseGraphKernelInfo *graph_kernel_info_;  // the current fused kernel info
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PRE_ACTIVATE_PASS_FUSE_GRAPH_UTIL_H_
