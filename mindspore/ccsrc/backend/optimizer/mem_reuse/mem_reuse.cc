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

#include "backend/optimizer/mem_reuse/mem_reuse.h"
#include <algorithm>
#include <memory>
#include <utility>
#include "utils/context/graph_kernel_flags.h"
#include "backend/optimizer/mem_reuse/mem_reuse_checker.h"
#include "backend/optimizer/common/helper.h"

namespace mindspore {
namespace memreuse {
bool MemReuseUtil::InitDynamicOutputKernelRef() {
  int index = util_index_;
  auto kernel_cnodes = graph_->execution_order();
  if (kernel_cnodes.empty()) {
    return true;
  }
  for (auto &kernel_cnode : kernel_cnodes) {
#ifdef MEM_REUSE_DEBUG
    MemReuseChecker::GetInstance().CheckSignalOps(kernel_cnode);
#endif
    if (kernel_cnode == nullptr) {
      return false;
    }
    auto kernel_mod = AnfAlgo::GetKernelMod(kernel_cnode);
    if (kernel_mod == nullptr) {
      return false;
    }
    auto key = kernel_cnode.get();
    // for every apply_kernel to set new output
    auto iter = kernel_output_refs_.find(key);
    if (iter == kernel_output_refs_.end()) {
      auto output_sizes = kernel_mod->GetOutputSizeList();
      KernelRefCountPtrList kernel_refs;
      bool is_comm_op = AnfAlgo::IsCommunicationOp(kernel_cnode);
      size_t output_index = 0;
      for (auto size : output_sizes) {
        total_dy_size_ += size;
        // do not MallocDynamicMem just record this
        KernelRefCountPtr kernel_ref = std::make_shared<KernelRefCount>();
        index++;
        auto curr_stream_id = AnfAlgo::GetStreamId(kernel_cnode);
        kernel_ref->stream_id_ = curr_stream_id;
        kernel_ref->SetKernelRefCountInfo(index, size, kDynamicRefCount);
        if (is_comm_op) {
          kernel_ref->type_ = kCommReuse;
        } else {
          session::AnfWithOutIndex out_pair(kernel_cnode, output_index);
          if (graph_->IsInRefOutputMap(out_pair)) {
            kernel_ref->type_ = kRefNodeOutput;
            auto origin_pair = graph_->GetRefCorrespondOutput(out_pair);
            MS_EXCEPTION_IF_NULL(origin_pair.first);
            MS_LOG(INFO) << "REF origin op is " << origin_pair.first->fullname_with_scope() << ", output index is "
                         << origin_pair.second << ", cur op is " << kernel_cnode->fullname_with_scope()
                         << ", out index is " << output_index;
            if (origin_pair.first->isa<CNode>()) {
              auto cnode = origin_pair.first->cast<CNodePtr>();
              auto ref_ptr = GetRef(cnode, origin_pair.second);
              if (ref_ptr != nullptr) {
                ref_ptr->type_ = kRefNodeInput;
              }
            }
          } else {
            kernel_ref->type_ = kCommon;
          }
        }
        kernel_refs.push_back(kernel_ref);
        total_refs_list_.push_back(kernel_ref);
        ++output_index;
      }
      if (!kernel_refs.empty()) {
        kernel_output_refs_[key] = kernel_refs;
      }
    }
  }
  return true;
}

bool MemReuseUtil::InitDynamicWorkspaceKernelRef() {
  int WkIndex = util_index_;
  auto kernel_cnodes = graph_->execution_order();
  if (kernel_cnodes.empty()) {
    return true;
  }
  for (auto &kernel_cnode : kernel_cnodes) {
    if (kernel_cnode == nullptr) {
      return false;
    }
    auto kernel_mod = AnfAlgo::GetKernelMod(kernel_cnode);
    if (kernel_mod == nullptr) {
      return false;
    }
    auto key = kernel_cnode.get();
    auto workspace_sizes = kernel_mod->GetWorkspaceSizeList();
    KernelRefCountPtrList workspace_kernel_refs;
    for (auto size : workspace_sizes) {
      total_workspace_size_ += size;
      ++WkIndex;
      KernelRefCountPtr workspace_ref = std::make_shared<KernelRefCount>();
      workspace_ref->SetKernelRefCountInfo(WkIndex, size, kDynamicRefCount);
      workspace_kernel_refs.push_back(workspace_ref);
      // total wk ref
      total_wk_ref_list_.push_back(workspace_ref);
    }
    if (!workspace_kernel_refs.empty()) {
      // every key index wk_refs
      kernel_workspace_refs_[key] = workspace_kernel_refs;
    }
  }
  return true;
}

bool MemReuseUtil::InitDynamicKernelRef(const KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  graph_ = graph;
  is_all_nop_node_ = opt::IsAllNopNode(graph);
  if (!InitDynamicOutputKernelRef()) {
    MS_LOG(INFO) << "InitDynamicOutputKernelRef fail";
    return false;
  }
  if (!InitDynamicWorkspaceKernelRef()) {
    MS_LOG(INFO) << "InitDynamicWorkspaceKernelRef fail";
    return false;
  }
  return true;
}

// set longest worspace list && largest workspace sizes
void MemReuseUtil::SetWorkSpaceList() {
  int max_list_size = 0;
  std::vector<size_t> total_sizes;
  std::vector<size_t> max_list;
  auto kernel_cnodes = graph_->execution_order();
  for (auto &kernel_cnode : kernel_cnodes) {
    MS_EXCEPTION_IF_NULL(kernel_cnode);
    auto cnode_key = kernel_cnode.get();
    auto cnode_iter = kernel_workspace_refs_.find(cnode_key);
    if (cnode_iter != kernel_workspace_refs_.end()) {
      auto kernel_refs = cnode_iter->second;
      std::vector<size_t> current_list;
      for (size_t i = 0; i < kernel_refs.size(); ++i) {
        auto size = kernel_refs[i]->size_;
        current_list.push_back(size);
      }
      if (max_list_size < SizeToInt(current_list.size())) {
        max_list_size = SizeToInt(current_list.size());
      }
      (void)std::copy(current_list.begin(), current_list.end(), std::back_inserter(total_sizes));
    }
  }
  sort(total_sizes.rbegin(), total_sizes.rend());
  max_list.resize(IntToSize(max_list_size));
  if (SizeToInt(total_sizes.size()) < max_list_size) {
    MS_LOG(EXCEPTION) << "total workspace size is less than required max list size";
  }
  max_list.assign(total_sizes.begin(), total_sizes.begin() + max_list_size);
  for (auto &ma : max_list) {
    total_reuseworkspace_size_ += ma;
  }
  max_workspace_size_ = max_list_size;
  max_workspace_list_ = max_list;
}

void MemReuseUtil::SetInputMap(const CNodePtr &kernel, KernelDef *kernel_def_ptr) {
  MS_EXCEPTION_IF_NULL(kernel);
  MS_EXCEPTION_IF_NULL(kernel_def_ptr);
  bool is_comm_op = AnfAlgo::IsCommunicationOp(kernel);
  size_t input_tensor_num = AnfAlgo::GetInputTensorNum(kernel);
  for (size_t i = 0; i < input_tensor_num; ++i) {
    auto input_node = kernel->input(i + 1);
    // Graph may be all nop nodes and not remove nop node, so this can not skip nop node.
    // Graph may be "nop node + depend + node",  the input of node is the depend, so this case need skip nop node.
    const auto &kernel_input = VisitKernelWithReturnType(input_node, 0, !is_all_nop_node_);
    const auto &input_kernel_def_iter = kernel_def_ptr_map_.find(kernel_input.first.get());
    if (input_kernel_def_iter != kernel_def_ptr_map_.end()) {
      kernel_def_ptr->InsertInputKernel(input_kernel_def_iter->second);
    }
    auto ref_ptr = GetKernelInputRef(kernel, i);
    if (ref_ptr == nullptr) {
      continue;
    }
    if (is_comm_op) {
      if (input_tensor_num == 1) {
        ref_ptr->type_ = kCommReuse;
      } else {
        ref_ptr->type_ = kCommNotReuse;
      }
    }
    if (ref_ptr->reftype() == kDynamicRefCount) {
      kernel_def_ptr->inputs_.emplace_back(ref_ptr);
    }
  }
}

void MemReuseUtil::SetOutputMap(const CNodePtr &kernel, KernelDef *kernel_def_ptr) {
  MS_EXCEPTION_IF_NULL(kernel);
  MS_EXCEPTION_IF_NULL(kernel_def_ptr);
  auto key = kernel.get();
  auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  for (size_t k = 0; k < kernel_mod->GetOutputSizeList().size(); ++k) {
    KernelRefCountPtr kernel_ref = kernel_output_refs_[key][k];
    kernel_def_ptr->outputs_.emplace_back(kernel_ref);
  }
}

void MemReuseUtil::SetWkMap(const CNodePtr &kernel, KernelDef *kernel_def_ptr) {
  MS_EXCEPTION_IF_NULL(kernel);
  MS_EXCEPTION_IF_NULL(kernel_def_ptr);
  auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  auto key = kernel.get();
  const size_t workspace_num = kernel_mod->GetWorkspaceSizeList().size();
  if (workspace_num == 0) {
    return;
  }
  const auto &iter = kernel_workspace_refs_.find(key);
  if (iter == kernel_workspace_refs_.end()) {
    MS_LOG(EXCEPTION) << "kernel_workspace_refs_ init error";
  }
  const auto &wk_refs = iter->second;
  if (wk_refs.size() != workspace_num) {
    MS_LOG(EXCEPTION) << "Number of workspace ref count[" << wk_refs.size() << "] is not equal to num of workspace["
                      << workspace_num << "].";
  }
  for (size_t i = 0; i < workspace_num; ++i) {
    if (i < wk_refs.size()) {
      auto wk_ref = wk_refs[i];
      kernel_def_ptr->wk_space_.emplace_back(wk_ref);
    } else {
      MS_LOG(EXCEPTION) << "current index: " << i << " larger than wk_refs size " << wk_refs.size();
    }
  }
}

KernelRefCountPtr MemReuseUtil::GetRef(const AnfNodePtr &node, size_t output_idx) {
  if (node == nullptr) {
    MS_LOG(EXCEPTION) << "The node pointer is a nullptr.";
  }
  // Get ref count for cnode, except monad cnode.
  if (node->isa<CNode>() && !HasAbstractMonad(node)) {
    auto ak_node = node->cast<CNodePtr>();
    auto key = ak_node.get();
    MemReuseChecker::GetInstance().CheckOutRef(kernel_output_refs_, ak_node, output_idx);
    return kernel_output_refs_[key][output_idx];
  }
  return nullptr;
}

KernelRefCountPtr MemReuseUtil::GetKernelInputRef(const CNodePtr &kernel, size_t input_idx) {
  if (input_idx >= AnfAlgo::GetInputTensorNum(kernel)) {
    MS_LOG(EXCEPTION) << "Input index " << input_idx << " is larger than input number "
                      << AnfAlgo::GetInputTensorNum(kernel);
  }
  auto input_node = kernel->input(input_idx + 1);
  // Graph may be all nop nodes and not remove nop node, so this can not skip nop node.
  // Graph may be "nop node + depend + node",  the input of node is the depend, so this case need skip nop node.
  const auto &kernel_input = VisitKernelWithReturnType(input_node, 0, !is_all_nop_node_);
  if (IsPrimitive(kernel_input.first, prim::kPrimMakeTuple)) {
    MS_LOG(EXCEPTION) << "Input node [" << input_node->DebugString() << "]'s input " << input_idx << " is MakeTuple";
  }
  auto result = GetRef(kernel_input.first, kernel_input.second);
  return result;
}

void MemReuseUtil::SetKernelDefMap() {
  auto kernel_cnodes = graph_->execution_order();
  for (auto &kernel : kernel_cnodes) {
    KernelDefPtr kernel_def_ptr = std::make_shared<KernelDef>();
    kernel_def_ptr->set_kernel_name(AnfAlgo::GetCNodeName(kernel));
    kernel_def_ptr->set_scope_full_name(kernel->fullname_with_scope());
    kernel_def_ptr->set_stream_id(AnfAlgo::GetStreamId(kernel));
    SetInputMap(kernel, kernel_def_ptr.get());
    SetOutputMap(kernel, kernel_def_ptr.get());
    SetWkMap(kernel, kernel_def_ptr.get());
    auto key = kernel.get();
    if (AnfAlgo::IsCommunicationOp(kernel)) {
      kernel_def_ptr->type_ = kCommunicationNode;
    } else {
      kernel_def_ptr->type_ = kCommonNode;
    }
    kernel_def_ptr_map_[key] = kernel_def_ptr;
  }
}

void MemReuseUtil::SetReuseRefCount() {
  auto kernels = graph_->execution_order();
  for (auto &kernel : kernels) {
    if (AnfAlgo::GetCNodeName(kernel) == kAtomicAddrCleanOpName) {
      continue;
    }
    auto key = kernel.get();
    auto kernel_def = kernel_def_ptr_map_[key];
    MS_EXCEPTION_IF_NULL(kernel_def);
    for (auto &input : kernel_def->inputs_) {
      ++(input->ref_count_);
      ++(input->ref_count_dynamic_use_);
    }
  }
}

void MemReuseUtil::SetSummaryNodesRefCount() {
  bool summary_exist = graph_->summary_node_exist();
  if (!summary_exist) {
    return;
  }

  auto summary_nodes = graph_->summary_nodes();
  if (summary_nodes.empty()) {
    return;
  }

  size_t total_summary_size = 0;
  for (auto &node_item : summary_nodes) {
    auto node = node_item.second.first;
    size_t index = IntToSize(node_item.second.second);
    if (kernel_output_refs_.find(node.get()) != kernel_output_refs_.end()) {
      KernelRefCountPtr kernel_ref = kernel_output_refs_[node.get()][index];
      kernel_ref->ref_count_ = kMaxRefCount;
      kernel_ref->ref_count_dynamic_use_ = kMaxRefCount;
      kernel_ref->type_ = kSummary;
      total_summary_size += kernel_ref->size_;
      MS_LOG(INFO) << "Set summary node's ref count, node: " << node->fullname_with_scope() << " index: " << index;
    } else {
      MS_LOG(INFO) << "Can't find summary node's kernel_def " << node->fullname_with_scope() << " index: " << index;
    }
  }
#ifdef MEM_REUSE_DEBUG
  MemReuseChecker::GetInstance().CheckMemReuseIR(total_refs_list_, kernel_def_ptr_map_, graph_);
#endif
  MS_LOG(INFO) << "Special Tensor total size: SummaryNodes: " << total_summary_size;
}

void MemReuseUtil::SetRefNodesInputRefCount() {
  size_t total_size = 0;
  for (auto iter : kernel_output_refs_) {
    for (auto &ref_count : iter.second) {
      MS_EXCEPTION_IF_NULL(ref_count);
      if (ref_count->type_ == kRefNodeInput) {
        ref_count->ref_count_ = kMaxRefCount;
        total_size += ref_count->size_;
      }
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: RefNodeInput: " << total_size;
#ifdef MEM_REUSE_DEBUG
  MemReuseChecker::GetInstance().CheckMemReuseIR(total_refs_list_, kernel_def_ptr_map_, graph_);
#endif
}

void MemReuseUtil::SetGraphOutputRefCount() {
  auto nodes = AnfAlgo::GetAllOutput(graph_->output(), {prim::kPrimTupleGetItem});
  for (const auto &node : nodes) {
    session::KernelWithIndex kernel_input;
    // Graph may be all nop nodes and not remove nop node, so this can not skip nop node.
    // Graph may be "nop node + depend + node",  the input of node is the depend, so this case need skip nop node.
    kernel_input = AnfAlgo::VisitKernelWithReturnType(node, 0, !is_all_nop_node_);
    MS_EXCEPTION_IF_NULL(kernel_input.first);
    if (!kernel_input.first->isa<CNode>() || !AnfAlgo::IsRealKernel(kernel_input.first)) {
      continue;
    }
    auto ak_node = kernel_input.first->cast<CNodePtr>();
    auto key = ak_node.get();
    auto iter = kernel_output_refs_.find(key);
    if ((iter != kernel_output_refs_.end()) && (kernel_input.second < iter->second.size())) {
      auto kernel_ref_count_ptr = kernel_output_refs_[key][kernel_input.second];
      MS_EXCEPTION_IF_NULL(kernel_ref_count_ptr);
      kernel_ref_count_ptr->ref_count_ = kMaxRefCount;
      kernel_ref_count_ptr->ref_count_dynamic_use_ = kMaxRefCount;
    }
  }
#ifdef MEM_REUSE_DEBUG
  MemReuseChecker::GetInstance().CheckMemReuseIR(total_refs_list_, kernel_def_ptr_map_, graph_);
#endif
}

void MemReuseUtil::SetRefNodeOutputRefCount() {
  auto nodes = graph_->execution_order();
  for (const auto &node : nodes) {
    const auto output_num = AnfAlgo::GetOutputTensorNum(node);
    for (size_t out_index = 0; out_index < output_num; out_index += 1) {
      session::AnfWithOutIndex out_pair(node, out_index);
      if (!graph_->IsInRefOutputMap(out_pair)) {
        continue;
      }
      auto ref_ptr = GetRef(node, out_index);
      MS_EXCEPTION_IF_NULL(ref_ptr);
      auto origin_pair = graph_->GetRefCorrespondOutput(out_pair);
      MS_EXCEPTION_IF_NULL(origin_pair.first);
      if (origin_pair.first->isa<CNode>()) {
        auto cnode = origin_pair.first->cast<CNodePtr>();
        MS_EXCEPTION_IF_NULL(cnode);
        auto origin_ptr = GetRef(cnode, origin_pair.second);
        if (origin_ptr == nullptr) {
          continue;
        }
        kernel_output_refs_[cnode.get()][origin_pair.second] = ref_ptr;
      } else {
        ref_ptr->ref_count_ = kMaxRefCount;
        ref_ptr->ref_count_dynamic_use_ = kMaxRefCount;
      }
    }
  }
#ifdef MEM_REUSE_DEBUG
  MemReuseChecker::GetInstance().CheckMemReuseIR(total_refs_list_, kernel_def_ptr_map_, graph_);
#endif
}

void MemReuseUtil::ResetDynamicUsedRefCount() {
  for (auto iter = kernel_output_refs_.begin(); iter != kernel_output_refs_.end(); ++iter) {
    for (auto &ref_count : iter->second) {
      MS_EXCEPTION_IF_NULL(ref_count);
      ref_count->ref_count_dynamic_use_ = ref_count->ref_count_;
    }
  }
}

void MemReuseUtil::SetAllInfo(const KernelGraph *graph) {
  if (!InitDynamicKernelRef(graph)) {
    MS_LOG(EXCEPTION) << "Init ReuseAssignDynamicMemory Fault";
  }
  SetKernelDefMap();
  SetReuseRefCount();
  SetSummaryNodesRefCount();
  SetRefNodesInputRefCount();
  SetWorkSpaceList();
#ifdef MEM_REUSE_DEBUG
  MemReuseChecker::GetInstance().CheckMemReuseIR(total_refs_list_, kernel_def_ptr_map_, graph);
#endif

  enable_visit_kernel_cache_ = context::GraphKernelFlags::GetInstance().IsEnableGraphKernel();
}

uint8_t *MemReuseUtil::GetNodeOutputPtr(const AnfNodePtr &node, size_t index) const {
  auto key = node.get();
  auto iter = kernel_output_refs_.find(key);
  uint8_t *ptr = nullptr;
  if (iter != kernel_output_refs_.end()) {
    if (index >= iter->second.size()) {
      MS_LOG(EXCEPTION) << "index:[" << index << "] is larger than it's workspace size:[" << iter->second.size() << "]";
    }
    auto output_ref = iter->second[index];
    ptr = mem_base_ + output_ref->offset_;
  } else {
    MS_LOG(EXCEPTION) << "node [" << AnfAlgo::GetCNodeName(node) << "] don't exist in kernel_output_refs";
  }
  return ptr;
}

uint8_t *MemReuseUtil::GetNodeWorkSpacePtr(const AnfNodePtr &node, size_t index) const {
  auto key = node.get();
  auto iter = kernel_workspace_refs_.find(key);
  uint8_t *ptr = nullptr;
  if (iter != kernel_workspace_refs_.end()) {
    if (index >= iter->second.size()) {
      MS_LOG(EXCEPTION) << "index:[" << index << "] is larger than it's workspace size:[" << iter->second.size() << "]";
    }
    auto wk_ref = iter->second[index];
    ptr = mem_base_ + wk_ref->offset_;
  }
  return ptr;
}

session::KernelWithIndex MemReuseUtil::VisitKernelWithReturnType(const AnfNodePtr &node, size_t i,
                                                                 bool visit_nop_node) {
  if (!enable_visit_kernel_cache_ || i != 0) {
    return AnfAlgo::VisitKernelWithReturnType(node, i, visit_nop_node);
  }

  auto &cache =
    visit_nop_node ? visit_kernel_with_return_type_in0pos_cache_ : visit_kernel_with_return_type_in0pos_skip_nop_cache_;
  std::unordered_map<AnfNodePtr, session::KernelWithIndex>::iterator tag_iter;
  if (auto iter = cache.find(node); iter == cache.end()) {
    auto tmp_item = std::pair<AnfNodePtr, session::KernelWithIndex>{
      node, AnfAlgo::VisitKernelWithReturnType(node, i, visit_nop_node)};
    tag_iter = cache.emplace(tmp_item).first;
  } else {
    tag_iter = iter;
  }
  return tag_iter->second;
}

size_t MemReuseUtil::GetMaxMemSize(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  ResetDynamicUsedRefCount();
  size_t max_sum_size = 0;
  size_t current_sum_size = 0;
  constexpr size_t kZeroNumber = 0;
  auto &kernels = graph->execution_order();
  for (const auto &cnode : kernels) {
    auto kernel_mode = AnfAlgo::GetKernelMod(cnode);
    MS_EXCEPTION_IF_NULL(kernel_mode);
    auto kernel = cnode->cast<AnfNodePtr>();
    MS_EXCEPTION_IF_NULL(kernel);
    if (AnfAlgo::IsCommunicationOp(kernel)) {
      continue;
    }
    const auto &input_size_list = kernel_mode->GetInputSizeList();
    const auto &output_size_list = kernel_mode->GetOutputSizeList();
    const auto &workspace_size_list = kernel_mode->GetWorkspaceSizeList();

    size_t input_size = std::accumulate(input_size_list.begin(), input_size_list.end(), kZeroNumber);
    size_t output_size = std::accumulate(output_size_list.begin(), output_size_list.end(), kZeroNumber);
    size_t workspace_size = std::accumulate(workspace_size_list.begin(), workspace_size_list.end(), kZeroNumber);
    current_sum_size = current_sum_size + input_size + output_size + workspace_size;
    if (current_sum_size > max_sum_size) {
      max_sum_size = current_sum_size;
    }

    // Free the input of kernel by reference count.
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel);
    if (input_num != input_size_list.size()) {
      continue;
    }
    for (size_t i = 0; i < input_num; ++i) {
      auto kernel_ref_count_ptr = GetKernelInputRef(cnode, i);
      if (kernel_ref_count_ptr == nullptr) {
        continue;
      }
      kernel_ref_count_ptr->ref_count_dynamic_use_--;
      if (kernel_ref_count_ptr->ref_count_dynamic_use_ < 0) {
        MS_LOG(EXCEPTION) << "Check dynamic reference count failed.";
      }
      if (kernel_ref_count_ptr->ref_count_dynamic_use_ == 0) {
        auto remove_size = kernel_ref_count_ptr->ref_count_ * input_size_list.at(i);
        if (remove_size <= current_sum_size) {
          current_sum_size -= remove_size;
        } else {
          current_sum_size = 0;
        }
      }
    }
    auto output_workspace_size = output_size + workspace_size;
    if (output_workspace_size <= current_sum_size) {
      current_sum_size -= output_workspace_size;
    } else {
      current_sum_size = 0;
    }
  }
  return max_sum_size;
}
}  // namespace memreuse
}  // namespace mindspore
