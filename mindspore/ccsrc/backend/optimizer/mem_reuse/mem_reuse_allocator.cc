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
#include "backend/optimizer/mem_reuse/mem_reuse_allocator.h"
#include "backend/optimizer/mem_reuse/mem_reuse.h"
#include "backend/optimizer/mem_reuse/mem_reuse_checker.h"
#ifdef ENABLE_D
#include "runtime/device/ascend/ascend_stream_assign.h"
#endif
#ifdef ENABLE_DEBUGGER
#include "debug/debugger/debugger.h"
#include "debug/debug_services.h"
#endif

namespace mindspore {
namespace memreuse {
void BestFitMemReuse::InitMemReuseInfo(const MemReuseUtil *mem_reuse_util_ptr) {
  MS_EXCEPTION_IF_NULL(mem_reuse_util_ptr);
  set_tensor_ptr_list(mem_reuse_util_ptr->total_refs_list());
  set_workspace_ptr_list(mem_reuse_util_ptr->total_wk_ref_list());
  set_op_ptr_list(mem_reuse_util_ptr->kernel_def_ptr_list());
  set_kernel_map(mem_reuse_util_ptr->kernel_map());
  // check info Correctness
  for (auto &tensor : tensor_ptr_list_) {
    tensor->size_ = AlignCommonMemorySize(tensor->size_);
  }
  // align wk size to 512 && refcount == 1
  for (auto &wk : wk_tensor_list_) {
    wk->size_ = AlignCommonMemorySize(wk->size_);
    wk->ref_count_ = 1;
  }
#ifdef ENABLE_D
  stream_groups_ = device::ascend::AscendStreamAssign::GetInstance().get_stream_group();
  event_map_ = device::ascend::AscendStreamAssign::GetInstance().get_event_map();
#endif
}

bool BestFitMemReuse::IsInSameGroupAfter(const KernelDefPtr &before_def, const KernelDefPtr &after_def) {
  MS_EXCEPTION_IF_NULL(before_def);
  MS_EXCEPTION_IF_NULL(after_def);
  auto before_stream_id = before_def->stream_id();
  auto after_stream_id = after_def->stream_id();
  // in same stream and after kernel is after before kernel
  if ((after_stream_id == before_stream_id) && (after_def->index_ > before_def->index_)) {
    return true;
  }

  // in same stream group and after kernel stream is after before kernel stream
  for (auto &stream_group : stream_groups_) {
    auto before_iter = std::find(stream_group.begin(), stream_group.end(), before_stream_id);
    if (before_iter != stream_group.end()) {
      auto after_iter = std::find(stream_group.begin(), stream_group.end(), after_stream_id);
      if (after_iter != stream_group.end()) {
        auto before_stream_index = std::distance(stream_group.begin(), before_iter);
        auto after_stream_index = std::distance(stream_group.begin(), after_iter);
        if (after_stream_index >= before_stream_index) {
          return true;
        }
      }
    }
  }
  return false;
}

bool BestFitMemReuse::IsEventAfter(const KernelDefPtr &before_def, const KernelDefPtr &after_def) {
  MS_EXCEPTION_IF_NULL(before_def);
  MS_EXCEPTION_IF_NULL(after_def);
  for (const auto &item : event_map_) {
    auto send_iter = kernel_map_.find(item.first.get());
    auto recv_iter = kernel_map_.find(item.second.get());
    if ((send_iter == kernel_map_.end()) || (recv_iter == kernel_map_.end())) {
      MS_LOG(EXCEPTION) << "can't find send/recv in kernel_map_";
    }
    auto send_kernel_def = kernel_map_[item.first.get()];
    auto recv_kernel_def = kernel_map_[item.second.get()];
    MS_EXCEPTION_IF_NULL(send_kernel_def);
    MS_EXCEPTION_IF_NULL(recv_kernel_def);
    // check stream
    if (!(IsInSameGroupAfter(before_def, send_kernel_def)) || !(IsInSameGroupAfter(recv_kernel_def, after_def))) {
      continue;
    }

    // check order
    if ((before_def->index_ < send_kernel_def->index_) && (recv_kernel_def->index_ < after_def->index_)) {
      return true;
    }
  }
  return false;
}

bool BestFitMemReuse::IsReusable(const KernelDefPtr &alloc_def, const MembufPtr &mem_buf, const CheckReuseType &type) {
  MS_EXCEPTION_IF_NULL(alloc_def);
  MS_EXCEPTION_IF_NULL(mem_buf);
  auto used_tensor = mem_buf->used_tensor_;
  auto consumer_index_list = used_tensor->consumer_kernel_index_list_;
  for (auto &consumer_index : consumer_index_list) {
    auto consumer_def = op_ptr_list_[consumer_index];
    MS_EXCEPTION_IF_NULL(consumer_def);
    if (consumer_def == alloc_def) {
      if (type == kAllocReused) {
        // can't reuse input's memory when alloc memory for alloc kernel's output
        return false;
      } else {
        // reuse input's or output's memory when release memory
        continue;
      }
    }
    // check by stream group
    bool is_reusable = IsInSameGroupAfter(consumer_def, alloc_def);
    if (is_reusable) {
      // this consumer had been executed, check next consumer
      continue;
    }

    // can't check by stream group, check it by event
    is_reusable = IsEventAfter(consumer_def, alloc_def);
    if (is_reusable) {
      // this consumer had been executed, check next consumer
      continue;
    } else {
      // don't know whether this consumer had been executed, can't be reused, no need to check other consumer
      return false;
    }
  }

  // all consumer had been executed, alloc kernel can reuse this memory buffer
  return true;
}

bool BestFitMemReuse::IsUsable(const KernelDefPtr &kernel_curr, const MembufPtr &mem_buf) {
  // determine whether the kernel_curr can reuse kernel_prev's output tensor membuf
  MS_EXCEPTION_IF_NULL(kernel_curr);
  MS_EXCEPTION_IF_NULL(mem_buf);
  auto kernel_prev = mem_buf->used_kernel_;
  MS_EXCEPTION_IF_NULL(kernel_prev);
#ifdef ENABLE_DEBUGGER
  auto debugger_ = mindspore::Debugger::GetInstance();
  DebugServices *debug_services = debugger_->debug_services();
  auto watchpoint_table = debug_services->GetWatchpointTable();
  std::string current_kernel_name = kernel_curr->scope_full_name();
  if (debug_services->IsWatchPoint(current_kernel_name, watchpoint_table)) {
    return false;
  }
#endif
  auto curr_stream_id = kernel_curr->stream_id();
  auto prev_stream_id = kernel_prev->stream_id();
  if (curr_stream_id == prev_stream_id) {
    mem_buf->type_ = kInStreamReuse;
    return true;
  }

  bool reuse_between_streams = true;
  for (auto &stream_group : stream_groups_) {
    size_t cur_index = UINT32_MAX;
    size_t prev_index = UINT32_MAX;
    for (size_t index = 0; index < stream_group.size(); index++) {
      if (curr_stream_id == stream_group[index]) {
        cur_index = index;
        continue;
      }
      if (prev_stream_id == stream_group[index]) {
        prev_index = index;
        continue;
      }
    }
    if ((prev_index != UINT32_MAX) && (cur_index == UINT32_MAX || (prev_index > cur_index))) {
      // previous stream and current stream are not in the same group can't be reused
      // previous stream is behind current stream can't be reused
      reuse_between_streams = false;
      break;
    }
  }

  if (reuse_between_streams) {
    mem_buf->type_ = kBetweenStreamReuse;
    return true;
  }

  return false;
}

void BestFitMemReuse::AssignNodeOutputOffset() {
  MS_EXCEPTION_IF_NULL(current_kernel_);
  for (const auto &tensor_idx : current_kernel_->GetOutputRefIndexs()) {
    size_t index = GetTensorIndex(tensor_idx);
    auto tensor_desc = tensor_ptr_list_[index];
    MS_EXCEPTION_IF_NULL(tensor_desc);
    if (tensor_desc->is_allocated_) {
      continue;
    }

    if (tensor_desc->type_ == kRefNodeInput) {
      total_refinput_size += tensor_desc->size_;
    } else if (tensor_desc->type_ == kRefNodeOutput) {
      total_refoutput_size += tensor_desc->size_;
      // no need to alloc refnode output's memory
      continue;
    }

    if (tensor_desc->type_ == kCommFirstAllocRef) {
      AllocCommunicationRefMem(tensor_desc);
    } else if (tensor_desc->type_ == kCommReuse) {
      // will be allocated during first_alloc_ref allocate memory
      MS_LOG(WARNING) << " CommReuse Tensor shouldn't not be here, index: " << tensor_desc->index_;
      continue;
    } else {
      AllocCommonRefMem(tensor_desc);
    }
  }
}

void BestFitMemReuse::AllocCommonRefMem(KernelRefCountPtr tensor_desc) {
  auto reusable_membuf_map = GetReusableMembufMap(tensor_desc->size_);
  if (!reusable_membuf_map.empty()) {
    auto membuf_index = reusable_membuf_map.begin()->second;
    // find the best suitable membuf in membuf list, and reuse it
    ReuseExistMembuf(tensor_desc, membuf_index, kDynamicMem);
  } else {
    // no membuf can reuse, add new membuf after the membuf_ptr_list
    AddNewMembufPtr(tensor_desc, kDynamicMem);
#ifdef MEM_REUSE_DEBUG
    MemReuseChecker::GetInstance().IsAddNewMembuf_ = true;
#endif
  }
}

void BestFitMemReuse::AllocCommunicationRefMem(const KernelRefCountPtr &first_tensor_desc) {
  size_t total_size = 0;
  size_t index = 0;
  MS_EXCEPTION_IF_NULL(current_kernel_);
  // get all size
  auto comm_tensor_size = first_tensor_desc->comm_tensor_list.size();
  for (const auto &tensor_index : first_tensor_desc->comm_tensor_list) {
    auto tensor_desc = tensor_ptr_list_[tensor_index];
    MS_EXCEPTION_IF_NULL(tensor_desc);
    if ((tensor_desc->type_ == kCommFirstAllocRef) || (tensor_desc->type_ == kCommReuse)) {
      total_comm_reuse_size += tensor_desc->size_;
      total_size += tensor_desc->size_;
    } else {
      MS_LOG(ERROR) << "All communication op's tensor should be memory reuse, Kernel:"
                    << current_kernel_->scope_full_name() << " index:" << index
                    << " tensor_type:" << tensor_desc->type_;
      continue;
    }

    if (tensor_desc->is_allocated_) {
      MS_LOG(ERROR) << "All communication op's tensor should not be allocated before, Kernel:"
                    << current_kernel_->scope_full_name() << " index:" << index
                    << " tensor_type:" << tensor_desc->type_;
    }
    // add left align border for the first output and right align border for the last output to alloc align border
    // memory
    if ((index == 0) || (index == comm_tensor_size - 1)) {
      tensor_desc->size_ += kDefaultMemAlignSize;
    }
    if ((index == 0) && (comm_tensor_size == 1)) {
      // add right align border for single output
      tensor_desc->size_ += kDefaultMemAlignSize;
    }
    index++;
  }
  total_size = AlignCommunicationMemorySize(total_size);

  auto reusable_membuf_map = GetReusableMembufMap(total_size);
  MS_LOG(INFO) << "Allocate reuse memory for communication op's tensor, total size: " << total_size;
  if (!reusable_membuf_map.empty()) {
    auto membuf_index = reusable_membuf_map.begin()->second;
    index = 0;
    for (const auto &tensor_idx : first_tensor_desc->comm_tensor_list) {
      auto tensor_desc = tensor_ptr_list_[tensor_idx];
      MS_EXCEPTION_IF_NULL(tensor_desc);
      ReuseExistMembuf(tensor_desc, membuf_index + index, kDynamicMem);
      // skip skip left align border for communication op's first output to used
      if (index == 0) {
        tensor_desc->offset_ += kDefaultMemAlignSize;
      }
      index++;
    }
  } else {
    // no membuf can reuse, add new membuf after the membuf_ptr_list
    index = 0;
    for (const auto &tensor_idx : first_tensor_desc->comm_tensor_list) {
      auto tensor_desc = tensor_ptr_list_[tensor_idx];
      MS_EXCEPTION_IF_NULL(tensor_desc);
      AddNewMembufPtr(tensor_desc, kDynamicMem);
      // skip align size offset for first output to used
      if (index == 0) {
        tensor_desc->offset_ += kDefaultMemAlignSize;
      }
      index++;
#ifdef MEM_REUSE_DEBUG
      MemReuseChecker::GetInstance().IsAddNewMembuf_ = true;
#endif
    }
  }
}

void BestFitMemReuse::AssignNodeWorkspaceOffset() {
  for (auto &wk_idx : current_kernel_->GetWorkspaceRefIndexs()) {
    size_t index = GetWorkspaceIndex(wk_idx);
    auto wk_ref = wk_tensor_list_[index];
    MS_EXCEPTION_IF_NULL(wk_ref);
    auto re_wk_membuf_map = GetReusableMembufMap(wk_ref->size_);
    if (!re_wk_membuf_map.empty()) {
      auto membuf_index = re_wk_membuf_map.begin()->second;
      ReuseExistMembuf(wk_ref, membuf_index, kWorkspaceMem);
    } else {
      AddNewMembufPtr(wk_ref, kWorkspaceMem);
    }
  }
}

void BestFitMemReuse::ReuseExistMembuf(KernelRefCountPtr tensor_desc, size_t membuf_index, int flag) {
  MS_EXCEPTION_IF_NULL(tensor_desc);
  CheckMembufIndx(membuf_index);
  auto membuf = membuf_ptr_list_[membuf_index];
  MS_EXCEPTION_IF_NULL(membuf);
  // first to split && then update membuf_info
  if (IsSplit(tensor_desc->size_, membuf->size_)) {
    // split the membuf, and insert a new membuf after this membuf
    SplitMembuf(tensor_desc, membuf_index);
  }
  // update membuf status, and set tensor offset
  UpdateMembufInfo(tensor_desc, membuf, flag);
}

std::map<size_t, size_t> BestFitMemReuse::GetReusableMembufMap(size_t tensor_size) {
  std::map<size_t, size_t> size_map;
  for (size_t i = 0; i < membuf_ptr_list_.size(); ++i) {
    auto membuf = membuf_ptr_list_[i];
    auto index = i;
    bool is_membuf_ok = membuf->status_ == kUnused && membuf->size_ >= tensor_size;
    if (is_membuf_ok && IsReusable(current_kernel_, membuf, kAllocReused)) {
      (void)size_map.insert(std::make_pair(membuf->size_, index));
      break;
    }
  }
  return size_map;
}

void BestFitMemReuse::UpdateMembufInfo(KernelRefCountPtr tensor_desc, MembufPtr membuf, int flag) {
  MS_EXCEPTION_IF_NULL(tensor_desc);
  MS_EXCEPTION_IF_NULL(membuf);
  auto real_index = GetRealIndex(IntToSize(tensor_desc->index_), flag);
  membuf->status_ = kReused;
  membuf->index_ = real_index;
  membuf->used_kernel_ = op_ptr_list_[tensor_desc->kernel_index_];
  membuf->used_tensor_ = tensor_desc;
  tensor_desc->offset_ = membuf->offset_;
  tensor_desc->is_allocated_ = true;
}

bool BestFitMemReuse::IsSplit(size_t tensor_size, size_t membuf_size) const { return tensor_size < membuf_size; }

void BestFitMemReuse::SplitMembuf(const KernelRefCountPtr &tensor_desc, size_t membuf_index) {
  MS_EXCEPTION_IF_NULL(tensor_desc);
  CheckMembufIndx(membuf_index);
  auto membuf = membuf_ptr_list_[membuf_index];
  MS_EXCEPTION_IF_NULL(membuf);
  auto bias = membuf->size_ - tensor_desc->size_;
  membuf->size_ = tensor_desc->size_;
  // to check if spilt membuf can be merge
  auto new_membuf = std::make_shared<Membuf>(kUnused, bias, membuf->offset_ + membuf->size_, kInvalidIndex,
                                             membuf->type_, membuf->used_kernel_, membuf->used_tensor_);
  (void)membuf_ptr_list_.insert(membuf_ptr_list_.begin() + SizeToInt(membuf_index + 1), new_membuf);
}

void BestFitMemReuse::AddNewMembufPtr(KernelRefCountPtr tensor_desc, int flag) {
  MS_EXCEPTION_IF_NULL(tensor_desc);
  size_t membuf_offset = 0;
  if (!membuf_ptr_list_.empty()) {
    membuf_offset = membuf_ptr_list_.back()->offset_ + membuf_ptr_list_.back()->size_;
  }
  auto membuf_size = tensor_desc->size_;
  auto real_index = GetRealIndex(IntToSize(tensor_desc->index_), flag);
  auto membuf = std::make_shared<Membuf>(kReused, membuf_size, membuf_offset, real_index, kNew,
                                         op_ptr_list_[tensor_desc->kernel_index_], tensor_desc);
  membuf_ptr_list_.push_back(membuf);
  tensor_desc->offset_ = membuf_offset;
  tensor_desc->is_allocated_ = true;
}

void BestFitMemReuse::UpdateNodeInputAndMembuf() {
  // process node input tensor
  for (const auto &tensor_idx : current_kernel_->GetInputRefIndexs()) {
    size_t tensor_index = GetTensorIndex(tensor_idx);
    auto tensor_desc = tensor_ptr_list_[tensor_index];
    MS_EXCEPTION_IF_NULL(tensor_desc);
    tensor_desc->ref_count_--;
    if (tensor_desc->ref_count_ == 0) {
      ReleaseMembuf(tensor_index, kDynamicMem);
    } else if (tensor_desc->ref_count_ < 0) {
      MS_LOG(EXCEPTION) << "tensor: " << tensor_desc->index_ << " refcount: " << tensor_desc->ref_count_
                        << " check error";
    }
  }
}

void BestFitMemReuse::ReleaseNodeUnusedOutput() {
  for (const auto &tensor_idx : current_kernel_->GetOutputRefIndexs()) {
    size_t tensor_index = GetTensorIndex(tensor_idx);
    auto tensor_desc = tensor_ptr_list_[tensor_index];
    MS_EXCEPTION_IF_NULL(tensor_desc);
    if (tensor_desc->ref_count_ == 0) {
      ReleaseMembuf(tensor_index, kDynamicMem);
    } else if (tensor_desc->ref_count_ < 0) {
      MS_LOG(EXCEPTION) << "tensor: " << tensor_desc->index_ << " refcount: " << tensor_desc->ref_count_
                        << " check error";
    }
  }
}

void BestFitMemReuse::ReleasePreNodeWorkspace(const KernelDef *kernel_def_ptr) {
  for (auto &workspace_index : kernel_def_ptr->GetWorkspaceRefIndexs()) {
    size_t index = GetWorkspaceIndex(workspace_index);
    auto wk_tensor = wk_tensor_list_[index];
    wk_tensor->ref_count_--;
    if (wk_tensor->ref_count_ == 0) {
      ReleaseMembuf(index, kWorkspaceMem);
    } else if (wk_tensor->ref_count_ < 0) {
      MS_LOG(EXCEPTION) << "tensor: " << wk_tensor->index_ << " refcount: " << wk_tensor->ref_count_ << " check error";
    }
  }
}

void BestFitMemReuse::ReleaseMembuf(size_t tensor_index, int flag) {
  if (membuf_ptr_list_.empty()) {
    return;
  }
  auto real_index = GetRealIndex(tensor_index, flag);
  auto membuf_iter = std::find_if(membuf_ptr_list_.begin(), membuf_ptr_list_.end(),
                                  [real_index](const MembufPtr &membuf) { return membuf->index_ == real_index; });
  if (membuf_iter == membuf_ptr_list_.end()) {
    return;
  }
  auto membuf = (*membuf_iter);
  MS_EXCEPTION_IF_NULL(membuf);
  membuf->status_ = kUnused;
  if (membuf_iter != membuf_ptr_list_.end() - 1) {
    auto next_iter = membuf_iter + 1;
    auto membuf_next = (*next_iter);
    MS_EXCEPTION_IF_NULL(membuf_next);
    if (membuf_next->status_ == kUnused) {
      bool is_merge = IsReusable(current_kernel_, membuf_next, kReleaseReused);
      if (is_merge) {
        membuf->size_ += membuf_next->size_;
        (void)membuf_ptr_list_.erase(next_iter);
      }
    }
  }
  if (membuf_iter != membuf_ptr_list_.begin()) {
    auto prev_iter = membuf_iter - 1;
    auto membuf_prev = (*prev_iter);
    MS_EXCEPTION_IF_NULL(membuf_prev);
    if (membuf_prev->status_ == kUnused) {
      bool is_merge = IsReusable(current_kernel_, membuf_prev, kReleaseReused);
      if (is_merge) {
        membuf->size_ += membuf_prev->size_;
        membuf->offset_ = membuf_prev->offset_;
        (void)membuf_ptr_list_.erase(prev_iter);
      }
    }
  }
}

size_t BestFitMemReuse::AlignCommonMemorySize(size_t size) const {
  // memory size 512 align
  return (size + kDefaultMemAlignSize + kAttAlignSize) / kDefaultMemAlignSize * kDefaultMemAlignSize;
}

size_t BestFitMemReuse::AlignCommunicationMemorySize(size_t size) const {
  // memory size 512 align and add communication memory:  left align border memory - data - right align border memory
  return kDefaultMemAlignSize + (size + kDefaultMemAlignSize - 1) / kDefaultMemAlignSize * kDefaultMemAlignSize +
         kDefaultMemAlignSize;
}

size_t BestFitMemReuse::GetAllocatedSize() {
  size_t AllocatedSize = kTotalSize;
  if (membuf_ptr_list_.empty()) {
    return AllocatedSize;
  }
  AllocatedSize = membuf_ptr_list_.back()->offset_ + membuf_ptr_list_.back()->size_;
  MS_LOG(INFO) << "MemReuse Allocated Dynamic Size: " << AllocatedSize;
  return AllocatedSize;
}

bool BestFitMemReuse::IsRelease() {
  // unable_used_node include the node type that output tensor cannot be released,
  // even if its refcount is equal to zero.
  std::unordered_set<std::string> unable_used_node = {prim::kPrimBatchNorm->name(), prim::kPrimBatchNormGrad->name(),
                                                      prim::kPrimFusedBatchNorm->name(),
                                                      prim::kPrimFusedBatchNormGrad->name()};
  return unable_used_node.find(current_kernel_->kernel_name()) == unable_used_node.end();
}

size_t BestFitMemReuse::GetTensorIndex(int index) const {
  if (index < 0 || IntToSize(index) >= tensor_ptr_list_.size()) {
    MS_LOG(WARNING) << "current cnode: " << current_kernel_->scope_full_name();
    MS_LOG(EXCEPTION) << "invalid tensor index";
  }
  return IntToSize(index);
}

size_t BestFitMemReuse::GetWorkspaceIndex(int index) const {
  if (index < 0 || IntToSize(index) >= wk_tensor_list_.size()) {
    MS_LOG(WARNING) << "current cnode: " << current_kernel_->scope_full_name();
    MS_LOG(EXCEPTION) << "invalid tensor index";
  }
  return IntToSize(index);
}

int BestFitMemReuse::GetRealIndex(size_t index, int flag) const {
  if (flag == kDynamicMem) {
    return SizeToInt(index);
  } else if (flag == kWorkspaceMem) {
    return kWorkspaceIndexFactor * SizeToInt(index + 1);
  } else {
    MS_LOG(EXCEPTION) << "flag " << flag << " is invalid";
  }
}

void BestFitMemReuse::CheckMembufIndx(size_t membuf_index) const {
  if (membuf_index >= membuf_ptr_list_.size()) {
    MS_LOG(WARNING) << "current cnode: " << current_kernel_->scope_full_name();
    MS_LOG(EXCEPTION) << "invalid membuf index: " << membuf_index << ", real size: " << membuf_ptr_list_.size();
  }
}

void BestFitMemReuse::Reuse(const MemReuseUtil *mem_reuse_util_ptr) {
  MS_EXCEPTION_IF_NULL(mem_reuse_util_ptr);
  InitMemReuseInfo(mem_reuse_util_ptr);
  KernelDefPtr pre_op = nullptr;
#ifdef MEM_REUSE_DEBUG
  size_t op_num = 0;
#endif
  for (const auto &op_def_ptr : op_ptr_list_) {
    current_kernel_ = op_def_ptr;
    // releas pre_op_def
    if (pre_op != nullptr) {
      ReleasePreNodeWorkspace(pre_op.get());
    }
    MemReuseChecker::GetInstance().IsAddNewMembuf_ = false;
    // process node output tensor
    AssignNodeOutputOffset();
#ifdef MEM_REUSE_DEBUG
    MemReuseChecker::GetInstance().SetMembuInfos(op_def_ptr.get(), membuf_ptr_list_);
    if (MemReuseChecker::GetInstance().IsAddNewMembuf_) {
      MemReuseChecker::GetInstance().SetAddNewMembuInfos(op_def_ptr.get(), membuf_ptr_list_, op_num);
    }
#endif
    // deal with current op'workspace
    AssignNodeWorkspaceOffset();
    pre_op = op_def_ptr;
    // update node input tensor refcount, and membuf list status
    UpdateNodeInputAndMembuf();
    // check node output tensor which refcount is equal to zero
    if (IsRelease()) {
      ReleaseNodeUnusedOutput();
    }
#ifdef MEM_REUSE_DEBUG
    MemReuseChecker::GetInstance().SetMembuInfos(op_def_ptr.get(), membuf_ptr_list_);
    ++op_num;
#endif
  }
  MS_LOG(INFO) << "Special Tensor total size: RefInput: " << total_refinput_size
               << " RefOutput: " << total_refoutput_size << " CommReuse: " << total_comm_reuse_size;
#ifdef MEM_REUSE_DEBUG
  MemReuseChecker::GetInstance().ExportMembufInfoIR();
  MemReuseChecker::GetInstance().ExportAddNewMmebufIR();
#endif
}
}  // namespace memreuse
}  // namespace mindspore
