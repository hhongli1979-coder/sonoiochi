/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/rts/swap.h"

#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "runtime/device/gsm/swap_manager.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace kernel {

void Swap::GetSwapKey(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  auto cnode = anf_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (!cnode->HasAttr(kAttrSwapKey)) {
    MS_LOG(INTERNAL_EXCEPTION) << "SwapOut node has no attr kAttrSwapKey. Node: " << anf_node->fullname_with_scope();
  }

  auto value = cnode->GetAttr(kAttrSwapKey);
  if (value->isa<Int64Imm>()) {
    swap_key_.emplace_back(value->cast<Int64ImmPtr>()->value());
  } else if (value->isa<ValueTuple>()) {
    auto value_tuple = value->cast<ValueTuplePtr>();
    for (size_t i = 0; i < value_tuple->size(); ++i) {
      if (!(*value_tuple)[i]->isa<Int64Imm>()) {
        MS_LOG(INTERNAL_EXCEPTION) << anf_node->fullname_with_scope() << ": The value of " << kAttrSwapKey << "["
                                   << value_tuple->ToString() << "] is not a int64_t or a tuple of int64_t.";
      }
      swap_key_.emplace_back((*value_tuple)[i]->cast<Int64ImmPtr>()->value());
    }
  } else {
    MS_LOG(INTERNAL_EXCEPTION) << anf_node->fullname_with_scope() << ": The value of " << kAttrSwapKey << "["
                               << value->ToString() << "] is not a int64_t or a tuple of int64_t.";
  }
}

void Swap::GetSwapTemporarily(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  auto cnode = anf_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (!cnode->HasAttr(kAttrSwapTemporarily)) {
    MS_LOG(INTERNAL_EXCEPTION) << "SwapOut node has no attr kAttrSwapTemporarily. Node: "
                               << anf_node->fullname_with_scope();
  }

  auto value = cnode->GetAttr(kAttrSwapTemporarily);
  if (value->isa<BoolImm>()) {
    swap_temporarily_.emplace_back(value->cast<BoolImmPtr>()->value());
  } else if (value->isa<ValueTuple>()) {
    auto value_tuple = value->cast<ValueTuplePtr>();
    for (size_t i = 0; i < value_tuple->size(); ++i) {
      if (!(*value_tuple)[i]->isa<BoolImm>()) {
        MS_LOG(INTERNAL_EXCEPTION) << anf_node->fullname_with_scope() << ": The value of " << kAttrSwapTemporarily << "["
                                   << value_tuple->ToString() << "] is not a bool or a tuple of bool.";
      }
      swap_temporarily_.emplace_back((*value_tuple)[i]->cast<BoolImmPtr>()->value());
    }
  } else {
    MS_LOG(INTERNAL_EXCEPTION) << anf_node->fullname_with_scope() << ": The value of " << kAttrSwapTemporarily << "["
                               << value->ToString() << "] is not a bool or a tuple of bool.";
  }
}

void Swap::GetSwapSize(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  auto cnode = anf_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (!cnode->HasAttr(kAttrSwapSize)) {
    MS_LOG(INTERNAL_EXCEPTION) << "SwapOut node has no attr kAttrSwapSize. Node: "
                               << anf_node->fullname_with_scope();
  }

  auto value = cnode->GetAttr(kAttrSwapSize);
  if (value->isa<UInt64Imm>()) {
    swap_size_.emplace_back(value->cast<UInt64ImmPtr>()->value());
  } else if (value->isa<ValueTuple>()) {
    auto value_tuple = value->cast<ValueTuplePtr>();
    for (size_t i = 0; i < value_tuple->size(); ++i) {
      if (!(*value_tuple)[i]->isa<UInt64Imm>()) {
        MS_LOG(INTERNAL_EXCEPTION) << anf_node->fullname_with_scope() << ": The value of " << kAttrSwapSize << "["
                                   << value_tuple->ToString() << "] is not a bool or a tuple of bool.";
      }
      swap_size_.emplace_back((*value_tuple)[i]->cast<UInt64ImmPtr>()->value());
    }
  } else {
    MS_LOG(INTERNAL_EXCEPTION) << anf_node->fullname_with_scope() << ": The value of " << kAttrSwapSize << "["
                               << value->ToString() << "] is not a bool or a tuple of bool.";
  }
}

bool Swap::Init(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GetSwapKey(anf_node);
  GetSwapTemporarily(anf_node);
  GetSwapSize(anf_node);
  if (swap_key_.size() != swap_temporarily_.size()) {
    MS_LOG(ERROR) << "SwapInKernel " << anf_node->fullname_with_scope() << ": the size of swap key[" << swap_key_.size()
                  << "] is not equal to the size of swap temporarily[" << swap_temporarily_.size() << "]";
    return false;
  }
  if (swap_key_.size() != swap_size_.size()) {
    MS_LOG(ERROR) << "SwapInKernel " << anf_node->fullname_with_scope() << ": the size of swap key[" << swap_key_.size()
                  << "] is not equal to the size of swap size[" << swap_size_.size() << "]";
    return false;
  }
  return true;
}

device::SwapManagerPtr Swap::GetSwapManager(KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  const auto &device_name = tensor->device_name();
  const auto device_id = tensor->device_id();
  const auto device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_name, device_id});
  MS_EXCEPTION_IF_NULL(device_context);
  MS_EXCEPTION_IF_NULL(device_context->device_res_manager_);
  return device_context->device_res_manager_->swap_manager();
}
} // namespace mindspore
} // namespace kernel
