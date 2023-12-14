/**
 * Copyright 2023-2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/rts/send.h"
#include "runtime/event.h"
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace kernel {
CallbackKernel::~CallbackKernel() {}

bool CallbackKernel::Init(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  auto primitive = common::AnfAlgo::GetCNodePrimitive(anf_node);
  MS_EXCEPTION_IF_NULL(primitive);
  // if (!common::AnfAlgo::HasNodeAttr(kAttrEventId, anf_node->cast<CNodePtr>())) {
  //   MS_LOG(INTERNAL_EXCEPTION) << "CallbackKernel has no attr kAttrEventId";
  // }
  // event_id_ = GetValue<uint32_t>(primitive->GetAttr(kAttrEventId));

  // if (common::AnfAlgo::HasNodeAttr(kAttrRecordEvent, anf_node->cast<CNodePtr>())) {
  //   event_ = reinterpret_cast<rtEvent_t>(GetValue<uintptr_t>(primitive->GetAttr(kAttrRecordEvent)));
  // }
  // MS_LOG(INFO) << "call back event id:" << event_id_;
  return true;
}

bool CallbackKernel::Launch(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &,
                        const std::vector<KernelTensor *> &, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(event_);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  MS_LOG(ERROR) << "Launch callback kernel";
  auto status = aclrtLaunchCallback(nullptr, nullptr, aclrtCallbackBlockType::ACL_CALLBACK_NO_BLOCK, stream_ptr);
  if (status != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Callback op aclrtRecordEvent failed!";
    return false;
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
