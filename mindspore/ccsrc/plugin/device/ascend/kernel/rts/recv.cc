/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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
#include <chrono>

#include "plugin/device/ascend/kernel/rts/recv.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"

#include "runtime/hardware/device_context.h"
#include "runtime/device/res_manager/utils/utils.h"
#include "runtime/device/res_manager/hal_res_manager.h"

namespace mindspore {
namespace kernel {

RecvKernel::~RecvKernel() {}

bool RecvKernel::Init(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  auto primitive = common::AnfAlgo::GetCNodePrimitive(anf_node);
  MS_EXCEPTION_IF_NULL(primitive);
  if (!common::AnfAlgo::HasNodeAttr(kAttrEventId, anf_node->cast<CNodePtr>())) {
    MS_LOG(INTERNAL_EXCEPTION) << "RecvKernel has no attr kAttrEventId";
  }
  event_id_ = GetValue<uint32_t>(primitive->GetAttr(kAttrEventId));
  record_stream_id_ = GetValue<uint32_t>(primitive->GetAttr(kAttrRecordEventStream));

  if (common::AnfAlgo::HasNodeAttr(kAttrWaitEvent, anf_node->cast<CNodePtr>())) {
    event_ = reinterpret_cast<aclrtEvent>(GetValue<uintptr_t>(primitive->GetAttr(kAttrWaitEvent)));
  }
  show_time_ = common::AnfAlgo::HasNodeAttr("show_time", anf_node->cast<CNodePtr>());

  if (show_time_) {
    show_scope_ = common::AnfAlgo::GetNodeAttr<std::string>(anf_node->cast<CNodePtr>(), "ShowScope");
    show_debug_string_ = common::AnfAlgo::GetNodeAttr<std::string>(anf_node->cast<CNodePtr>(), "ShowDebugString");
    show_abstract_ = common::AnfAlgo::GetNodeAttr<std::string>(anf_node->cast<CNodePtr>(), "ShowAbstract");
    show_remote_node_ = common::AnfAlgo::GetNodeAttr<std::string>(anf_node->cast<CNodePtr>(), "ShowRemoteNodeScope");
    show_before_execution_ = common::AnfAlgo::GetNodeAttr<std::string>(anf_node->cast<CNodePtr>(), "ShowBeforeExecution");
  }

  MS_LOG(INFO) << "recv op event_id_: " << event_id_ << ", record_stream_id_ : " << record_stream_id_ << ".";
  return true;
}

bool RecvKernel::Launch(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &,
                        const std::vector<KernelTensor *> &, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(event_);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (!show_time_) {
    auto status = CALL_ASCEND_API(aclrtStreamWaitEvent, stream_ptr, event_);
    if (status != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Recv aclrtStreamWaitEvent failed!";
      return false;
    }
    return true;
  }

  auto show_scope = show_scope_;
  auto show_debug_string = show_debug_string_;
  auto show_abstract = show_abstract_;
  auto show_before_execution = show_before_execution_;
  auto show_remote_node = show_remote_node_;

  auto start_time = std::chrono::high_resolution_clock::now();
  device::CallbackFunc callback_func = [start_time, show_scope, show_debug_string, show_abstract,
                                        show_before_execution, show_remote_node]() {
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    MS_LOG(ERROR) << "##################### Recv time info";
    MS_LOG(ERROR) << "1. wait time: " << duration.count()
                  << "2. scope: " << show_scope
                  << "3. debug string: " << show_debug_string
                  << "4. abstract: " << show_abstract
                  << "5. remote node scope: " << show_remote_node
                  << "6. is before execution: " << show_before_execution;
  };

  auto status = CALL_ASCEND_API(aclrtStreamWaitEvent, stream_ptr, event_);
  if (status != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Recv aclrtStreamWaitEvent failed!";
    return false;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device::ResKey res_key{device::GetDeviceTypeByName(device_name), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);
  auto stream_id = device::ascend::AscendStreamMng::GetInstance().GetStreamId(stream_ptr);
  auto callback_ret = res_manager->LaunchCallback(callback_func, stream_id);
  if (!callback_ret) {
    MS_LOG(EXCEPTION) << "Recv show time callback failed";
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
