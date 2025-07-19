/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "plugin/ascend/res_manager/error_manager/ascend_error_manager.h"
#include <mutex>
#include "plugin/ascend/res_manager/symbol_interface/symbol_utils.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_rt_symbol.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace tools {
namespace ascend {
namespace {
SNAPSHOT_MANAGER_REG(kAscendDevice, AscendSnapshotMgr);
}  // namespace

AscendSnapshotMgrPtr AscendSnapshotMgr::GetInstance() {
  auto instance = SnapshotMgr::GetInstance(kAscendDevice);
  MS_EXCEPTION_IF_NULL(instance);
  AscendSnapshotMgrPtr ptr_inst = std::dynamic_pointer_cast<AscendSnapshotMgr>(instance);
  if (ptr_inst->async_copy_event_ != nullptr) {
    return ptr_inst;
  }

  static std::mutex mtx;
  std::lock_guard<std::mutex> gurad(mtx);
  if (ptr_inst->async_copy_event_ == nullptr) {
    if (CALL_ASCEND_API(aclrtCreateEvent, &ptr_inst->async_copy_event_) != ACL_SUCCESS) {
      MS_LOG(EXCEPTION) << "Create async event failed";
    }
  }

  return ptr_inst;
}

AscendSnapshotMgr::~AscendSnapshotMgr() { (void)CALL_ASCEND_API(aclrtDestroyEvent, async_copy_event_); }

void AscendSnapshotMgr::RecordEvent(aclrtStream stream) {
  aclError ret = CALL_ASCEND_API(aclrtRecordEvent, async_copy_event_, stream);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call aclrtRecordEvent failed, error code is " << ret;
  }
}

void AscendSnapshotMgr::ResetEvent(aclrtStream stream) {
  aclError ret = CALL_ASCEND_API(aclrtResetEvent, async_copy_event_, stream);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call aclrtResetEvent failed, error code is " << ret;
  }
}

void AscendSnapshotMgr::StreamWaitEvent(aclrtStream stream) {
  aclError ret = CALL_ASCEND_API(aclrtStreamWaitEvent, stream, async_copy_event_);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call aclrtStreamWaitEvent failed, error code is " << ret;
  }
}
}  // namespace ascend
}  // namespace tools
}  // namespace mindspore
