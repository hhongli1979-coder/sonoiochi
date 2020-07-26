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

#include "ai_core_executor.h"

#include "framework/common/debug/log.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {
namespace ascend {
AiCoreExecutor::~AiCoreExecutor() {}
bool AiCoreExecutor::Execute() {
  if (stream_ == nullptr) {
    MS_LOG(ERROR) << "stream_ptr should not be nullptr.";
    return false;
  }
  rtL2Ctrl_t *l2ctrl = nullptr;
  if (RT_ERROR_NONE != rtKernelLaunch(stub_func_, block_dim_, args_, arg_size_, l2ctrl, stream_)) {
    MS_LOG(ERROR) << "Call runtime rtKernelLaunch error.";
    return false;
  }
  return true;
}



bool AiCoreExecutor::InferShape() {
  return false;
}

bool AiCoreExecutor::UpdateArgs() {
  if (!ComputeTiling()) {
    MS_LOG(EXCEPTION) << "Compute tiling data failed";
  }
  if (!CopyTilingToDevice()) {
    MS_LOG(EXCEPTION) << "Copy tiling to device failed";
  }
  return false;
}

bool AiCoreExecutor::ComputeTiling() {
  return false;
}
bool AiCoreExecutor::CopyTilingToDevice() {
  return false;
}

bool AiCoreExecutor::IsDynamicShape() {
  return true;
}
}
}
}