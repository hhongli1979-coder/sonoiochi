/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#ifdef SUPPORT_NNIE_RT
#include "src/runtime/kernel/arm/fp32/custom_fp32.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/runtime/runtime_api.h"
#include "include/errorcode.h" Nb
#include "src/runtime/agent/nnie/nnie_manager.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Custom;

namespace mindspore::kernel {
#ifdef SUPPORT_NNIE_RT
bool CustomCPUKernel::load_model_ = false;

int CustomCPUKernel::run_seg_ = 0;
#endif

int CustomCPUKernel::Init() {
#ifdef SUPPORT_NNIE_RT
  if (!load_model_) {
    if (mindspore::lite::NNIEManager::GetInstance()->Init(
          reinterpret_cast<char *>(in_tensors_[in_tensors_.size() - 1]->data_c()),
          in_tensors_[in_tensors_.size() - 1]->ElementsNum())) {
      MS_LOG(ERROR) << "Load WK Model Fail.";
      return RET_ERROR;
    }
    load_model_ = true;
  }
#endif
  return RET_OK;
}

int CustomCPUKernel::ReSize() { return RET_OK; }

int CustomCPUKernel::Run() {
#ifdef SUPPORT_NNIE_RT
  if (mindspore::lite::NNIEManager::GetInstance()->FillData(in_tensors_, run_seg_)) {
    MS_LOG(ERROR) << "Fail Fill Data.";
    return RET_ERROR;
  }

  if (mindspore::lite::NNIEManager::GetInstance()->Run(out_tensors_, run_seg_)) {
    MS_LOG(ERROR) << "Fail WK Run.";
    return RET_ERROR;
  }
  run_seg_++;
#endif
  return RET_OK;
}

CustomCPUKernel::~CustomCPUKernel() {
#ifdef SUPPORT_NNIE_RT
  if (load_model_) {
    mindspore::lite::NNIEManager::GetInstance()->Release();
    load_model_ = false;
  }
#endif
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Custom, LiteKernelCreator<CustomCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_Custom, LiteKernelCreator<CustomCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeUInt8, PrimitiveType_Custom, LiteKernelCreator<CustomCPUKernel>)
}  // namespace mindspore::kernel
#endif
