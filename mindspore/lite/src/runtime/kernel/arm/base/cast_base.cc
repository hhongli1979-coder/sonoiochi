/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "src/runtime/kernel/arm/base/cast_base.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/tensor.h"
#include "nnacl/op_base.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Cast;

namespace mindspore::kernel {
namespace {
int CastBaseRun(void *cdata, int task_id) {
  if (cdata == nullptr) {
    MS_LOG(ERROR) << "input cdata is nullptr!";
    return RET_ERROR;
  }

  return reinterpret_cast<CastBaseCPUKernel *>(cdata)->DoCast(task_id);
}
}  // namespace

int CastBaseCPUKernel::Init() {
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int CastBaseCPUKernel::ReSize() {
  data_num_ = in_tensors_.at(0)->ElementsNum();
  if (data_num_ == 0) {
    return RET_OK;
  }
  op_parameter_->thread_num_ = MSMIN(op_parameter_->thread_num_, static_cast<int>(data_num_));
  stride_ = UP_DIV(data_num_, op_parameter_->thread_num_);
  return RET_OK;
}

int CastFromInt32(TypeId dst_type, uint32_t offset, int data_num, void *input_data, void *output_data) {
  switch (dst_type) {
    case kNumberTypeInt64:
      Int32ToInt64(reinterpret_cast<int32_t *>(input_data) + offset, reinterpret_cast<int64_t *>(output_data) + offset,
                   data_num);
      break;
    case kNumberTypeFloat32:
      Int32ToFloat32(reinterpret_cast<int32_t *>(input_data) + offset, reinterpret_cast<float *>(output_data) + offset,
                     data_num);
      break;
#ifdef ENABLE_ARM64
    case kNumberTypeFloat16:
      Int32ToFloat16(reinterpret_cast<int32_t *>(input_data) + offset,
                     reinterpret_cast<float16_t *>(output_data) + offset, data_num);
      break;
#endif
    default:
      MS_LOG(ERROR) << "Unsupported type cast: from " << kNumberTypeInt32 << " to " << dst_type;
      return RET_ERROR;
  }
  return RET_OK;
}

int CastFromBool(TypeId dst_type, uint32_t offset, int data_num, void *input_data, void *output_data) {
  switch (dst_type) {
    case kNumberTypeFloat32:
      BoolToFloat32(reinterpret_cast<bool *>(input_data) + offset, reinterpret_cast<float *>(output_data) + offset,
                    data_num);
      break;
    case kNumberTypeInt32:
      BoolToInt32(reinterpret_cast<bool *>(input_data) + offset, reinterpret_cast<int32_t *>(output_data) + offset,
                  data_num);
      break;
#ifdef ENABLE_ARM64
    case kNumberTypeFloat16:
      BoolToFloat16(reinterpret_cast<bool *>(input_data) + offset, reinterpret_cast<float16_t *>(output_data) + offset,
                    data_num);
      break;
#endif
    default:
      MS_LOG(ERROR) << "Unsupported type cast: from " << kNumberTypeBool << " to " << dst_type;
      return RET_ERROR;
  }
  return RET_OK;
}

int CastFromUInt8(TypeId dst_type, uint32_t offset, int data_num, void *input_data, void *output_data) {
  switch (dst_type) {
    case kNumberTypeFloat32:
      Uint8ToFloat32(reinterpret_cast<uint8_t *>(input_data) + offset, reinterpret_cast<float *>(output_data) + offset,
                     data_num);
      break;
#ifdef ENABLE_ARM64
    case kNumberTypeFloat16:
      Uint8ToFloat16(reinterpret_cast<uint8_t *>(input_data) + offset,
                     reinterpret_cast<float16_t *>(output_data) + offset, data_num);
      break;
#endif
    default:
      MS_LOG(ERROR) << "Unsupported type cast: from " << kNumberTypeUInt8 << " to " << dst_type;
      return RET_ERROR;
  }
  return RET_OK;
}

int CastFromFloat16(TypeId dst_type, uint32_t offset, int data_num, void *input_data, void *output_data) {
  switch (dst_type) {
    case kNumberTypeFloat32:
      Fp16ToFloat32(reinterpret_cast<uint16_t *>(input_data) + offset, reinterpret_cast<float *>(output_data) + offset,
                    data_num);
      break;
    default:
      MS_LOG(ERROR) << "Unsupported type cast: from " << kNumberTypeFloat16 << " to " << dst_type;
      return RET_ERROR;
  }
  return RET_OK;
}

int CastBaseCPUKernel::DoCast(int thread_id) {
  auto input = in_tensors_.at(0);
  int data_num = MSMIN(stride_, data_num_ - thread_id * stride_);
  if (data_num <= 0) {
    return RET_OK;
  }
  int ret;
  auto offset = thread_id * stride_;
  auto output = out_tensors_.at(0);
  auto output_data = output->data_c();
  MS_ASSERT(output_data != nullptr);
  auto input_data_type = input->data_type();
  auto output_data_type = output->data_type();
  if (input_data_type == output_data_type) {
    auto data_len = lite::DataTypeSize(input_data_type);
    memcpy(reinterpret_cast<char *>(output_data) + offset * data_len,
           reinterpret_cast<char *>(input->data_c()) + offset * data_len, data_num * data_len);
    return RET_OK;
  }
  switch (input_data_type) {
    case kNumberTypeInt32: {
      ret = CastFromInt32(output_data_type, offset, data_num, input->data_c(), output_data);
      break;
    }
    case kNumberTypeBool: {
      ret = CastFromBool(output_data_type, offset, data_num, input->data_c(), output_data);
      break;
    }
    case kNumberTypeUInt8: {
      ret = CastFromUInt8(output_data_type, offset, data_num, input->data_c(), output_data);
      break;
    }
    case kNumberTypeFloat16: {
      ret = CastFromFloat16(output_data_type, offset, data_num, input->data_c(), output_data);
      break;
    }
    default:
      MS_LOG(ERROR) << "Unsupported type cast: from " << input_data_type << " to " << output_data_type;
      return RET_ERROR;
  }
  return ret;
}

int CastBaseCPUKernel::Run() {
  if (data_num_ == 0) {
    return RET_OK;
  }
  return ParallelLaunch(this->context_->thread_pool_, CastBaseRun, this, op_parameter_->thread_num_);
}

REG_KERNEL(kCPU, kNumberTypeUInt8, PrimitiveType_Cast, LiteKernelCreator<CastBaseCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_Cast, LiteKernelCreator<CastBaseCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_Cast, LiteKernelCreator<CastBaseCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeBool, PrimitiveType_Cast, LiteKernelCreator<CastBaseCPUKernel>)
#ifndef ENABLE_ARM
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_Cast, LiteKernelCreator<CastBaseCPUKernel>)
#endif
}  // namespace mindspore::kernel
