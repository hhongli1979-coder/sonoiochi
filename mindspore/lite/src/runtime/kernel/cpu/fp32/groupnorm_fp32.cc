/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/runtime/kernel/cpu/fp32/groupnorm_fp32.h"
#include "src/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_GroupNormFusion;
namespace {}  // namespace
namespace mindspore::kernel {
int GroupnormCPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), DIMENSION_3D);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int GroupnormCPUKernel::ReSize() {
  auto param = reinterpret_cast<GroupNormParameter *>(op_parameter_);
  MS_ASSERT(param != nullptr);
  FreeMeanAndVariance();
  auto input_shapes = in_tensors_.at(kInputIndex)->shape();

  // only NCHW is supported
  auto fmt = in_tensors_.at(kInputIndex)->format();
  CHECK_NOT_EQUAL_RETURN(fmt, NCHW);

  auto in_n_dim = input_shapes.size();
  CHECK_LESS_RETURN(in_n_dim, 1);

  param->unit_ = in_tensors_.at(kInputIndex)->Height() * in_tensors_.at(kInputIndex)->Width();
  param->batch_ = in_tensors_.at(kInputIndex)->Batch();
  param->channel_ = in_tensors_.at(kInputIndex)->Channel();
  return MallocMeanAndVariance();
}

void GroupnormCPUKernel::FreeMeanAndVariance() {
  if (mean_ != nullptr) {
    free(mean_);
    mean_ = nullptr;
  }
  if (variance_ != nullptr) {
    free(variance_);
    variance_ = nullptr;
  }
}

int GroupnormCPUKernel::MallocMeanAndVariance() {
  auto param = reinterpret_cast<GroupNormParameter *>(op_parameter_);
  MS_ASSERT(param != nullptr);
  CHECK_EQUAL_RETURN(param->num_groups_, 0);
  size_t mean_var_elem_num = param->num_groups_;  //  ch_num / param->num_groups_;
  CHECK_LESS_RETURN(MAX_MALLOC_SIZE, mean_var_elem_num * sizeof(float));
  CHECK_LESS_RETURN(MAX_MALLOC_SIZE, mean_var_elem_num * sizeof(float));
  mean_ = reinterpret_cast<float *>(malloc(mean_var_elem_num * sizeof(float)));
  variance_ = reinterpret_cast<float *>(malloc(mean_var_elem_num * sizeof(float)));
  if (mean_ == nullptr || variance_ == nullptr) {
    MS_LOG(ERROR) << "Memory allocation failed";
    FreeMeanAndVariance();
    return RET_ERROR;
  }
  return RET_OK;
}

int GroupNormRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  CHECK_NULL_RETURN(cdata);
  auto kernel = reinterpret_cast<GroupnormCPUKernel *>(cdata);
  auto ret = kernel->DoExecute(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "BatchnormRun error task_id[" << task_id << "] error_code[" << ret << "]";
  }
  return ret;
}

int GroupnormCPUKernel::Run() {
  auto ret = ParallelLaunch(this->ms_context_, GroupNormRun, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "GroupnormRun error error_code[" << ret << "]";
  }
  return ret;
}

int GroupnormCPUKernel::DoExecute(int task_id) {
  auto param = reinterpret_cast<GroupNormParameter *>(op_parameter_);
  MS_ASSERT(param != nullptr);
  auto in_data = reinterpret_cast<float *>(in_tensors_.at(kInputIndex)->data());
  CHECK_NULL_RETURN(in_data);
  auto in_scale = reinterpret_cast<float *>(in_tensors_.at(kWeightIndex)->data());
  CHECK_NULL_RETURN(in_scale);
  auto in_shift = reinterpret_cast<float *>(in_tensors_.at(kBiasIndex)->data());
  CHECK_NULL_RETURN(in_shift);
  auto out_data = reinterpret_cast<float *>(out_tensors_.at(kOutputIndex)->data());
  CHECK_NULL_RETURN(out_data);
  GroupNormFp32(in_data, in_scale, in_shift, mean_, variance_, param, task_id, out_data);
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_GroupNormFusion, LiteKernelCreator<GroupnormCPUKernel>)
}  // namespace mindspore::kernel
