/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.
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
#include "cross.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <iterator>
#include <numeric>
#include <vector>
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 2;
const int64_t KNum2 = 2;
const int64_t kParallelNum = 2 * 1024;
const char *const kCross = "Cross";
const int64_t kThreeNum = 3;
#define Cross_COMPUTE_CASE(DTYPE, TYPE, CTX)                 \
  case (DTYPE): {                                            \
    uint32_t result = CrossCompute<TYPE>(CTX);               \
    if (result != static_cast<uint32_t>(KERNEL_STATUS_OK)) { \
      KERNEL_LOG_ERROR("Cross kernel compute failed.");      \
      return result;                                         \
    }                                                        \
    break;                                                   \
  }
}  // namespace

namespace aicpu {
KernelStatus CrossCpuKernel::GetDimAndCheck(const CpuKernelContext &ctx) {
  auto input1_data_shape = ctx.Input(0)->GetTensorShape();
  auto input2_data_shape = ctx.Input(1)->GetTensorShape();
  AttrValue *dim_attr = ctx.GetAttr("dim");
  if (dim_attr == nullptr) {
    for (int32_t i = 0; i < input1_data_shape->GetDims(); i++) {
      if (input1_data_shape->GetDimSize(i) == kThreeNum) {
        dim_ = i;
        break;
      }
      if (i == input1_data_shape->GetDims() - 1 &&
          input1_data_shape->GetDimSize(i) != kThreeNum) {
        KERNEL_LOG_ERROR("The size of inputs dim should be 3,but got [%d].",
                         input1_data_shape->GetDimSize(i));
        return KERNEL_STATUS_PARAM_INVALID;
      }
    }
  } else {
    dim_ = static_cast<int32_t>(dim_attr->GetInt());
  }

  if (input1_data_shape->GetDims() != input2_data_shape->GetDims()) {
    KERNEL_LOG_ERROR("The shape of two inputs must have the same size.");
    return KERNEL_STATUS_PARAM_INVALID;
  }
  for (int32_t i = 0; i < input1_data_shape->GetDims(); ++i) {
    if (input1_data_shape->GetDimSize(i) != input2_data_shape->GetDimSize(i)) {
      KERNEL_LOG_ERROR("input1 and input2 must have the same shape value.");
      return KERNEL_STATUS_PARAM_INVALID;
    }
  }
  if (dim_ < -(input1_data_shape->GetDims()) ||
      dim_ > (input1_data_shape->GetDims()) - 1) {
    KERNEL_LOG_ERROR("dim should between [%d] and [%d],but got [%d].",
                     -(input1_data_shape->GetDims()),
                     (input1_data_shape->GetDims()) - 1, dim_);
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (dim_ < 0) {
    dim_ = input1_data_shape->GetDims() + dim_;
  }
  if (input1_data_shape->GetDimSize(dim_) != kThreeNum &&
      input2_data_shape->GetDimSize(dim_) != kThreeNum) {
    KERNEL_LOG_ERROR("The size of inputs dim should be 3,but got [%d].",
                     input1_data_shape->GetDimSize(dim_));
    return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

uint32_t CrossCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                      "Cross check input and output number failed.");
  KERNEL_HANDLE_ERROR(static_cast<uint32_t>(GetDimAndCheck(ctx)),
                      "[%s] check params failed.", kCross);
  auto output_type = ctx.Output(0)->GetDataType();
  switch (output_type) {
    Cross_COMPUTE_CASE(DT_DOUBLE, double, ctx);
    Cross_COMPUTE_CASE(DT_FLOAT, float, ctx);
    Cross_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx);
    Cross_COMPUTE_CASE(DT_INT8, int8_t, ctx);
    Cross_COMPUTE_CASE(DT_INT16, int16_t, ctx);
    Cross_COMPUTE_CASE(DT_INT32, int32_t, ctx);
    Cross_COMPUTE_CASE(DT_INT64, int64_t, ctx);
    Cross_COMPUTE_CASE(DT_UINT8, uint8_t, ctx);
    Cross_COMPUTE_CASE(DT_UINT16, uint16_t, ctx);
    Cross_COMPUTE_CASE(DT_UINT32, uint32_t, ctx);
    Cross_COMPUTE_CASE(DT_UINT64, uint64_t, ctx);
    Cross_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, ctx);
    Cross_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, ctx);
    default:
      KERNEL_LOG_ERROR("Cross kernel data type [%s] not support.",
                       DTypeStr(output_type).c_str());
      return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
  }
  return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

std::vector<int64_t> CrossCpuKernel::StridesCompute(
    int64_t stride_length, std::vector<int64_t> data_dims) {
  std::vector<int64_t> stride;
  int64_t stride_tmp = 1;
  for (int64_t i = stride_length - 1; i > -1; i--) {
    (void)stride.insert(stride.begin(), stride_tmp);
    stride_tmp *= data_dims[i];
  }
  return stride;
}

void CrossCpuKernel::InitStride(const CpuKernelContext &ctx) {
  const int64_t n =
      static_cast<int64_t>(ctx.Input(0)->GetTensorShape()->GetDims());
  a_stride_ = StridesCompute(n, ctx.Input(0)->GetTensorShape()->GetDimSizes());
  b_stride_ = StridesCompute(n, ctx.Input(1)->GetTensorShape()->GetDimSizes());
  r_stride_ = StridesCompute(n, ctx.Output(0)->GetTensorShape()->GetDimSizes());
  input1_data_stride_ = a_stride_[dim_];
  input2_data_stride_ = b_stride_[dim_];
  output_data_stride_ = r_stride_[dim_];
}

template <typename T1>
void CrossCpuKernel::SetResult(const CpuKernelContext &ctx,
                               int64_t input1_data_start,
                               int64_t input2_data_start,
                               int64_t output_data_start) {
  auto input1_data_addr = reinterpret_cast<T1 *>(ctx.Input(0)->GetData());
  auto input2_data_addr = reinterpret_cast<T1 *>(ctx.Input(1)->GetData());
  auto output_data_addr = reinterpret_cast<T1 *>(ctx.Output(0)->GetData());
  output_data_addr[output_data_start] =
      input1_data_addr[input1_data_start + input1_data_stride_] *
          input2_data_addr[input2_data_start + KNum2 * input2_data_stride_] -
      input1_data_addr[input1_data_start + KNum2 * input1_data_stride_] *
          input2_data_addr[input2_data_start + input2_data_stride_];
  output_data_addr[output_data_start + output_data_stride_] =
      input1_data_addr[input1_data_start + KNum2 * input1_data_stride_] *
          input2_data_addr[input2_data_start] -
      input1_data_addr[input1_data_start] *
          input2_data_addr[input2_data_start + KNum2 * input2_data_stride_];
  output_data_addr[output_data_start + KNum2 * output_data_stride_] =
      input1_data_addr[input1_data_start] *
          input2_data_addr[input2_data_start + input2_data_stride_] -
      input1_data_addr[input1_data_start + input1_data_stride_] *
          input2_data_addr[input2_data_start];
}

template <typename T1>
void CrossCpuKernel::ParallelCompute(const CpuKernelContext &ctx, int64_t start,
                                     int64_t end) {
  auto input1_data_shape = ctx.Input(0)->GetTensorShape();
  auto input2_data_shape = ctx.Input(1)->GetTensorShape();
  auto output_data_shape = ctx.Output(0)->GetTensorShape();
  const int32_t input1_data_dim = input1_data_shape->GetDims();
  std::vector<int64_t> position_in_dims(input1_data_dim);
  int64_t index_in_curr_dim = start;
  int64_t input1_data_start = 0;
  int64_t input2_data_start = 0;
  int64_t output_data_start = 0;

  for (int32_t i = 0; i < input1_data_dim; i++) {
    if (i == dim_) {
      continue;
    }
    position_in_dims[i] = index_in_curr_dim % input1_data_shape->GetDimSize(i);
    input1_data_start +=
        (index_in_curr_dim % input1_data_shape->GetDimSize(i)) * a_stride_[i];
    input2_data_start +=
        (index_in_curr_dim % input2_data_shape->GetDimSize(i)) * b_stride_[i];
    output_data_start +=
        (index_in_curr_dim % output_data_shape->GetDimSize(i)) * r_stride_[i];
    index_in_curr_dim = index_in_curr_dim / input1_data_shape->GetDimSize(i);
  }
  while (start < end) {
    SetResult<T1>(ctx, input1_data_start, input2_data_start, output_data_start);
    start++;
    for (int i = 0; i < input1_data_dim; i++) {
      if (i == dim_) {
        continue;
      }
      position_in_dims[i]++;
      input1_data_start += a_stride_[i];
      input2_data_start += b_stride_[i];
      output_data_start += r_stride_[i];
      if (position_in_dims[i] == input1_data_shape->GetDimSize(i) &&
          i != input1_data_shape->GetDims() - 1) {
        input1_data_start -= position_in_dims[i] * a_stride_[i];
        input2_data_start -= position_in_dims[i] * b_stride_[i];
        output_data_start -= position_in_dims[i] * r_stride_[i];
        position_in_dims[i] = 0;
      } else {
        break;
      }
    }
  }
}

template <typename T1>
uint32_t CrossCpuKernel::CrossCompute(const CpuKernelContext &ctx) {
  int64_t total = ctx.Output(0)->NumElements() / 3;
  InitStride(ctx);
  auto cross_shard = [&](int64_t start, int64_t end) {
    ParallelCompute<T1>(ctx, start, end);
  };
  if (total > kParallelNum) {
    const int64_t max_core_num = std::max(
        static_cast<int64_t>(1),
        static_cast<int64_t>(aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2));
    const int64_t per_unit_size = total / std::min(total, max_core_num);
    KERNEL_HANDLE_ERROR(
        CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, cross_shard),
        "Cross compute failed");
  } else {
    cross_shard(0, total);
  }
  return static_cast<uint32_t>(KERNEL_STATUS_OK);
}
REGISTER_CPU_KERNEL(kCross, CrossCpuKernel);
}  // namespace aicpu
