/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
#include "relu_grad.h"
#include <string.h>
#include <algorithm>
#include "Eigen/Dense"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 2;
const char *kReluGrad = "ReluGrad";
const int64_t kParallelDataNum = 15 * 1024;
const int64_t kParallelDataNumMid = 510 * 1024;

#define RELUGRAD_COMPUTE_CASE(DTYPE, TYPE, CTX)            \
  case (DTYPE): {                                          \
    uint32_t result = ReluGradPartCompute<TYPE>(CTX);      \
    if (result != KERNEL_STATUS_OK) {                      \
      KERNEL_LOG_ERROR("ReluGrad kernel compute failed."); \
      return result;                                       \
    }                                                      \
    break;                                                 \
  }
}  // namespace

namespace aicpu {
uint32_t ReluGradCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "[%s] check input and output failed.", kReluGrad);
  KERNEL_HANDLE_ERROR(ReluGradCheck(ctx), "ReluGrad check params failed.");
  auto data_type = ctx.Input(0)->GetDataType();
  switch (data_type) {
    RELUGRAD_COMPUTE_CASE(DT_INT8, int8_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_INT16, int16_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_INT32, int32_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_INT64, int64_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT32, uint32_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT64, uint64_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    RELUGRAD_COMPUTE_CASE(DT_FLOAT, float, ctx)
    RELUGRAD_COMPUTE_CASE(DT_DOUBLE, double, ctx)
    default:
      KERNEL_LOG_ERROR("ReluGrad kernel data type [%s] not support.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }

  return KERNEL_STATUS_OK;
}

uint32_t ReluGradCpuKernel::ReluGradCheck(CpuKernelContext &ctx) {
  // the non null of input_0, input_1, output has been verified in NormalCheck
  Tensor *input_0 = ctx.Input(0);
  Tensor *input_1 = ctx.Input(1);
  Tensor *output = ctx.Output(0);
  DataType input0_type = input_0->GetDataType();
  DataType input1_type = input_1->GetDataType();
  KERNEL_CHECK_FALSE((input0_type == input1_type), KERNEL_STATUS_PARAM_INVALID,
                     "The data type of input0 [%s] need be same with "
                     "input1 [%s].",
                     DTypeStr(input0_type).c_str(), DTypeStr(input1_type).c_str())
  auto input0_shape = input_0->GetTensorShape()->GetDimSizes();
  auto input1_shape = input_1->GetTensorShape()->GetDimSizes();
  auto output_shape = output->GetTensorShape()->GetDimSizes();
  KERNEL_CHECK_FALSE(((input0_shape == input1_shape) && (input1_shape == output_shape)), KERNEL_STATUS_PARAM_INVALID,
                     "The data shape of input0 [%llu] need be same with "
                     "input1 [%llu].",
                     input0_shape, input1_shape)
  KERNEL_LOG_DEBUG(
    "ReluGradCpuKernel[%s], input0: size[%llu];"
    "input1: size[%llu], output: size[%llu].",
    ctx.GetOpType().c_str(), input_0->GetDataSize(), input_1->GetDataSize(), output->GetDataSize());

  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ReluGradCpuKernel::ReluGradPartCompute(CpuKernelContext &ctx) {
  auto input0_data = static_cast<T *>(ctx.Input(0)->GetData());
  auto input1_data = static_cast<T *>(ctx.Input(1)->GetData());
  auto output_y = static_cast<T *>(ctx.Output(0)->GetData());
  uint32_t data_num = ctx.Input(0)->NumElements();
  uint32_t min_core_num = 1;
  uint32_t max_core_num = 1;
  if (data_num >= kParallelDataNum) {
    max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

    if (data_num < kParallelDataNumMid) {
      max_core_num = std::min(max_core_num, 4U);
    }

    auto shared_relu_grad = [&](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        *(output_y + i) = (*(input1_data + i) > T(0)) ? *(input0_data + i) : static_cast<T>(0);
      }
    };
    if (max_core_num == 0) {
      KERNEL_LOG_ERROR("max_core_num could not be 0.");
    }
    CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shared_relu_grad);
  } else {
    for (size_t i = 0; i < data_num; i++) {
      *(output_y + i) = (*(input1_data + i) > T(0)) ? *(input0_data + i) : static_cast<T>(0);
    }
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kReluGrad, ReluGradCpuKernel);
}  // namespace aicpu/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
#include "relu_grad.h"
#include <string.h>
#include <algorithm>
#include "Eigen/Dense"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 2;
const char *kReluGrad = "ReluGrad";
const int64_t kParallelDataNum = 15 * 1024;
const int64_t kParallelDataNumMid = 510 * 1024;

#define RELUGRAD_COMPUTE_CASE(DTYPE, TYPE, CTX)            \
  case (DTYPE): {                                          \
    uint32_t result = ReluGradPartCompute<TYPE>(CTX);      \
    if (result != KERNEL_STATUS_OK) {                      \
      KERNEL_LOG_ERROR("ReluGrad kernel compute failed."); \
      return result;                                       \
    }                                                      \
    break;                                                 \
  }
}  // namespace

namespace aicpu {
uint32_t ReluGradCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "[%s] check input and output failed.", kReluGrad);
  KERNEL_HANDLE_ERROR(ReluGradCheck(ctx), "ReluGrad check params failed.");
  auto data_type = ctx.Input(0)->GetDataType();
  switch (data_type) {
    RELUGRAD_COMPUTE_CASE(DT_INT8, int8_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_INT16, int16_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_INT32, int32_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_INT64, int64_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT32, uint32_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_UINT64, uint64_t, ctx)
    RELUGRAD_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    RELUGRAD_COMPUTE_CASE(DT_FLOAT, float, ctx)
    RELUGRAD_COMPUTE_CASE(DT_DOUBLE, double, ctx)
    default:
      KERNEL_LOG_ERROR("ReluGrad kernel data type [%s] not support.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }

  return KERNEL_STATUS_OK;
}

uint32_t ReluGradCpuKernel::ReluGradCheck(CpuKernelContext &ctx) {
  // the non null of input_0, input_1, output has been verified in NormalCheck
  Tensor *input_0 = ctx.Input(0);
  Tensor *input_1 = ctx.Input(1);
  Tensor *output = ctx.Output(0);
  DataType input0_type = input_0->GetDataType();
  DataType input1_type = input_1->GetDataType();
  KERNEL_CHECK_FALSE((input0_type == input1_type), KERNEL_STATUS_PARAM_INVALID,
                     "The data type of input0 [%s] need be same with "
                     "input1 [%s].",
                     DTypeStr(input0_type).c_str(), DTypeStr(input1_type).c_str())
  auto input0_shape = input_0->GetTensorShape()->GetDimSizes();
  auto input1_shape = input_1->GetTensorShape()->GetDimSizes();
  auto output_shape = output->GetTensorShape()->GetDimSizes();
  KERNEL_CHECK_FALSE(((input0_shape == input1_shape) && (input1_shape == output_shape)), KERNEL_STATUS_PARAM_INVALID,
                     "The data shape of input0 [%llu] need be same with "
                     "input1 [%llu].",
                     input0_shape, input1_shape)
  KERNEL_LOG_DEBUG(
    "ReluGradCpuKernel[%s], input0: size[%llu];"
    "input1: size[%llu], output: size[%llu].",
    ctx.GetOpType().c_str(), input_0->GetDataSize(), input_1->GetDataSize(), output->GetDataSize());

  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ReluGradCpuKernel::ReluGradPartCompute(CpuKernelContext &ctx) {
  auto input0_data = static_cast<T *>(ctx.Input(0)->GetData());
  auto input1_data = static_cast<T *>(ctx.Input(1)->GetData());
  auto output_y = static_cast<T *>(ctx.Output(0)->GetData());
  uint32_t data_num = ctx.Input(0)->NumElements();
  uint32_t min_core_num = 1;
  uint32_t max_core_num = 1;
  if (data_num >= kParallelDataNum) {
    max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

    if (data_num < kParallelDataNumMid) {
      max_core_num = std::min(max_core_num, 4U);
    }

    auto shared_relu_grad = [&](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        *(output_y + i) = (*(input1_data + i) > T(0)) ? *(input0_data + i) : static_cast<T>(0);
      }
    };
    if (max_core_num == 0) {
      KERNEL_LOG_ERROR("max_core_num could not be 0.");
    }
    CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shared_relu_grad);
  } else {
    for (size_t i = 0; i < data_num; i++) {
      *(output_y + i) = (*(input1_data + i) > T(0)) ? *(input0_data + i) : static_cast<T>(0);
    }
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kReluGrad, ReluGradCpuKernel);
}  // namespace aicpu
