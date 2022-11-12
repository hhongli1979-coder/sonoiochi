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

#include "fills.h"

#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kFillsInputNum = 1;
const uint32_t kFillsOutputNum = 1;
const int64_t kParallelDivision = 8 * 1024;
const int64_t kParallelDivisionMid = 32 * 1024;
const char *kFills = "Fills";
}  // namespace

namespace aicpu {
template <class T>
uint32_t GetValueFromVariousTypes(CpuKernelContext &ctx, T &value) {
  float raw_value = ctx.GetAttr("value")->GetFloat();
  double rv_double = static_cast<double>(raw_value);
  if (rv_double < static_cast<double>(std::numeric_limits<T>::lowest()) ||
      rv_double > static_cast<double>(std::numeric_limits<T>::max())) {
    KERNEL_LOG_ERROR("[Fills] value is out of range: %f", rv_double);
    return KERNEL_STATUS_PARAM_INVALID;
  }
  value = static_cast<T>(raw_value);
  return KERNEL_STATUS_OK;
}

template <class T>
uint32_t FillsCompute(CpuKernelContext &ctx) {
  Tensor *input = ctx.Input(kFirstInputIndex);
  Tensor *output = ctx.Output(kFirstOutputIndex);
  T *output_ptr = reinterpret_cast<T *>(output->GetData());
  auto input_type = input->GetDataType();
  T value = static_cast<T>(0);
  KERNEL_CHECK_FALSE(
      GetValueFromVariousTypes<T>(ctx, value) == KERNEL_STATUS_OK,
      KERNEL_STATUS_PARAM_INVALID,
      "[Fills] value cannot be safely converted to target "
      "type %s without overflow",
      DTypeStr(input_type).c_str());
  int64_t data_num = output->NumElements();
  auto fills_shard = [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; ++i) {
      output_ptr[i] = value;
    }
  };

  if (data_num >= kParallelDivision) {
    uint32_t min_core_num = 1;
    uint32_t max_core_num = std::max(
        min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

    if (data_num <= kParallelDivisionMid) {
      max_core_num = std::min(max_core_num, 4U);  // up to 4 cpu cores
    }
    if (max_core_num > data_num) {
      max_core_num = data_num;
    }
    if (max_core_num == 0) {
      KERNEL_LOG_ERROR("[Fills] max_core_num is 0");
      return KERNEL_STATUS_PARAM_INVALID;
    }
    KERNEL_HANDLE_ERROR(
        CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num,
                                    fills_shard),
        "Fills Compute failed.")
  } else {
    fills_shard(0, data_num);
  }
  return KERNEL_STATUS_OK;
}

uint32_t FillsCpuKernel::Compute(CpuKernelContext &ctx) {
  const std::vector<std::string> required_attrs = {"value"};
  KERNEL_HANDLE_ERROR(
      NormalCheck(ctx, kFillsInputNum, kFillsOutputNum, required_attrs),
      "[Fills] check input_num, output_num and required_attrs failed!");
  Tensor *input = ctx.Input(kFirstInputIndex);
  Tensor *output = ctx.Output(kFirstOutputIndex);
  KERNEL_CHECK_FALSE(input->GetDataType() == output->GetDataType(),
                     KERNEL_STATUS_PARAM_INVALID,
                     "[Fills] input and output data type should be the same");
  auto data_type = ctx.Input(kFirstInputIndex)->GetDataType();
  switch (data_type) {
    case DT_DOUBLE:
      return FillsCompute<double>(ctx);
    case DT_FLOAT16:
      return FillsCompute<Eigen::half>(ctx);
    case DT_FLOAT:
      return FillsCompute<float>(ctx);
    case DT_INT16:
      return FillsCompute<int16_t>(ctx);
    case DT_INT32:
      return FillsCompute<int32_t>(ctx);
    case DT_INT64:
      return FillsCompute<int64_t>(ctx);
    case DT_BOOL:
      return FillsCompute<bool>(ctx);
    default:
      KERNEL_LOG_ERROR("[Fills] Unsupported data type: %s",
                       DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kFills, FillsCpuKernel);
}  // namespace aicpu
