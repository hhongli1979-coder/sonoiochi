/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.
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
#include "invert_permutation.h"

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "kernel_log.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 1;
const char *const kInvertPermutation = "InvertPermutation";
const int64_t kParallelDataNums = 64 * 1024;
}  // namespace

namespace aicpu {
uint32_t InvertPermutation::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(
      NormalCheck(ctx, kInputNum, kOutputNum),
      "InvertPermutation check input and output number failed.");
  Tensor *x = ctx.Input(0);
  int32_t dims = x->GetTensorShape()->GetDims();
  KERNEL_CHECK_FALSE((dims == 1), KERNEL_STATUS_PARAM_INVALID,
                     "InvertPermutation input dim need 1D, but get %d.", dims);
  int64_t num = x->NumElements();
  KERNEL_CHECK_FALSE((num >= 0), KERNEL_STATUS_INNER_ERROR,
                     "InvertPermutation get the num of input elements faild.");

  auto data_type = x->GetDataType();
  switch (data_type) {
    case (DT_INT32):
      return InvertPermutationCompute<int32_t>(x, num, ctx);
    case (DT_INT64):
      return InvertPermutationCompute<int64_t>(x, num, ctx);
    default:
      KERNEL_LOG_ERROR("InvertPermutation kernel data type [%s] not support.",
                       DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
}

template <typename T>
uint32_t InvertPermutation::InvertPermutationCompute(Tensor *x, int64_t num,
                                                     CpuKernelContext &ctx) {
  T *x_addrs = reinterpret_cast<T *>(x->GetData());
  T *y_addrs = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  size_t total = static_cast<uint64_t>(num);
  for (size_t i = 0; i < total; i++) {
    y_addrs[i] = -1;
  }
  if (total < kParallelDataNums) {
    for (size_t i = 0; i < total; i++) {
      const T data_ith = x_addrs[i];
      KERNEL_CHECK_FALSE((data_ith >= 0 && data_ith < static_cast<T>(total)),
                         KERNEL_STATUS_PARAM_INVALID,
                         "%d is not between 0 and %zu.", data_ith, total);
      KERNEL_CHECK_FALSE((y_addrs[data_ith] == -1), KERNEL_STATUS_PARAM_INVALID,
                         "%d is duplicated in the input.", data_ith);
      y_addrs[data_ith] = i;
    }
  } else {
    int64_t max_core_num = 1;
    int64_t cpu_num = aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum;
    max_core_num = std::max(max_core_num, cpu_num);
    auto shard_invert_permutation = [&](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        const T data_ith = x_addrs[i];
        KERNEL_CHECK_FALSE((data_ith >= 0 && data_ith < static_cast<T>(num)),
                           KERNEL_STATUS_PARAM_INVALID,
                           "%d is not between 0 and %ld.", data_ith, num);
        KERNEL_CHECK_FALSE((y_addrs[data_ith] == -1),
                           KERNEL_STATUS_PARAM_INVALID,
                           "%d is duplicated in the input.", data_ith);
        y_addrs[data_ith] = i;
      }
      return KERNEL_STATUS_OK;
    };
    KERNEL_HANDLE_ERROR(
        CpuKernelUtils::ParallelFor(ctx, num, num / max_core_num,
                                    shard_invert_permutation),
        "InvertPermutation Compute failed.");
  }

  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kInvertPermutation, InvertPermutation);
}  // namespace aicpu