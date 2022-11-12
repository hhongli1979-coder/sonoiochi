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

#include "unique_with_counts_and_sorting.h"

#include <set>
#include <unordered_map>
#include <unordered_set>

#include "cpu_kernel_utils.h"
#include "kernel_log.h"
#include "securec.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char *kUniqueWithCountsAndSorting = "UniqueWithCountsAndSorting";
const uint32_t kInputNum = 1;

#define UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DTYPE, TYPE, CTX)        \
  case (DTYPE): {                                                            \
    uint32_t result = DoCompute<TYPE>(CTX);                                  \
    if (result != KERNEL_STATUS_OK) {                                        \
      KERNEL_LOG_ERROR("UniqueWithCountsAndSorting kernel compute failed."); \
      return result;                                                         \
    }                                                                        \
    break;                                                                   \
  }
}  // namespace

namespace aicpu {
template <typename T>
uint32_t UniqueWithCountsAndSortingCpuKernel::DoCompute(CpuKernelContext &ctx) {
  auto input = ctx.Input(0);
  auto input_shape = input->GetTensorShape();

  auto output_0 = ctx.Output(0);
  auto output_shape_0 = output_0->GetTensorShape();

  auto input_data = reinterpret_cast<T *>(input->GetData());
  auto output_data_0 = reinterpret_cast<T *>(output_0->GetData());

  int64_t data_num = input->NumElements();

  std::unordered_set<T> set(input_data, input_data + data_num);
  std::copy(set.begin(), set.end(), output_data_0);
  int64_t out_len = set.size();
  output_shape_0->SetDimSizes({out_len});

  if (sorted_) {
    std::sort(output_data_0, output_data_0 + out_len);
  }

  if (return_inverse_ || return_counts_) {
    auto output_1 = ctx.Output(1);
    auto output_shape_1 = output_1->GetTensorShape();
    output_shape_1->SetDimSizes(input_shape->GetDimSizes());

    auto output_data_1 = reinterpret_cast<int64_t *>(output_1->GetData());
    std::unordered_map<T, int64_t> inverse_map;
    inverse_map.reserve(out_len);
    for (int i = 0; i < out_len; ++i) {
      inverse_map[*(output_data_0 + i)] = i;
    }
    for (int i = 0; i < data_num; ++i) {
      *(output_data_1 + i) = inverse_map[*(input_data + i)];
    }

    if (return_counts_) {
      auto output_2 = ctx.Output(2);
      auto output_shape_2 = output_2->GetTensorShape();
      output_shape_2->SetDimSizes({out_len});

      auto output_data_2 = reinterpret_cast<int64_t *>(output_2->GetData());
      std::unordered_map<T, int64_t> counts_map;
      counts_map.reserve(out_len);
      for (int i = 0; i < out_len; ++i) {
        counts_map[*(output_data_0 + i)] = 0;
      }
      for (int i = 0; i < data_num; ++i) {
        counts_map[*(input_data + i)]++;
      }
      for (int i = 0; i < out_len; ++i) {
        *(output_data_2 + i) = counts_map[*(output_data_0 + i)];
      }
    }
  }

  return KERNEL_STATUS_OK;
}

uint32_t UniqueWithCountsAndSortingCpuKernel::ExtraParamCheck(
    CpuKernelContext &ctx) {
  Tensor *output_0 = ctx.Output(0);
  KERNEL_CHECK_NULLPTR(output_0, KERNEL_STATUS_PARAM_INVALID,
                       "Get [y] tensor failed.");
  KERNEL_CHECK_NULLPTR(output_0->GetData(), KERNEL_STATUS_PARAM_INVALID,
                       "Get [y] data failed.");
  input_type_ = ctx.Input(0)->GetDataType();
  DataType output1_type = ctx.Output(0)->GetDataType();
  KERNEL_CHECK_FALSE((input_type_ == output1_type), KERNEL_STATUS_PARAM_INVALID,
                     "The data type of input [%s] need be same with "
                     "output1 [%s].",
                     DTypeStr(input_type_).c_str(),
                     DTypeStr(output1_type).c_str());

  AttrValue *attr_return_inverse = ctx.GetAttr("return_inverse");
  return_inverse_ =
      (attr_return_inverse == nullptr) ? false : (attr_return_inverse->GetBool());
  if (return_inverse_) {
    Tensor *output_1 = ctx.Output(1);
    KERNEL_CHECK_NULLPTR(output_1, KERNEL_STATUS_PARAM_INVALID,
                         "Get [indices] tensor failed.");
    KERNEL_CHECK_NULLPTR(output_1->GetData(), KERNEL_STATUS_PARAM_INVALID,
                         "Get [indices] data failed.");
  }

  AttrValue *attr_return_counts = ctx.GetAttr("return_counts");
  return_counts_ =
      (attr_return_counts == nullptr) ? false : (attr_return_counts->GetBool());
  if (return_counts_) {
    Tensor *output_2 = ctx.Output(2);
    KERNEL_CHECK_NULLPTR(output_2, KERNEL_STATUS_PARAM_INVALID,
                         "Get [counts] tensor failed.");
    KERNEL_CHECK_NULLPTR(output_2->GetData(), KERNEL_STATUS_PARAM_INVALID,
                         "Get [counts] data failed.");
  }

  AttrValue *attr_sorted = ctx.GetAttr("sorted");
  sorted_ = (attr_sorted == nullptr) ? true : (attr_sorted->GetBool());

  return KERNEL_STATUS_OK;
}

uint32_t UniqueWithCountsAndSortingCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kDynamicOutput),
                      "Check Greater params failed.")
  KERNEL_HANDLE_ERROR(ExtraParamCheck(ctx),
                      "UniqueWithCountsAndSorting check params failed.")

  switch (input_type_) {
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_INT8, int8_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_INT16, int16_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_INT32, int32_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_INT64, int64_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_UINT32, uint32_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_UINT64, uint64_t, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_FLOAT, float, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_DOUBLE, double, ctx)
    UNIQUE_WITH_COUNTS_AND_SORTING_COMPUTE_CASE(DT_BOOL, bool, ctx)
    default:
      KERNEL_LOG_ERROR(
          "UniqueWithCountsAndSorting kernel data type [%s] not support.",
          DTypeStr(input_type_).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kUniqueWithCountsAndSorting,
                    UniqueWithCountsAndSortingCpuKernel);
}  // namespace aicpu
