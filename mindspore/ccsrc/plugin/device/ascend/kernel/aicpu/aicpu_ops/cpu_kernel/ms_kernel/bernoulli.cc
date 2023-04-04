/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * UnBernoulli required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "bernoulli.h"

#include <time.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <iostream>
#include <random>

#include "random/philox_random_dist.h"
#include "random/random_distributions.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "utils/philox_random.h"

namespace {
const uint32_t KOUTPUTNUM = 1;
const uint32_t KINPUTNUM = 2;
const char *kBernoulli = "Bernoulli";
// when input data size is more than kParallelDataNum, use Parallel func
const int64_t kParallelDataNum = 2 * 1024;
const int64_t kParallelDataNumMid = 16 * 1024;

#define BERNOULLI_COMPUTE_CASE(DTYPE1, TYPE1, DTYPE2, CTX)                                             \
  case (DTYPE1): {                                                                                     \
    switch (DTYPE2) {                                                                                  \
      case (DT_FLOAT16): {                                                                             \
        float result = BernoulliCompute<TYPE1, Eigen::half>(CTX);                                      \
        if (result != KERNEL_STATUS_OK) {                                                              \
          KERNEL_LOG_ERROR("Bernoulli kernel compute failed.");                                        \
          return result;                                                                               \
        }                                                                                              \
        break;                                                                                         \
      }                                                                                                \
      case (DT_FLOAT): {                                                                               \
        float result = BernoulliCompute<TYPE1, float>(CTX);                                            \
        if (result != KERNEL_STATUS_OK) {                                                              \
          KERNEL_LOG_ERROR("Bernoulli kernel compute failed.");                                        \
          return result;                                                                               \
        }                                                                                              \
        break;                                                                                         \
      }                                                                                                \
      case (DT_DOUBLE): {                                                                              \
        double result = BernoulliCompute<TYPE1, double>(CTX);                                          \
        if (result != KERNEL_STATUS_OK) {                                                              \
          KERNEL_LOG_ERROR("Bernoulli kernel compute failed.");                                        \
          return result;                                                                               \
        }                                                                                              \
        break;                                                                                         \
      }                                                                                                \
      default:                                                                                         \
        KERNEL_LOG_ERROR("Bernoulli kernel input p data type [%s] not support.", DTypeStr(p).c_str()); \
        return KERNEL_STATUS_PARAM_INVALID;                                                            \
    }                                                                                                  \
    break;                                                                                             \
  }
}  // namespace

namespace aicpu {
uint32_t BernoulliCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, KINPUTNUM, KOUTPUTNUM), "Bernoulli check input and output number failed.");
  auto x = ctx.Input(0)->GetDataType();
  auto p = ctx.Input(1)->GetDataType();
  Tensor *p_tensor = ctx.Input(1);
  Tensor *input_x = ctx.Input(0);
  auto x_shape = input_x->GetTensorShape()->GetDimSizes();
  auto p_shape = p_tensor->GetTensorShape()->GetDimSizes();
  int32_t p_dims = p_tensor->GetTensorShape()->GetDims();
  int32_t x_dims = input_x->GetTensorShape()->GetDims();
  int64_t p_elements_nums = p_dims == 0 ? 1 : p_tensor->NumElements();
  if (((p_dims != 1 || p_elements_nums != 1) && p_dims != 0) && (p_dims != x_dims)) {
    KERNEL_CHECK_FALSE(p_dims == x_dims, KERNEL_STATUS_PARAM_INVALID,
                       "The shape of p is different from the shape of x.")
  } else if (p_dims == x_dims) {
    for (int i = 0; i < p_dims; i++) {
      KERNEL_CHECK_FALSE(p_shape[i] == x_shape[i], KERNEL_STATUS_PARAM_INVALID,
                         "The shape of p is different from the shape of x.")
    }
  }
  switch (x) {
    BERNOULLI_COMPUTE_CASE(DT_INT8, int8_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_INT16, int16_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_INT32, int32_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_INT64, int64_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_UINT8, uint8_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_UINT16, uint16_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_UINT32, uint32_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_UINT64, uint64_t, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_BOOL, bool, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_FLOAT16, Eigen::half, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_FLOAT, float, p, ctx)
    BERNOULLI_COMPUTE_CASE(DT_DOUBLE, double, p, ctx)
    default:
      KERNEL_LOG_ERROR("Bernoulli kernel data type [%s] not support.", DTypeStr(x).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }

  return KERNEL_STATUS_OK;
}

template <typename T, typename S>
uint32_t BernoulliCpuKernel::BernoulliCompute(CpuKernelContext &ctx) {
  const int64_t parallelLimit = 7 * 1024;

  int64_t seed = -1;
  int64_t offset = 0;
  auto attr_seed = ctx.GetAttr("seed");
  if (attr_seed != nullptr) {
    seed = attr_seed->GetInt();
  }
  auto attr_offset = ctx.GetAttr("offset");
  if (attr_offset != nullptr) {
    offset = attr_offset->GetInt();
  }

  if (seed == -1 && offset == 0) {
    seed = static_cast<int64_t>(aicpu::random::New64());
    offset = static_cast<int64_t>(aicpu::random::New64());
  }

  Tensor *input_x = ctx.Input(0);
  int64_t input_elements_nums = input_x->NumElements();
  std::vector<S> randomData(input_elements_nums);
  Tensor *p_tensor = ctx.Input(1);
  int32_t p_dims = p_tensor->GetTensorShape()->GetDims();
  int64_t p_elements_nums = p_dims == 0 ? 1 : p_tensor->NumElements();

  auto p = reinterpret_cast<S *>(ctx.Input(1)->GetData());
  if ((p_dims == 1 && p_elements_nums == 1) || p_dims == 0) {
    KERNEL_CHECK_FALSE((static_cast<double>(*p) <= 1.0 && static_cast<double>(*p) >= 0.0), KERNEL_STATUS_PARAM_INVALID,
                       "p >= 0 && p <= 1 to be true")
  } else {
    for (int i = 0; i < p_elements_nums; i++) {
      KERNEL_CHECK_FALSE((static_cast<double>(*(p + i)) <= 1.0 && static_cast<double>(*(p + i)) >= 0.0),
                         KERNEL_STATUS_PARAM_INVALID, "p >= 0 && p <= 1 to be true")
    }
  }
  Tensor *output_tensor = ctx.Output(0);
  auto output_data = reinterpret_cast<T *>(output_tensor->GetData());
  auto output_elements_nums = output_tensor->NumElements();

  random::PhiloxRandomDist<random::UniformDistribution<PhiloxRandom, S>> philoxRandomDist(seed, offset, parallelLimit);
  philoxRandomDist.DistCompute(ctx, p, randomData.data(), input_elements_nums, output_elements_nums);

  ParaCompute<T, S>(ctx, input_elements_nums, randomData.data(), output_data);

  return KERNEL_STATUS_OK;
}

template <typename T, typename S>
uint32_t BernoulliCpuKernel::ParaCompute(const CpuKernelContext &ctx, int64_t input_elements_nums, S *randomData,
                                         T *output_data) {
  if (input_elements_nums >= kParallelDataNum) {
    uint32_t min_core_num = 1;
    int64_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

    if (input_elements_nums <= kParallelDataNumMid) {
      max_core_num = std::min(max_core_num, static_cast<int64_t>(4));  // up to 4 cpu cores
    }

    if (max_core_num > input_elements_nums) {
      max_core_num = input_elements_nums;
    }

    auto sharder_uniform = [&](int64_t start, int64_t end) {
      DoCompute<T, S>(ctx, start, end, randomData, output_data);
    };
    if (max_core_num == 0) {
      KERNEL_LOG_ERROR("max_core_num could not be 0.");
    }

    KERNEL_HANDLE_ERROR(
      CpuKernelUtils::ParallelFor(ctx, input_elements_nums, input_elements_nums / max_core_num, sharder_uniform),
      "Bernoulli Compute failed.");
  } else {
    DoCompute<T, S>(ctx, 0, input_elements_nums, randomData, output_data);
  }
  return KERNEL_STATUS_OK;
}

template <typename T, typename S>
void BernoulliCpuKernel::DoCompute(const CpuKernelContext &ctx, int64_t start, int64_t end, S *randomData,
                                   T *output_data) {
  auto p = reinterpret_cast<S *>(ctx.Input(1)->GetData());
  Tensor *p_tensor = ctx.Input(1);
  Tensor *input_x = ctx.Input(0);
  auto x_shape = input_x->GetTensorShape()->GetDimSizes();
  auto p_shape = p_tensor->GetTensorShape()->GetDimSizes();
  int32_t p_dims = p_tensor->GetTensorShape()->GetDims();
  int64_t p_elements_nums = p_dims == 0 ? 1 : p_tensor->NumElements();
  if ((p_dims == 1 && p_elements_nums == 1) || p_dims == 0) {
    for (int i = start; i < end; i++) {
      if (*(p) < *(randomData + i)) {
        *(output_data + i) = static_cast<T>(0);
      } else {
        *(output_data + i) = static_cast<T>(1);
      }
    }
  } else {
    for (int i = start; i < end; i++) {
      if (*(p + i) < *(randomData + i)) {
        *(output_data + i) = static_cast<T>(0);
      } else {
        *(output_data + i) = static_cast<T>(1);
      }
    }
  }
}

REGISTER_CPU_KERNEL(kBernoulli, BernoulliCpuKernel);
}  // namespace aicpu
