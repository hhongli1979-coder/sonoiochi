/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2022. All rights reserved.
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

#include "multinomialwithreplacement.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <random>

#include "random/philox_random_dist.h"
#include "random/random_distributions.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "utils/philox_random.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 3;
const char *const kMultinomialWithReplacement = "MultinomialWithReplacement";
const int32_t kInputIndex = 0;
const int32_t kInputSeedIndex = 1;
const int32_t kInputoffsetIndex = 2;
const int64_t kParallelDataNum = 100;
const int64_t kParallelDataNumMid = 200;
}  // namespace

namespace aicpu {
uint32_t MultinomialWithReplacementCpuKernel::Compute(CpuKernelContext &ctx) {
  std::vector<std::string> attr_names = {"numsamples"};
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum, attr_names),
                      "MultinomialWithReplacement check input and output number failed.");
  Tensor *inputTensor = ctx.Input(0);
  Tensor *outputTensor = ctx.Output(0);
  auto inputDataType = inputTensor->GetDataType();
  uint32_t status = KERNEL_STATUS_OK;

  // choose random data generate function depend on dataType
  switch (inputDataType) {
    case DT_FLOAT16:
      status = DoCompute<Eigen::half>(ctx, inputTensor, outputTensor);
      break;
    case DT_FLOAT:
      status = DoCompute<float>(ctx, inputTensor, outputTensor);
      break;
    case DT_DOUBLE:
      status = DoCompute<double>(ctx, inputTensor, outputTensor);
      break;
    default:
      KERNEL_LOG_ERROR("MultinomialWithReplacement kernel data type [%u] not support.", inputDataType);
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return status;
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::DoCompute(const CpuKernelContext &ctx, Tensor *input, Tensor *output) {
  const int64_t parallelLimit = 7 * 1024;
  auto shape = input->GetTensorShape();
  auto dim_num = shape->GetDims();
  if (dim_num == 1) {
    batch_size = 1;
    num_classes = input->GetTensorShape()->GetDimSize(0);
  } else {
    num_classes = input->GetTensorShape()->GetDimSize(1);
    batch_size = input->GetTensorShape()->GetDimSize(0);
  }
  auto weights = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  int64_t input_elements_nums = input->NumElements();
  for (int i = 0; i < input_elements_nums; i++) {
    KERNEL_CHECK_FALSE((*(weights + i) >= static_cast<T>(0.0)), KERNEL_STATUS_PARAM_INVALID, "input must >= 0")
  }
  Tensor *seedTensor = ctx.Input(kInputSeedIndex);
  Tensor *offsetTensor = ctx.Input(kInputoffsetIndex);
  auto seedDataType = seedTensor->GetDataType();
  auto offsetDataType = offsetTensor->GetDataType();
  seed = -1;
  offset = 0;

  AttrValue *numsamples_ptr = ctx.GetAttr("numsamples");
  int64_t numsamples = numsamples_ptr->GetInt();
  AttrValue *replacement_ptr = ctx.GetAttr("replacement");
  bool replacement = (replacement_ptr == nullptr) ? false : (replacement_ptr->GetBool());
  KERNEL_CHECK_FALSE((numsamples >= 0), KERNEL_STATUS_PARAM_INVALID, "numsamples should be nonnegative, but got [%d].",
                     numsamples);
  KERNEL_CHECK_FALSE((numsamples <= num_classes || replacement), KERNEL_STATUS_PARAM_INVALID,
                     "the value of numSamples[%f] must less or equal to the "
                     "value of num_classes[%f]",
                     numsamples, num_classes);
  if (seedDataType != DT_INT64) {
    KERNEL_LOG_ERROR("Data type not support[%s].", DTypeStr(seedDataType).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  seed = *(static_cast<int64_t *>(seedTensor->GetData()));
  if (offsetDataType != DT_INT64) {
    KERNEL_LOG_ERROR("Data type not support[%s].", DTypeStr(offsetDataType).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  offset = *(static_cast<int64_t *>(offsetTensor->GetData()));
  if (seed == -1 && offset == 0) {
    seed = static_cast<int64_t>(aicpu::random::New64());
    offset = static_cast<int64_t>(aicpu::random::New64());
  }

  int64_t input_size = input->NumElements();
  T *inputData = reinterpret_cast<T *>(input->GetData());
  int64_t output_size = output->NumElements();
  double min = std::numeric_limits<double>::min();
  for (int i = 0; i < batch_size; i++) {
    double sum = 0;
    auto row_start = inputData + i * num_classes;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum += static_cast<double>(*(row_start + j));
    }
    KERNEL_CHECK_FALSE((sum > min), KERNEL_STATUS_PARAM_INVALID, "summary of input must > 0");
  }
  std::vector<T> randomData(output_size);

  random::PhiloxRandomDist<random::UniformDistribution<PhiloxRandom, T>> philoxRandomDist(seed, offset, parallelLimit);
  philoxRandomDist.DistCompute(ctx, inputData, randomData.data(), input_size, output_size);
  auto res = ParaCompute<T>(ctx, randomData.data());
  if (res != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
    KERNEL_LOG_ERROR("do compute failed.");
    return KERNEL_STATUS_INNER_ERROR;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::ParaCompute(const CpuKernelContext &ctx, T *randomData) {
  bool is_failed = false;
  if (batch_size >= kParallelDataNum) {
    uint32_t min_core_num = 1;
    int64_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

    if (batch_size <= kParallelDataNumMid) {
      max_core_num = std::min(max_core_num, static_cast<int64_t>(4));  // up to 4 cpu cores
    }

    if (max_core_num > batch_size) {
      max_core_num = batch_size;
    }

    auto sharder_uniform = [&](int64_t start, int64_t end) {
      MultinomialWithReplacementCompute<T>(ctx, start, end, randomData, is_failed);
    };
    if (max_core_num == 0) {
      KERNEL_LOG_ERROR("max_core_num could not be 0.");
    }

    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, batch_size, batch_size / max_core_num, sharder_uniform),
                        "MultinomialWithReplacement Compute failed.");
  } else {
    MultinomialWithReplacementCompute<T>(ctx, 0, batch_size, randomData, is_failed);
  }
  if (is_failed) {
    return KERNEL_STATUS_INNER_ERROR;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
void MultinomialWithReplacementCpuKernel::MultinomialWithReplacementCompute(const CpuKernelContext &ctx, int64_t start,
                                                                            int64_t end, T *randomData,
                                                                            bool &is_failed) {
  AttrValue *numsamples_ptr = ctx.GetAttr("numsamples");
  int64_t numsamples = numsamples_ptr->GetInt();
  AttrValue *replacement_ptr = ctx.GetAttr("replacement");
  bool replacement = replacement_ptr->GetBool();
  Tensor *output_tensor = ctx.Output(0);
  auto output_data = reinterpret_cast<int64_t *>(output_tensor->GetData());
  uint32_t res = static_cast<uint32_t>(KERNEL_STATUS_OK);
  if (replacement == true) {
    for (int i = start; i < end; i++) {
      auto cur_out = output_data + i * numsamples;
      res = TrueCompute<T>(ctx, numsamples, i, randomData, cur_out);
      if (res != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
        is_failed = true;
        return;
      }
    }
  } else {
    for (int i = start; i < end; i++) {
      auto cur_out = output_data + i * numsamples;
      res = FalseCompute<T>(ctx, numsamples, i, randomData, cur_out);
      if (res != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
        is_failed = true;
        return;
      }
    }
  }
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::TrueCompute(const CpuKernelContext &ctx, int64_t numsamples, int i,
                                                          T *randomData, int64_t *cur_out) {
  Tensor *input_tensor = ctx.Input(0);
  auto input_data = reinterpret_cast<T *>(input_tensor->GetData());
  std::unique_ptr<double[]> cumulative_distribution_function(new (std::nothrow) double[num_classes]);
  KERNEL_CHECK_NULLPTR(cumulative_distribution_function, KERNEL_STATUS_INNER_ERROR,
                       "DoCompute: new cumulative_distribution_function failed");
  double running_total = 0;
  auto row_start = input_data + i * num_classes;
  auto random = randomData + i * numsamples;
  for (int64_t j = 0; j < num_classes; ++j) {
    cumulative_distribution_function[j] = static_cast<double>(*(row_start + j));
  }
  for (int64_t j = 0; j < num_classes; ++j) {
    if (cumulative_distribution_function[j] != 0.0) {
      running_total += cumulative_distribution_function[j];
      cumulative_distribution_function[j] = running_total;
    }
  }
  for (int j = 0; j < numsamples; j++) {
    double rand = static_cast<double>(*(random + j));
    double rr = rand * running_total;
    auto rt = running_total;
    double *temp = &rt;
    for (int k = 0; k < num_classes; k++) {
      if (cumulative_distribution_function[k] >= rr && cumulative_distribution_function[k] <= *temp) {
        *temp = cumulative_distribution_function[k];
      }
    }
    for (int k = 0; k < num_classes; k++) {
      if (*temp == cumulative_distribution_function[k]) {
        *cur_out = static_cast<int64_t>(k);
      }
    }
    cur_out = cur_out + 1;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::FalseCompute(const CpuKernelContext &ctx, int64_t numsamples, int i,
                                                           T *randomData, int64_t *cur_out) {
  std::unique_ptr<double[]> cumulative_distribution_function(new (std::nothrow) double[num_classes]);
  KERNEL_CHECK_NULLPTR(cumulative_distribution_function, KERNEL_STATUS_INNER_ERROR,
                       "DoCompute: new cumulative_distribution_function failed");
  std::unique_ptr<T[]> weight(new (std::nothrow) T[num_classes]);
  KERNEL_CHECK_NULLPTR(weight, KERNEL_STATUS_INNER_ERROR, "DoCompute: new weight failed");
  Tensor *input_tensor = ctx.Input(0);
  auto input_data = reinterpret_cast<T *>(input_tensor->GetData());
  auto row_start = input_data + i * num_classes;
  auto random = randomData + i * numsamples;
  double running_total = 0;
  int64_t zero_num = 0;
  std::unique_ptr<int64_t[]> zero_data(new (std::nothrow) int64_t[num_classes]);
  KERNEL_CHECK_NULLPTR(zero_data, KERNEL_STATUS_INNER_ERROR, "DoCompute: new zero_data failed");
  for (int64_t j = 0; j < num_classes; ++j) {
    cumulative_distribution_function[j] = static_cast<double>(*(row_start + j));
    weight[j] = *(row_start + j);
  }
  for (int64_t j = 0; j < num_classes; ++j) {
    if (cumulative_distribution_function[j] != 0.0) {
      running_total += cumulative_distribution_function[j];
      cumulative_distribution_function[j] = running_total;
    } else {
      zero_data[zero_num] = static_cast<int64_t>(j);
      zero_num = zero_num + 1;
    }
  }
  for (int j = 0; j < numsamples; j++) {
    double rand = static_cast<double>(*(random + j));
    double rr = rand * running_total;
    auto rt = running_total;
    double *temp = &rt;
    if (j < num_classes - zero_num) {
      for (int k = 0; k < num_classes; k++) {
        if (cumulative_distribution_function[k] >= rr && cumulative_distribution_function[k] <= *temp) {
          *temp = cumulative_distribution_function[k];
        }
      }
      for (int k = 0; k < num_classes; k++) {
        if (*temp == cumulative_distribution_function[k]) {
          *cur_out = static_cast<int64_t>(k);
        }
      }
      int co = *cur_out;
      weight[co] = static_cast<T>(0.0);
      running_total = 0.0;
      for (int64_t t = 0; t < num_classes; t++) {
        cumulative_distribution_function[t] = static_cast<double>(weight[t]);
      }
      for (int64_t t = 0; t < num_classes; t++) {
        if (cumulative_distribution_function[t] != 0.0) {
          running_total += cumulative_distribution_function[t];
          cumulative_distribution_function[t] = running_total;
        }
      }
      cur_out = cur_out + 1;
    } else {
      *cur_out = zero_data[j - num_classes + zero_num];
      cur_out = cur_out + 1;
    }
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kMultinomialWithReplacement, MultinomialWithReplacementCpuKernel);
}  // namespace aicpu