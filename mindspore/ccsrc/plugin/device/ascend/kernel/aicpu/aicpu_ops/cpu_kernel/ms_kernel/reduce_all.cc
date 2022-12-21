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
#include "reduce_all.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "cpu_kernel_utils.h"
#include <map>
#include <vector>
#include "kernel_log.h"

namespace {
constexpr uint32_t kReduceAllInputNum = 1;
constexpr uint32_t kReduceAllOutputNum = 1;
const char *const kReduceAll = "ReduceAll";
}

namespace aicpu {
uint32_t ReduceAllCpuKernel::GenDataNoAxis(const CpuKernelContext &ctx) const
{
  auto xData = reinterpret_cast<bool *>(ctx.Input(kFirstInputIndex)->GetData());
  auto yData = reinterpret_cast<bool *>(ctx.Output(kFirstOutputIndex)->GetData());
  int64_t inputDataSize = ctx.Input(kFirstInputIndex)->NumElements();
  bool outputY = true;
  for (int64_t i = 0; i < inputDataSize; ++i) {
    outputY = outputY && xData[i];
  }
  yData[0] = outputY;
  return KERNEL_STATUS_OK;
}
template <typename T>
uint32_t ReduceAllCpuKernel::AxisCal(T axis, const std::vector<int64_t> &dataDims,
                                     int64_t &headDim, int64_t &endDim) const
{
    bool axisAppear = false;
    size_t dataDimsSize = dataDims.size();
    for (size_t i = 0; i < dataDimsSize; i++) {
        if (static_cast<T>(i) == axis) {
            axisAppear = true;
            continue;
        }
        // dataDims is the vector of dims, element in dataDims isn't negative.
        if (axisAppear) {
            if (dataDims[i] != 0 && endDim > (INT64_MAX / dataDims[i])) {
                KERNEL_LOG_ERROR("Product is overflow. multiplier 1: %lld. multiplier 2: %lld.", endDim, dataDims[i]);
                return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
            }
            endDim *= dataDims[i];
        } else {
            if (dataDims[i] != 0 && headDim > (INT64_MAX / dataDims[i])) {
                KERNEL_LOG_ERROR("Product is overflow. multiplier 1: %lld. multiplier 2: %lld.", headDim, dataDims[i]);
                return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
            }
          headDim *= dataDims[i];
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
std::vector<int64_t> ReduceAllCpuKernel::GetOutputShape(const std::vector<int64_t> &inputShape,
                                                        const T &axis)
{
  std::vector<int64_t> outputShape;
  for (size_t i = 0; i < inputShape.size(); ++i) {
    // keepDims_ is true
    if (static_cast<T>(i) == axis) {
      if (keepDims_ == true) {
        outputShape.push_back(1);
      }
      continue;
    }
    // keepDims_ is false
    outputShape.push_back(inputShape[i]);
  }
  return outputShape;
}

template <typename T>
uint32_t ReduceAllCpuKernel::AxesRankCheckAndReverse(const CpuKernelContext &ctx,
                                                     const T *axisData,
                                                     const int64_t &axesNum,
                                                     std::map<T, int64_t> &axisMap,
                                                     int32_t &rank)
{
  T axisTemp = 0;
  rank = static_cast<T>(rank);
  for (int64_t i = 0; i < axesNum; i++) {
    if (axisData[i] < -rank || axisData[i] > (rank - 1)) {
      KERNEL_LOG_ERROR("[%s] the value of axes should be in [-%ld, %ld], axes is %ld",
          ctx.GetOpType().c_str(), rank, rank, axisData[i]);
      return KERNEL_STATUS_PARAM_INVALID;
    }
    if (axisData[i] < 0) {
      axisTemp = axisData[i] + rank;
    } else {
      axisTemp = axisData[i];
    }
    if (axisMap.find(axisTemp) != axisMap.end()) {
      KERNEL_LOG_ERROR("[%s] invalid reduction arguments: axes contains duplicate dimension: %ld",
          ctx.GetOpType().c_str(), axisTemp);
      return KERNEL_STATUS_PARAM_INVALID;
    }
    axisMap.emplace(std::pair<T, int64_t>(axisTemp, i));
  }
  return KERNEL_STATUS_OK;
}

template <typename T, typename T2>
uint32_t ReduceAllCpuKernel::ReduceAllOneAxes(const T *inputData, std::vector<int64_t> &inputDims,
                                              T *outputData, const int64_t &outputNum,
                                              std::vector<T2> &axes)
{
  if (axesIdx_ >= axes.size()) {
    for (int64_t i = 0; i < outputNum; i++) {
      outputData[i] = inputData[i];
    }
    return KERNEL_STATUS_OK;
  }
  int64_t headDim = 1;
  int64_t endDim = 1;
  uint32_t ret = AxisCal<T2>(axes[axesIdx_], inputDims, headDim, endDim);
  if (ret != KERNEL_STATUS_OK) {
    return KERNEL_STATUS_PARAM_INVALID;
  }
  auto *outputDataTemp = new (std::nothrow) T[headDim * endDim];
  KERNEL_CHECK_NULLPTR(outputDataTemp, KERNEL_STATUS_INNER_ERROR, "apply memory failed.");
  bool tmpX = true;
  bool tmpY = true;
  auto axisDim = inputDims[axes[axesIdx_]];
  for (int64_t i = 0; i < headDim; ++i) {
      for (int64_t j = 0; j < endDim; ++j) {
          // all index for input_data is less than size of input_data
          tmpX = inputData[i * endDim * axisDim + j];
          for (int64_t k = 1; k < axisDim; ++k) {
              tmpY = inputData[i * endDim * axisDim + j + k * endDim];
              tmpX = tmpX && tmpY;
          }
          outputDataTemp[i * endDim + j] = tmpX;
      }
  }
  // update shape
  inputDims = GetOutputShape<T2>(inputDims, axes[axesIdx_]);
  ++axesIdx_;
  uint32_t result = ReduceAllOneAxes<T, T2>(outputDataTemp, inputDims, outputData, outputNum, axes);
  if (outputDataTemp != nullptr) {
    delete[] outputDataTemp;
  }
  return result;
}

// compute
template <typename T, typename T2>
uint32_t ReduceAllCpuKernel::ReduceAllCompute(const CpuKernelContext &ctx)
{
  Tensor *x = ctx.Input(kFirstInputIndex);
  Tensor *axes = ctx.Input(kSecondInputIndex);
  Tensor *y = ctx.Output(kFirstOutputIndex);

  auto *outputData = reinterpret_cast<T *>(y->GetData());
  auto *axisData = reinterpret_cast<T2 *>(axes->GetData());
  keepDims_ = ctx.GetAttr("keep_dims")->GetBool();
  int64_t outputNum = y->NumElements();

  if (x->GetDataSize() == 0) {
    KERNEL_LOG_INFO("[%s] Input is empty tensor.", ctx.GetOpType().c_str());
    if (outputNum > 0) {
      for (int64_t i = 0; i < outputNum; ++i) {
        outputData[i] = true;
      }
    }
    return KERNEL_STATUS_OK;
  }

  if (axes->GetDataSize() == 0) {
    return GenDataNoAxis(ctx);
  }

  auto *inputData = reinterpret_cast<T *>(x->GetData());
  int64_t axesNum = axes->GetTensorShape()->NumElements();
  std::vector<int64_t> inputDims = x->GetTensorShape()->GetDimSizes();
  int32_t rank = x->GetTensorShape()->GetDims();
  std::map<T2, int64_t> axisMap;

  if (AxesRankCheckAndReverse<T2>(ctx, axisData, axesNum, axisMap, rank) != KERNEL_STATUS_OK) {
    return KERNEL_STATUS_PARAM_INVALID;
  }
  std::vector<T2> axesData;
  for (typename std::map<T2, int64_t>::reverse_iterator iter = axisMap.rbegin(); iter != axisMap.rend(); iter++) {
    axesData.push_back((*iter).first);
  }

  uint32_t res = ReduceAllOneAxes<T, T2>(inputData, inputDims, outputData, outputNum, axesData);
  if (res != KERNEL_STATUS_OK) {
    return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

 uint32_t ReduceAllCpuKernel::ReduceAllCheck(const CpuKernelContext &ctx) const
{
  if (ctx.Input(kFirstInputIndex)->GetData() != nullptr) {
    KERNEL_CHECK_FALSE(
        (ctx.Input(kFirstInputIndex)->GetDataType() == DT_BOOL),
        KERNEL_STATUS_PARAM_INVALID,
        "Data type of x is not support, x data type is [%u].",
        static_cast<uint32_t>(ctx.Input(kFirstInputIndex)->GetDataType()));
  }
  if (ctx.Input(kSecondInputIndex)->GetData() != nullptr) {
    KERNEL_CHECK_FALSE(
        (ctx.Input(kSecondInputIndex)->GetDataType() == DT_INT32 ||
        ctx.Input(kSecondInputIndex)->GetDataType() == DT_INT64),
        KERNEL_STATUS_PARAM_INVALID,
        "Data type of axis is not support, axis data type is [%u].",
        static_cast<uint32_t>(ctx.Input(kSecondInputIndex)->GetDataType()));
  }
  return KERNEL_STATUS_OK;
}

uint32_t ReduceAllCpuKernel::Compute(CpuKernelContext &ctx)
{
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kReduceAllInputNum, kReduceAllOutputNum),
                      "[%s] check input and output failed.", kReduceAll);
  KERNEL_HANDLE_ERROR(ReduceAllCheck(ctx), "[%s] check params failed.", kReduceAll);

  Tensor *axes = ctx.Input(kSecondInputIndex);
  auto axesDataType = axes->GetDataType();
  uint32_t ret = 1;
  switch (axesDataType) {
    case DT_INT32:
      ret =  ReduceAllCompute<bool, int32_t>(ctx);
      break;
    case DT_INT64:
      ret =  ReduceAllCompute<bool, int64_t>(ctx);
      break;
    default:
      KERNEL_LOG_ERROR("Data type not support[%s].",
                       DTypeStr(axesDataType).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }

  if (ret != KERNEL_STATUS_OK) {
    return KERNEL_STATUS_PARAM_INVALID;
  }
  return ret;
}
REGISTER_CPU_KERNEL(kReduceAll, ReduceAllCpuKernel);
}