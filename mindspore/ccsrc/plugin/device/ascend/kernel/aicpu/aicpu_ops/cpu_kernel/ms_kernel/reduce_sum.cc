/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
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

#include "reduce_sum.h"

#include "algorithm"
#include "cpu_kernel_utils.h"
#include "iostream"
#include "math.h"
#include "type_traits"
#include "typeinfo"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char *kReduceSum = "ReduceSum";
const uint32_t kReduceSumInputNum = 2;
const uint32_t kReduceSumOutputNum = 1;
}  // namespace

namespace aicpu {
bool ReduceSumCpuKernel::NextIndex(const int32_t num_dims, const std::vector<int64_t> *dims,
                                   std::vector<int64_t> *current) {
  if (num_dims == 0) {
    return false;
  }
  int64_t carry = 1;
  for (int32_t idx = num_dims - 1; idx >= 0; --idx) {
    int64_t current_val = current->at(idx) + carry;
    if (dims->at(idx) == current_val) {
      current->at(idx) = 0;
    } else {
      current->at(idx) = current_val;
      carry = 0;
      break;
    }
  }
  return (carry == 0);
}

template <typename T>
size_t ReduceSumCpuKernel::ReducedOutputOffset(const int32_t num_dims, const std::vector<int64_t> *dims,
                                               const std::vector<int64_t> *index, const int64_t num_axis,
                                               const std::vector<T> *axis) {
  if (num_dims == 0) {
    return 0;
  }
  size_t offset = 0;
  for (int32_t idx = 0; idx < num_dims; ++idx) {
    // if we need to skip this axis
    bool is_axis = false;
    for (int32_t axis_idx = 0; axis_idx < num_axis; ++axis_idx) {
      if ((axis != NULL) && (idx == axis->at(axis_idx))) {
        is_axis = true;
        break;
      }
    }
    if (!is_axis) {
      offset = offset * static_cast<size_t>(dims->at(idx)) + static_cast<size_t>(index->at(idx));
    }
  }
  return offset;
}

uint32_t ReduceSumCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kReduceSumInputNum, kReduceSumOutputNum), "[%s] check input and output failed.",
                      kReduceSum);
  Tensor *input_data = ctx.Input(0);
  KERNEL_CHECK_NULLPTR(input_data->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input[0] failed.")
  Tensor *axes_data = ctx.Input(1);
  KERNEL_CHECK_NULLPTR(axes_data->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input[1] failed.")
  Tensor *output_data = ctx.Output(0);
  KERNEL_CHECK_NULLPTR(output_data->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get output[0] failed.");
  DataType data_type = ctx.Input(0)->GetDataType();
  DataType axes_type = ctx.Input(1)->GetDataType();
  uint32_t result = -1;
  if (axes_type == DT_INT32) {
    if (data_type == DT_FLOAT16) {
      result = ReduceSumCompute2<Eigen::half, int32_t>(ctx);
    } else if (data_type == DT_FLOAT) {
      result = ReduceSumCompute2<float, int32_t>(ctx);
    } else if (data_type == DT_DOUBLE) {
      result = ReduceSumCompute2<double, int32_t>(ctx);
    } else if (data_type == DT_INT8) {
      result = ReduceSumCompute1<int8_t, int32_t>(ctx);
    } else if (data_type == DT_INT16) {
      result = ReduceSumCompute1<int16_t, int32_t>(ctx);
    } else if (data_type == DT_INT32) {
      result = ReduceSumCompute1<int32_t, int32_t>(ctx);
    } else if (data_type == DT_INT64) {
      result = ReduceSumCompute1<int64_t, int32_t>(ctx);
    } else if (data_type == DT_UINT8) {
      result = ReduceSumCompute1<uint8_t, int32_t>(ctx);
    } else if (data_type == DT_UINT16) {
      result = ReduceSumCompute1<uint16_t, int32_t>(ctx);
    } else if (data_type == DT_UINT32) {
      result = ReduceSumCompute1<uint32_t, int32_t>(ctx);
    } else if (data_type == DT_UINT64) {
      result = ReduceSumCompute1<uint64_t, int32_t>(ctx);
    } else if (data_type == DT_COMPLEX64) {
      result = ReduceSumCompute1<std::complex<float>, int32_t>(ctx);
    } else if (data_type == DT_COMPLEX128) {
      result = ReduceSumCompute1<std::complex<double>, int32_t>(ctx);
    } else {
      KERNEL_LOG_ERROR("Input[0] data type[%s] not supported.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
    }
  } else if (axes_type == DT_INT64) {
    if (data_type == DT_FLOAT16) {
      result = ReduceSumCompute2<Eigen::half, int64_t>(ctx);
    } else if (data_type == DT_FLOAT) {
      result = ReduceSumCompute2<float, int64_t>(ctx);
    } else if (data_type == DT_DOUBLE) {
      result = ReduceSumCompute2<double, int64_t>(ctx);
    } else if (data_type == DT_INT8) {
      result = ReduceSumCompute1<int8_t, int64_t>(ctx);
    } else if (data_type == DT_INT16) {
      result = ReduceSumCompute1<int16_t, int64_t>(ctx);
    } else if (data_type == DT_INT32) {
      result = ReduceSumCompute1<int32_t, int64_t>(ctx);
    } else if (data_type == DT_INT64) {
      result = ReduceSumCompute1<int64_t, int64_t>(ctx);
    } else if (data_type == DT_UINT8) {
      result = ReduceSumCompute1<uint8_t, int64_t>(ctx);
    } else if (data_type == DT_UINT16) {
      result = ReduceSumCompute1<uint16_t, int64_t>(ctx);
    } else if (data_type == DT_UINT32) {
      result = ReduceSumCompute1<uint32_t, int64_t>(ctx);
    } else if (data_type == DT_UINT64) {
      result = ReduceSumCompute1<uint64_t, int64_t>(ctx);
    } else if (data_type == DT_COMPLEX64) {
      result = ReduceSumCompute1<std::complex<float>, int64_t>(ctx);
    } else if (data_type == DT_COMPLEX128) {
      result = ReduceSumCompute1<std::complex<double>, int64_t>(ctx);
    } else {
      KERNEL_LOG_ERROR("Input[0] data type[%s] not supported.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
    }
  } else {
    KERNEL_LOG_ERROR("Input[1] data type[%s] not supported.", DTypeStr(axes_type).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (result != KERNEL_STATUS_OK) {
    KERNEL_LOG_ERROR("ReduceSum kernel compute failed.");
    return result;
  }
  return KERNEL_STATUS_OK;
}

template <typename T1, typename T2>
uint32_t ReduceSumCpuKernel::ReduceSumCompute1(CpuKernelContext &ctx) {
  Tensor *input_data = ctx.Input(0);
  auto input_data_addr = reinterpret_cast<T1 *>(input_data->GetData());
  auto input_data_shape = input_data->GetTensorShape();
  const int32_t input_data_dims = input_data_shape->GetDims();
  std::vector<int64_t> input_data_dimsize = input_data_shape->GetDimSizes();
  Tensor *output_data = ctx.Output(0);
  auto output_data_addr = reinterpret_cast<T1 *>(output_data->GetData());
  const int64_t output_data_num = output_data->NumElements();
  for (int64_t i = 0; i < output_data_num; ++i) {
    output_data_addr[i] = static_cast<T1>(0);
  }
  Tensor *axes_data = ctx.Input(1);
  auto axes_data_addr = reinterpret_cast<T2 *>(axes_data->GetData());
  int64_t axes_data_num = axes_data->NumElements();
  // Check the effectiveness of the value of axes
  for (int64_t i = 0; i < axes_data_num; i++) {
    if ((axes_data_addr[i] >= input_data_dims) || (axes_data_addr[i] < -input_data_dims)) {
      KERNEL_LOG_ERROR("The value of axes is incorrect.");
      return KERNEL_STATUS_PARAM_INVALID;
    } else if (axes_data_addr[i] < 0) {
      axes_data_addr[i] += input_data_dims;
    }
  }
  std::sort(axes_data_addr, axes_data_addr + axes_data_num);
  std::vector<T2> axes_data_norepeat;
  int64_t tmp_num = 0;
  for (int64_t i = 0; i < axes_data_num; i++) {
    T2 value = axes_data_addr[i];
    if (i != axes_data_num - 1 && value == axes_data_addr[i + 1]) {
      continue;
    }
    axes_data_norepeat.push_back(value);
    tmp_num++;
  }
  axes_data_num = tmp_num;
  std::vector<int64_t> iter(input_data_dimsize);
  for (int32_t i = 0; i < input_data_dims; ++i) {
    iter[i] = 0;
  }
  do {
    size_t input_offset =
      ReducedOutputOffset(input_data_dims, &input_data_dimsize, &iter, 0, (std::vector<T2> *)nullptr);
    size_t output_offset =
      ReducedOutputOffset(input_data_dims, &input_data_dimsize, &iter, axes_data_num, &axes_data_norepeat);
    output_data_addr[output_offset] = output_data_addr[output_offset] + input_data_addr[input_offset];
  } while (NextIndex(input_data_dims, &input_data_dimsize, &iter));
  return KERNEL_STATUS_OK;
}
template <typename T1, typename T2>
uint32_t ReduceSumCpuKernel::ReduceSumCompute2(CpuKernelContext &ctx) {
  Tensor *input_data = ctx.Input(0);
  auto input_data_addr = reinterpret_cast<T1 *>(input_data->GetData());
  auto input_data_shape = input_data->GetTensorShape();
  const int32_t input_data_dims = input_data_shape->GetDims();
  std::vector<int64_t> input_data_dimsize = input_data_shape->GetDimSizes();
  // ignore_nan
  ignore_nan_ = ctx.GetAttr("ignore_nan")->GetBool();
  if (ignore_nan_ == true) {
    if ((std::is_same<T1, Eigen::half>::value) || (std::is_same<T1, float>::value) ||
        (std::is_same<T1, double>::value)) {
      int64_t data_num = ctx.Input(0)->NumElements();
      for (int64_t i = 0; i < data_num; i++) {
        input_data_addr[i] =
          std::isnan(static_cast<float>(input_data_addr[i])) ? static_cast<T1>(0) : input_data_addr[i];
      }
    } else {
      KERNEL_LOG_ERROR("nansum not implemented for 'Int'.");
      return KERNEL_STATUS_PARAM_INVALID;
    }
  }
  // ignore_nan
  Tensor *output_data = ctx.Output(0);
  auto output_data_addr = reinterpret_cast<T1 *>(output_data->GetData());
  const int64_t output_data_num = output_data->NumElements();
  for (int64_t i = 0; i < output_data_num; ++i) {
    output_data_addr[i] = static_cast<T1>(0);
  }
  Tensor *axes_data = ctx.Input(1);
  auto axes_data_addr = reinterpret_cast<T2 *>(axes_data->GetData());
  int64_t axes_data_num = axes_data->NumElements();
  // Check the effectiveness of the value of axes
  for (int64_t i = 0; i < axes_data_num; i++) {
    if ((axes_data_addr[i] >= input_data_dims) || (axes_data_addr[i] < -input_data_dims)) {
      KERNEL_LOG_ERROR("The value of axes is incorrect.");
      return KERNEL_STATUS_PARAM_INVALID;
    } else if (axes_data_addr[i] < 0) {
      axes_data_addr[i] += input_data_dims;
    }
  }
  std::sort(axes_data_addr, axes_data_addr + axes_data_num);
  std::vector<T2> axes_data_norepeat;
  int64_t tmp_num = 0;
  for (int64_t i = 0; i < axes_data_num; i++) {
    T2 value = axes_data_addr[i];
    if (i != axes_data_num - 1 && value == axes_data_addr[i + 1]) {
      continue;
    }
    axes_data_norepeat.push_back(value);
    tmp_num++;
  }
  axes_data_num = tmp_num;
  std::vector<int64_t> iter(input_data_dimsize);
  for (int32_t i = 0; i < input_data_dims; ++i) {
    iter[i] = 0;
  }
  do {
    size_t input_offset =
      ReducedOutputOffset(input_data_dims, &input_data_dimsize, &iter, 0, (std::vector<T2> *)nullptr);
    size_t output_offset =
      ReducedOutputOffset(input_data_dims, &input_data_dimsize, &iter, axes_data_num, &axes_data_norepeat);
    output_data_addr[output_offset] = output_data_addr[output_offset] + input_data_addr[input_offset];
  } while (NextIndex(input_data_dims, &input_data_dimsize, &iter));
  return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(kReduceSum, ReduceSumCpuKernel);
}  // namespace aicpu
