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
#include "scatter_elements.h"
#include <atomic>
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const int32_t kInputNum = 3;
const int32_t kOutputNum = 1;
const int32_t KSplitSize = 64 * 1024;
const char *const kScatterElements = "ScatterElements";
#define DO_COMPUTE_CASE(DTYPE, TYPE, ITYPE, CTX) \
  case (DTYPE): {                                \
    if ((ITYPE) == DT_INT32) {                   \
      return DoCompute<TYPE, int32_t>(ctx);      \
    } else {                                     \
      return DoCompute<TYPE, int64_t>(ctx);      \
    }                                            \
  }
}  // namespace

namespace aicpu {
uint32_t ScatterElementsCpuKernel::Compute(CpuKernelContext &ctx) {
  // check param
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "ScatterElements check input or output is failed");
  Tensor *input_data = ctx.Input(0);
  Tensor *input_indices = ctx.Input(1);
  auto data_type = input_data->GetDataType();
  auto data_type_indices = input_indices->GetDataType();
  KERNEL_CHECK_FALSE((data_type_indices == DT_INT32 || data_type_indices == DT_INT64), KERNEL_STATUS_PARAM_INVALID,
                     "Input[1] data type[%s] is unsupported", DTypeStr(data_type_indices).c_str());
  switch (data_type) {
    DO_COMPUTE_CASE(DT_FLOAT16, Eigen::half, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_FLOAT, float, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_DOUBLE, double, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_INT8, int8_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_INT16, int16_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_INT32, int32_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_INT64, int64_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_UINT8, uint8_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_UINT16, uint16_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_UINT32, uint32_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_UINT64, uint64_t, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_BOOL, bool, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, data_type_indices, ctx);
    DO_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, data_type_indices, ctx);
    default:
      std::string err_msg = ConcatString("Input[0] data type[", DTypeStr(data_type), "] is unsupported.",
                                         "It should be float16|float|double|bool|int8|int16|int32|int64|uint8|",
                                         "unint32|unit64|complex16|complex32");
      KERNEL_LOG_ERROR("%s", err_msg.c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
}

template <typename T>
uint32_t ScatterElementsCpuKernel::UpdateOutput(const CpuKernelContext &ctx, int64_t total_value_num) {
  auto input_x1 = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  auto output_y = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  // using input to initial output
  int64_t initial_size = total_value_num * static_cast<int64_t>(sizeof(T));
  int64_t max_thread_num = initial_size / KSplitSize;
  if (max_thread_num > total_value_num || max_thread_num == 0) {
    max_thread_num = total_value_num;
  }
  std::atomic<uint32_t> work_ret(KERNEL_STATUS_OK);
  size_t per_core_size = static_cast<size_t>(total_value_num / max_thread_num) * sizeof(T);
  size_t last_core_size = static_cast<size_t>(total_value_num % max_thread_num) * sizeof(T) + per_core_size;
  auto shard_copy = [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; ++i) {
      size_t core_size = (i == max_thread_num - 1) ? last_core_size : per_core_size;
      int64_t ptr_offset = i * (total_value_num / max_thread_num);
      if (ptr_offset >= total_value_num) {
        work_ret = KERNEL_STATUS_PARAM_INVALID;
        KERNEL_LOG_ERROR("Pointer offset %lld more than %lld which is overflow", ptr_offset, total_value_num);
        return;
      }
      auto out = output_y + ptr_offset;
      auto in = input_x1 + ptr_offset;
      auto mem_ret = memcpy_s(out, core_size, in, core_size);
      if (mem_ret != EOK) {
        KERNEL_LOG_ERROR("Initial memory copy failed[%d].Offerst is %d, copy size is %d", mem_ret, ptr_offset,
                         core_size);
        work_ret = KERNEL_STATUS_INNER_ERROR;
        return;
      }
    }
  };
  KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, max_thread_num, 1, shard_copy), "Initial output data failed!");
  if (work_ret != KERNEL_STATUS_OK) {
    return work_ret;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
inline void NoneCompute(const T *input_x3, T *output_y, const int &index_value, const int &i) {
  output_y[index_value] = input_x3[i];
  return;
}

template <typename T>
inline void AddCompute(const T *input_x3, T *output_y, const int &index_value, const int &i) {
  output_y[index_value] += input_x3[i];
  return;
}

template <typename T>
inline void MulCompute(const T *input_x3, T *output_y, const int &index_value, const int &i) {
  output_y[index_value] *= input_x3[i];
  return;
}

template <>
inline void AddCompute(const bool *input_x3, bool *output_y, const int &index_value, const int &i) {
  output_y[index_value] = (output_y[index_value] || input_x3[i]);
  return;
}

template <>
inline void MulCompute(const bool *input_x3, bool *output_y, const int &index_value, const int &i) {
  output_y[index_value] = (output_y[index_value] && input_x3[i]);
  return;
}

uint8_t GetReductionFlag(const std::string &rdt_value, const uint8_t &add, const uint8_t &mul) {
  uint8_t flag = 0;
  if (rdt_value == "add") {
    flag = add;
  }
  if (rdt_value == "mul") {
    flag = mul;
  }
  return flag;
}

template <typename T, typename TI>
uint32_t ScatterElementsCpuKernel::DoCompute(const CpuKernelContext &ctx) {
  const uint32_t output_index = 0;
  const uint32_t update_index = 2;
  int64_t total_value_num = ctx.Input(0)->NumElements();
  auto input_x2 = reinterpret_cast<TI *>(ctx.Input(1)->GetData());
  auto output_y = reinterpret_cast<T *>(ctx.Output(output_index)->GetData());
  auto shape_x1 = ctx.Input(0)->GetTensorShape();
  auto shape_x2 = ctx.Input(1)->GetTensorShape();
  auto shape_x3 = ctx.Input(2)->GetTensorShape();
  AttrValue *axis = ctx.GetAttr("axis");
  AttrValue *reduction = ctx.GetAttr("reduction");
  int64_t axis_value = (axis == nullptr) ? 0 : axis->GetInt();
  std::string rdt_value = (reduction == nullptr) ? "none" : reduction->GetString();
  const uint8_t none = 0;
  const uint8_t add = 1;
  const uint8_t mul = 2;
  uint8_t flag = GetReductionFlag(rdt_value, add, mul);
  int64_t value_dim_num_x1 = shape_x1->GetDims();  // Get and check 3 input dim info
  int64_t value_dim_num_x2 = shape_x2->GetDims();
  int64_t value_dim_num_x3 = shape_x3->GetDims();
  std::vector<int64_t> value_dim_x1 = shape_x1->GetDimSizes();
  std::vector<int64_t> value_dim_x2 = shape_x2->GetDimSizes();
  std::vector<int64_t> value_dim_x3 = shape_x3->GetDimSizes();

  // updates是空tensor时，输出等于data
  if (ctx.Input(update_index)->GetDataSize() == 0) {
    KERNEL_LOG_INFO("[%s] input of updates is empty tensor.", ctx.GetOpType().c_str());
    auto input_x1 = reinterpret_cast<T *>(ctx.Input(0)->GetData());
    for (int64_t i = 0; i < total_value_num; i++) {
      output_y[i] = input_x1[i];
    }
    return KERNEL_STATUS_OK;
  }

  KERNEL_CHECK_FALSE((value_dim_x2 <= value_dim_x3), KERNEL_STATUS_PARAM_INVALID,
                     "The shape of input indices must be smaller than or equal to that of input updates");
  KERNEL_CHECK_FALSE((value_dim_num_x1 == value_dim_num_x2 && value_dim_num_x2 == value_dim_num_x3),
                     KERNEL_STATUS_PARAM_INVALID,
                     "3 inputs dim values are different; data:%lld,indices:%lld,update:%lld", value_dim_num_x1,
                     value_dim_num_x2, value_dim_num_x3);
  KERNEL_CHECK_FALSE((axis_value >= value_dim_num_x1 * -1 && axis_value < value_dim_num_x1),
                     KERNEL_STATUS_PARAM_INVALID, "Axis_value %lld is out of range %lld", axis_value, value_dim_num_x1);
  std::vector<int64_t> data_dim_vec;
  std::vector<int64_t> index_dim_vec;
  std::vector<int64_t> src_dim_vec;
  int64_t sub_data_fix = 1;
  int64_t sub_index_fix = 1;
  int64_t sub_src_fix = 1;
  for (int64_t i = value_dim_num_x2 - 1; i >= 0; --i) {
    if (i != axis_value && (value_dim_x1[i] < value_dim_x2[i])) {
      KERNEL_LOG_ERROR("The %d dimension verification failed:input0[%d],input1[%d]", i, value_dim_x1[i],
                       value_dim_x2[i]);
      return KERNEL_STATUS_PARAM_INVALID;
    }

    if (i > 0) {
      sub_data_fix *= value_dim_x1[i];
      data_dim_vec.push_back(sub_data_fix);
      sub_index_fix *= value_dim_x2[i];
      index_dim_vec.push_back(sub_index_fix);
      sub_src_fix *= value_dim_x3[i];
      src_dim_vec.push_back(sub_src_fix);
    }
  }
  axis_value = axis_value < 0 ? axis_value + value_dim_num_x1 : axis_value;
  int64_t axis_dim_value = shape_x1->GetDimSize(static_cast<int32_t>(axis_value));
  int64_t update_value_num = ctx.Input(1)->NumElements();
  int64_t update_src_num = ctx.Input(2)->NumElements();  // 2 is for src index
  uint32_t update_ret = UpdateOutput<T>(ctx, total_value_num);
  if (update_ret != KERNEL_STATUS_OK) {
    return update_ret;
  }

  auto input_x3 = reinterpret_cast<T *>(ctx.Input(update_index)->GetData());
  if (update_value_num != update_src_num) {
    for (int64_t i = 0; i < update_value_num; ++i) {
      int64_t remain_index = i;
      int64_t index_value = 0;
      int64_t src_index = 0;
      int64_t counter = 0;
      KERNEL_CHECK_FALSE((input_x2[i] >= axis_dim_value * -1 && input_x2[i] < axis_dim_value),
                         KERNEL_STATUS_PARAM_INVALID, "Indices value %lld is out of bound %lld", input_x2[i],
                         axis_dim_value);
      int64_t input_x2_value = (input_x2[i] < 0 ? (input_x2[i] + axis_dim_value) : input_x2[i]);
      for (int64_t j = static_cast<int64_t>(index_dim_vec.size()) - 1; j >= 0; --j) {
        index_value += ((counter == axis_value ? input_x2_value : remain_index / index_dim_vec[j]) * data_dim_vec[j]);
        src_index += ((remain_index / index_dim_vec[j]) * src_dim_vec[j]);
        remain_index %= index_dim_vec[j];
        ++counter;
      }
      index_value += (counter == axis_value ? input_x2_value : remain_index);
      src_index += remain_index;
      KERNEL_CHECK_FALSE(index_value < total_value_num, KERNEL_STATUS_PARAM_INVALID,
                         "Update index %lld greater than %lld which is overflow", index_value, total_value_num);
      KERNEL_CHECK_FALSE(src_index < ctx.Input(update_index)->NumElements(), KERNEL_STATUS_PARAM_INVALID,
                         "src index %lld greater than src total numbers %lld "
                         "which is overflow",
                         src_index, ctx.Input(update_index)->NumElements());
      if (flag == none) {
        NoneCompute<T>(input_x3, output_y, index_value, src_index);
      } else if (flag == add) {
        AddCompute<T>(input_x3, output_y, index_value, src_index);
      } else {
        MulCompute<T>(input_x3, output_y, index_value, src_index);
      }
    }
  } else {
    for (int64_t i = 0; i < update_value_num; ++i) {
      int64_t remain_index = i;
      int64_t index_value = 0;
      int64_t counter = 0;
      KERNEL_CHECK_FALSE((input_x2[i] >= axis_dim_value * -1 && input_x2[i] < axis_dim_value),
                         KERNEL_STATUS_PARAM_INVALID, "Indices value %lld is out of bound %lld", input_x2[i],
                         axis_dim_value);
      int64_t input_x2_value = (input_x2[i] < 0 ? (input_x2[i] + axis_dim_value) : input_x2[i]);
      for (int64_t j = static_cast<int64_t>(index_dim_vec.size()) - 1; j >= 0; --j) {
        index_value += ((counter == axis_value ? input_x2_value : remain_index / index_dim_vec[j]) * data_dim_vec[j]);
        remain_index %= index_dim_vec[j];
        ++counter;
      }
      index_value += (counter == axis_value ? input_x2_value : remain_index);
      KERNEL_CHECK_FALSE(index_value < total_value_num, KERNEL_STATUS_PARAM_INVALID,
                         "Update index %lld greater than %lld which is overflow", index_value, total_value_num);
      if (flag == none) {
        NoneCompute<T>(input_x3, output_y, index_value, i);
      } else if (flag == add) {
        AddCompute<T>(input_x3, output_y, index_value, i);
      } else {
        MulCompute<T>(input_x3, output_y, index_value, i);
      }
    }
  }
  return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(kScatterElements, ScatterElementsCpuKernel);
}  // namespace aicpu
