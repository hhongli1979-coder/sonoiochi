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

#include "sort.h"

#include <algorithm>
#include <iostream>
#include <vector>

#include "cpu_kernel_utils.h"
#include "kernel_log.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#define N4 4

using namespace std;

namespace {
const size_t kOutputNum = 2;
const size_t kInputNum = 1;
const char *kSort = "Sort";
// when input data size is more than kParallelDataNum, use Parallel func
const int64_t kParallelDataNum = 1 * 1024;
const int64_t kParallelDataNumMid = 36 * 1024;
const uint32_t min_core_num = 1;

template <typename T>
bool cmp_asc(const aicpu::ValueIndex<T> &x1, const aicpu::ValueIndex<T> &x2) {
  return x1.value < x2.value;
}

template <typename T>
bool cmp_desc(const aicpu::ValueIndex<T> &x1, const aicpu::ValueIndex<T> &x2) {
  return x1.value > x2.value;
}

int32_t maybe_wrap_dim(int32_t dim, int32_t dim_post_expr) {
  if (dim < 0) {
    dim += dim_post_expr;
  }
  return dim;
}

template <typename T>
T mul_sum(std::vector<T> &v1, std::vector<T> &v2) {
  T output = 0;
  if (v1.size() != v2.size()) {
    return false;
  } else {
    for (unsigned int i = 0; i < v1.size(); i++) {
      output += v1[i] * v2[i];
    }
    return output;
  }
}

template <typename T>
std::vector<T> construct_stride(std::vector<T> &t_shape) {
  std::vector<T> t_stride(t_shape.size(), 1);
  int initial = 1;
  for (unsigned int i = t_shape.size(); i > 0; i--) {
    t_stride[i - 1] = initial;
    initial = initial * t_shape[i - 1];
  }
  return t_stride;
}

template <typename T>
void sort_struct(std::vector<aicpu::ValueIndex<T>> &data, bool descending) {
  if (descending) {
    std::sort(data.begin(), data.end(), cmp_desc<T>);
  } else {
    std::sort(data.begin(), data.end(), cmp_asc<T>);
  }
  return;
}

template <typename T>
std::vector<T> construct_index(int num, std::vector<T> &stride) {
  std::vector<T> idx;
  int tmp_num = num;
  for (uint32_t i = 0; i < stride.size(); i++) {
    idx.push_back(tmp_num / stride[i]);
    tmp_num = tmp_num % stride[i];
  }
  return idx;
}
}  // namespace

namespace aicpu {
template <typename T>
uint32_t SortCpuKernel::SortGetData(CpuKernelContext &ctx,
                                    std::vector<ValueIndex<T>> &data_,
                                    int64_t stride_axis, int axis_len,
                                    int base_pos) {
  auto x_dataptr = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  for (int32_t i = 0; i < axis_len; i++) {
    data_[i].value = x_dataptr[base_pos + i * stride_axis];
    data_[i].index = i;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SortCpuKernel::SortSetData(CpuKernelContext &ctx,
                                    std::vector<ValueIndex<T>> &data_,
                                    int64_t stride_axis, int axis_len,
                                    int base_pos) {
  auto y1_dataptr = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  auto y2_dataptr = reinterpret_cast<int32_t *>(ctx.Output(1)->GetData());
  for (int32_t i = 0; i < axis_len; i++) {
    y1_dataptr[base_pos + i * stride_axis] = data_[i].value;
    y2_dataptr[base_pos + i * stride_axis] = data_[i].index;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SortCpuKernel::DoComputeType(CpuKernelContext &ctx, const int32_t axis,
                                      bool descending) {
  // Get the inuput and output
  Tensor *inputx = ctx.Input(0);
  // Get some information of input and output
  int32_t x_NumE = inputx->NumElements();
  int32_t input_shape_dims = inputx->GetTensorShape()->GetDims();
  std::vector<int64_t> input_shape_ = inputx->GetTensorShape()->GetDimSizes();
  // Represent the axis in uniform standard form
  int32_t tmp_axis = maybe_wrap_dim(axis, input_shape_dims);
  // Compute
  auto num_zero_dims = std::count(input_shape_.begin(), input_shape_.end(), 0);
  if (input_shape_dims > 1 && num_zero_dims == 0) {
    int32_t axis_len = input_shape_[tmp_axis];
    std::vector<int64_t> input_stride = construct_stride<int64_t>(input_shape_);
    std::vector<int64_t> v_shape = input_shape_;
    v_shape.erase(v_shape.begin() + tmp_axis);
    std::vector<int64_t> v_stride = input_stride;
    v_stride.erase(v_stride.begin() + tmp_axis);
    int32_t task_num = x_NumE / axis_len;
    if (task_num >= kParallelDataNum) {
      int64_t max_core_num = std::max(
          min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
      if (task_num <= kParallelDataNumMid) {
        max_core_num = std::min(max_core_num, static_cast<int64_t>(N4));
      }
      max_core_num = max_core_num > task_num ? task_num : max_core_num;
      auto sharder_sort = [&](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; i++) {
          std::vector<int64_t> v_s_stride = construct_stride<int64_t>(v_shape);
          auto p = construct_index<int64_t>(i, v_s_stride);
          std::vector<ValueIndex<T>> data_(axis_len);
          int base_pos = mul_sum<int64_t>(p, v_stride);
          SortGetData(ctx, data_, input_stride[tmp_axis], axis_len, base_pos);
          sort_struct<T>(data_, descending);
          SortSetData(ctx, data_, input_stride[tmp_axis], axis_len, base_pos);
        }
      };
      if (max_core_num != 0) {
        int64_t per_unit = task_num / max_core_num;
        KERNEL_HANDLE_ERROR(
            CpuKernelUtils::ParallelFor(ctx, task_num, per_unit, sharder_sort),
            "Sort failed.")
      }
    } else {
      for (int64_t i = 0; i < task_num; i++) {
        std::vector<int64_t> v_s_stride = construct_stride<int64_t>(v_shape);
        auto p = construct_index<int64_t>(i, v_s_stride);
        std::vector<ValueIndex<T>> data_(axis_len);
        int base_pos = mul_sum<int64_t>(p, v_stride);
        SortGetData(ctx, data_, input_stride[tmp_axis], axis_len, base_pos);
        sort_struct<T>(data_, descending);
        SortSetData(ctx, data_, input_stride[tmp_axis], axis_len, base_pos);
      }
    }
  } else if (input_shape_dims == 1 && num_zero_dims == 0) {
    int axis_len = input_shape_[tmp_axis];
    std::vector<ValueIndex<T>> data_(axis_len);
    SortGetData(ctx, data_, 1, axis_len, 0);
    sort_struct<T>(data_, descending);
    SortSetData(ctx, data_, 1, axis_len, 0);
  } else {
    Tensor *outputy1 = ctx.Output(0), *outputy2 = ctx.Output(1);
    outputy1->SetData(reinterpret_cast<T *>(inputx->GetData()));
    int32_t *data = nullptr;
    outputy2->SetData(data);
  }
  return KERNEL_STATUS_OK;
}

uint32_t SortCpuKernel::Compute(CpuKernelContext &ctx) {
  // Check params
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                      "[Sort]: Check input and output number failed.");
  // Get the inuput
  Tensor *input_x = ctx.Input(0);
  auto input_size = input_x->GetTensorShape()->GetDims();

  // Get the attr
  AttrValue *axis = ctx.GetAttr("axis");
  int32_t axis_ = (axis == nullptr) ? -1 : (axis->GetInt());
  AttrValue *descending = ctx.GetAttr("descending");
  bool descending_ = (descending == nullptr) ? false : (descending->GetBool());

  // Check the dim
  int32_t min_d = std::min(-input_size, input_size - 1);
  int32_t max_d = std::max(-input_size, input_size - 1);
  if (axis_ < min_d || axis_ > max_d) {
    KERNEL_LOG_ERROR(
        "[Sort]: Axis out of range (expected to be in range of [%d, %d]).",
        min_d, max_d);
    return KERNEL_STATUS_PARAM_INVALID;
  }

  // DoCompute
  auto data_type = input_x->GetDataType();
  switch (data_type) {
    case DT_FLOAT16:
      return DoComputeType<Eigen::half>(ctx, axis_, descending_);
    case DT_FLOAT:
      return DoComputeType<float>(ctx, axis_, descending_);
    case DT_INT16:
      return DoComputeType<int16_t>(ctx, axis_, descending_);
    case DT_INT8:
      return DoComputeType<int8_t>(ctx, axis_, descending_);
    case DT_UINT8:
      return DoComputeType<uint8_t>(ctx, axis_, descending_);
    case DT_INT32:
      return DoComputeType<int32_t>(ctx, axis_, descending_);
    case DT_INT64:
      return DoComputeType<int64_t>(ctx, axis_, descending_);
    default:
      KERNEL_LOG_ERROR("[Sort]: Kernel data type [%s] not support.",
                       DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
}
REGISTER_CPU_KERNEL(kSort, SortCpuKernel);
}  // namespace aicpu
