/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.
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

#include "inplace_index_add.h"

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "iostream"
#include "kernel_log.h"
#include "securec.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 3;
const uint32_t kType = 3;
const uint32_t kIndex = 2;
const char *kInplaceIndexAdd = "InplaceIndexAdd";
// when input data size is more than kParallelDataNumSameShape, use Parallel
// func
const int64_t kParallelDataNumMid = 16 * 1024;
const int64_t kParallelDataNumSameShape = 10 * 1024;

#define INPLACEINDEXADD_COMPUTE_CASE(DTYPE, TYPE, CTX)            \
  case (DTYPE): {                                                 \
    uint32_t result = InplaceIndexAddCompute<TYPE>(CTX);          \
    if (result != KERNEL_STATUS_OK) {                             \
      KERNEL_LOG_ERROR("InplaceIndexAdd kernel compute failed."); \
      return result;                                              \
    }                                                             \
    break;                                                        \
  }
}  // namespace

namespace aicpu {
uint32_t InplaceIndexAddCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                      "InplaceIndexAdd check input and output number failed.");
  KERNEL_HANDLE_ERROR(InplaceIndexAddParamCheck(ctx),
                      "InplaceIndexAdd check params failed.");
  auto data_type = ctx.Input(0)->GetDataType();
  switch (data_type) {
    INPLACEINDEXADD_COMPUTE_CASE(DT_INT8, int8_t, ctx)
    INPLACEINDEXADD_COMPUTE_CASE(DT_INT16, int16_t, ctx)
    INPLACEINDEXADD_COMPUTE_CASE(DT_INT32, int32_t, ctx)
    INPLACEINDEXADD_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
    INPLACEINDEXADD_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    INPLACEINDEXADD_COMPUTE_CASE(DT_FLOAT, float, ctx)
    INPLACEINDEXADD_COMPUTE_CASE(DT_DOUBLE, double, ctx)
    default:
      KERNEL_LOG_ERROR("InplaceIndexAdd kernel data type [%s] not support.",
                       DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }

  return KERNEL_STATUS_OK;
}

uint32_t InplaceIndexAddCpuKernel::InplaceIndexAddParamCheck(
    CpuKernelContext &ctx) {
  Tensor *input_0 = ctx.Input(0);
  Tensor *input_1 = ctx.Input(1);
  Tensor *input_2 = ctx.Input(2);
  Tensor *output = ctx.Output(0);
  DataType input0_type = input_0->GetDataType();
  DataType input1_type = input_1->GetDataType();
  DataType input2_type = input_2->GetDataType();
  KERNEL_CHECK_FALSE((input0_type == input2_type), KERNEL_STATUS_PARAM_INVALID,
                     "The data type of input0 [%s] need be same with "
                     "input2 [%s].",
                     DTypeStr(input0_type).c_str(),
                     DTypeStr(input2_type).c_str())
  KERNEL_CHECK_FALSE((input1_type == kType), KERNEL_STATUS_PARAM_INVALID,
                     "The data type of input1 [%s] need be int32_t.",
                     DTypeStr(input1_type).c_str())
  int32_t dims = input_1->GetTensorShape()->GetDims();
  KERNEL_CHECK_FALSE((dims == 1), KERNEL_STATUS_PARAM_INVALID,
                     "The dim of input1 [%d] need be be equal 1.", dims)
  AttrValue *attr = ctx.GetAttr("axis");
  int64_t axis = attr->GetInt();
  int32_t dim = ctx.Input(0)->GetTensorShape()->GetDims();
  KERNEL_CHECK_FALSE((axis >= -dim && axis < dim), KERNEL_STATUS_PARAM_INVALID,
                     "The data of attr %d need be >= -dim and < dim", axis)
  if (axis < 0) {axis += dim;}
  for (int32_t i = 0; i < dim; i++) {
    if (i != axis) {
      int64_t vardimSize = input_0->GetTensorShape()->GetDimSize(i);
      int64_t updatesdimSize = input_2->GetTensorShape()->GetDimSize(i);
      KERNEL_CHECK_FALSE(
          (vardimSize == updatesdimSize), KERNEL_STATUS_PARAM_INVALID,
          "The dimSize of input0 [%d] need be equal input2 [%d].", vardimSize,
          updatesdimSize)
    }
  }
  uint64_t size = input_2->GetTensorShape()->GetDimSize(axis);
  uint64_t num = input_1->NumElements();
  KERNEL_CHECK_FALSE(
      (size == num), KERNEL_STATUS_PARAM_INVALID,
      "The number of input1 [%d] need be equal input2.dimsize(axis) [%d].", num,
      size)
  KERNEL_LOG_DEBUG(
      "InplaceIndexAddCpuKernel[%s], input0: size[%llu];"
      "input1: size[%llu],input2: size[%llu], output: size[%llu].",
      ctx.GetOpType().c_str(), input_0->GetDataSize(), input_1->GetDataSize(),
      input_2->GetDataSize(), output->GetDataSize());

  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t InplaceIndexAddCpuKernel::InplaceIndexAddCompute(
    CpuKernelContext &ctx) {
  auto in0 = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  int32_t dim = ctx.Input(0)->GetTensorShape()->GetDims();
  int64_t data_num = ctx.Input(0)->NumElements();
  auto in1 = reinterpret_cast<int32_t *>(ctx.Input(1)->GetData());
  int64_t num = ctx.Input(1)->NumElements();
  auto in2 = reinterpret_cast<T *>(ctx.Input(2)->GetData());
  std::vector<int32_t> ind1, ind2;
  Index(ctx, ind1, ind2);
  uint32_t num1 = ind1.size(), num2 = ind2.size();
  if (dim <= 1) {
    for (int64_t i = 0; i < num; i++) {
      int32_t k = *(in1 + i);
      *(in0 + k) += *(in2 + i);
    }
  } else {
    if (num == 0) KERNEL_LOG_ERROR("num could not be 0.");
    data_num = data_num / num * num1;
    if (data_num >= kParallelDataNumSameShape) {
      uint32_t min_core_num = 1;
      uint32_t max_core_num = std::max(
          min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
      if (data_num <= kParallelDataNumMid) {
        max_core_num = std::min(max_core_num, 2U);  // up to 4 cpu cores
      }
      if (max_core_num > num1) max_core_num = num1;
      if (max_core_num == 0) KERNEL_LOG_ERROR("max_core_num could not be 0.");
      auto sharder = [&](int64_t start, int64_t end) {
        SpecialCompute<T>(ctx, ind1, start, end);
      };
      KERNEL_HANDLE_ERROR(
          CpuKernelUtils::ParallelFor(ctx, num1, num1 / max_core_num, sharder),
          "InpalceIndexAdd Compute failed.")
      SpecialCompute<T>(ctx, ind2, 0, num2);
    } else {
      std::vector<int32_t> ind;
      for (int64_t i = 0; i < num; i++) {
        ind.push_back(i);
      }
      SpecialCompute<T>(ctx, ind, 0, num);
    }
  }
  auto var_data = ctx.Input(0)->GetData();
  auto output_data = ctx.Output(0)->GetData();
  auto copy_size = ctx.Input(0)->GetDataSize();
  memcpy_s(output_data, copy_size, var_data, copy_size);
  return KERNEL_STATUS_OK;
}

uint32_t InplaceIndexAddCpuKernel::Index(CpuKernelContext &ctx,
                                         std::vector<int32_t> &x1,
                                         std::vector<int32_t> &x2) {
  auto in1 = reinterpret_cast<int32_t *>(ctx.Input(1)->GetData());
  int64_t num = ctx.Input(1)->NumElements();
  AttrValue *attr = ctx.GetAttr("axis");
  int64_t axis = attr->GetInt();
  int32_t dim = ctx.Input(0)->GetTensorShape()->GetDims();
  if (axis < 0) {axis += dim;}
  int64_t num1 = ctx.Input(0)->GetTensorShape()->GetDimSize(axis);
  for (int64_t i = 0; i < num; i++) {
    int32_t k = *(in1 + i);
    if (k < 0 || k >= num1) {
      KERNEL_LOG_ERROR("The value of indices need be > 0 and < num1.");
    }
  }
  int64_t max = num;
  if (num < num1) max = num1;
  std::vector<int32_t> pos, count;
  for (int64_t i = 0; i < max; i++) {
    pos.push_back(0);
    count.push_back(0);
  }
  for (int64_t i = 0; i < num; i++) {
    int32_t k = *(in1 + i);
    pos[k]++;
  }
  for (int64_t i = 0; i < num; i++) {
    int32_t k = *(in1 + i);
    if (pos[k] == 1) {
      x1.push_back(i);
    }
    if (pos[k] > 1 && count[k] > 0) {
      x2.push_back(i);
    }
    if (pos[k] > 1 && count[k] == 0) {
      x1.push_back(i);
      count[k]++;
    }
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t InplaceIndexAddCpuKernel::SpecialCompute(CpuKernelContext &ctx,
                                                  std::vector<int32_t> ind,
                                                  int64_t start, int64_t end) {
  std::vector<int32_t> pos1, pos2;
  std::vector<int64_t> stride1, stride2;
  AttrValue *attr = ctx.GetAttr("axis");
  int64_t axis = attr->GetInt();
  int32_t dim = ctx.Input(0)->GetTensorShape()->GetDims();
  if (axis < 0) {axis += dim;}
  Select(ctx.Input(0), axis, 0, pos1);
  Select(ctx.Input(kIndex), axis, 0, pos2);
  Stride(ctx.Input(0), stride1);
  Stride(ctx.Input(kIndex), stride2);
  int64_t str1 = stride1[axis];
  int64_t str2 = stride2[axis];
  auto in0 = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  auto in2 = reinterpret_cast<T *>(ctx.Input(2)->GetData());
  auto in1 = reinterpret_cast<int32_t *>(ctx.Input(1)->GetData());
  for (int64_t i = start; i < end; i++) {
    int32_t index = *(in1 + ind[i]);
    for (uint32_t j = 0; j < pos1.size(); j++) {
      int32_t x1 = pos1[j] + str1 * index;
      int32_t x2 = pos2[j] + str2 * ind[i];
      *(in0 + x1) += *(in2 + x2);
    }
  }
  return KERNEL_STATUS_OK;
}

uint32_t InplaceIndexAddCpuKernel::Stride(Tensor *tensor,
                                          std::vector<int64_t> &strides) {
  std::vector<int64_t> dims = tensor->GetTensorShape()->GetDimSizes();
  for (uint32_t j = 0; j < dims.size() - 1; j++) {
    int64_t t = 1;
    for (uint32_t i = j + 1; i < dims.size(); i++) {
      t *= dims[i];
    }
    strides.push_back(t);
  }
  strides.push_back(1);
  return KERNEL_STATUS_OK;
}

uint32_t InplaceIndexAddCpuKernel::Select(Tensor *tensor, int32_t axis,
                                          int32_t index,
                                          std::vector<int32_t> &pos) {
  std::vector<int64_t> dims = tensor->GetTensorShape()->GetDimSizes();
  std::vector<int64_t> strides;
  Stride(tensor, strides);
  int64_t stride = strides[axis];
  dims.erase(dims.begin() + axis);
  strides.erase(strides.begin() + axis);
  int32_t k = 0;
  while (dims.size() > 0) {
    int32_t in = dims.size() - 1;
    if (k == 0) {
      k++;
      pos.push_back(0);
      for (int32_t i = 1; i < dims[in]; i++) {
        pos.push_back(pos[i - 1] + strides[in]);
      }
    } else {
      DoCompute(pos, strides, dims[in], in);
    }
    dims.pop_back();
  }  // while end
  if (index > 0) {
    for (uint32_t i = 0; i < pos.size(); i++) {
      pos[i] += stride * index;
    }
  }

  return KERNEL_STATUS_OK;
}

uint32_t InplaceIndexAddCpuKernel::DoCompute(std::vector<int32_t> &pos,
                                             std::vector<int64_t> &strides,
                                             int64_t k, int32_t in) {
  int32_t pi = pos.size();
  for (uint32_t i = 1; i < k; i++) {
    uint32_t t = i;
    for (uint32_t j = pi * t; j < pi * (t + 1); j++) {
      pos.push_back(pos[j - pi] + strides[in]);
    }
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kInplaceIndexAdd, InplaceIndexAddCpuKernel);
}  // namespace aicpu