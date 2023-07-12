/**
 * Copyright (c) 2022-2022 Huawei Technologies Co., Ltd.  All rights reserved.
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

#include "strided_slice_grad.h"

#include <atomic>
#include <bitset>
#include <vector>

#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "securec.h"
#include "status.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/kernel_util.h"

namespace {
struct StridedSliceGradAttr {
  int64_t *begin_mask_;
  int64_t *end_mask_;
  int64_t *ellipsis_mask_;
  int64_t *new_axis_mask_;
  int64_t *shrink_axis_mask_;
  int64_t shape_dim_output;
  int64_t slice_len;
};
struct StridedSliceGradInput {
  std::vector<int64_t> *begin_;
  std::vector<int64_t> *end_;
  std::vector<int64_t> *strides_;
  std::vector<int64_t> *x_shape_;
  std::vector<int64_t> *output_shape_value_;
};
const char *kStridedSliceGrad = "StridedSliceGrad";
const uint32_t kInputNum = 5;
const uint32_t kOutputNum = 1;
const uint32_t index_two = 2;
const uint32_t index_three = 3;
constexpr size_t kStridedSliceGradMaxInputShapeSize = 8;
}  // namespace

namespace aicpu {
std::vector<bool> Dec2Bin(const int64_t &mask) {
  auto mask_str = std::bitset<kStridedSliceGradMaxInputShapeSize>(mask).to_string();
  int64_t dim_idx = 0;
  std::vector<bool> result(kStridedSliceGradMaxInputShapeSize, false);
  for (int64_t i = mask_str.size() - 1; i >= 0; i--) {
    if (mask_str[i] == '1') {
      result[dim_idx] = true;
    }
    dim_idx++;
  }
  return result;
}

void ParseStrideSliceGradMasksST(StridedSliceGradInput *SGInput, StridedSliceGradAttr *SGAttr) {
  std::vector<int64_t> &_begin_attr = *SGInput->begin_;
  std::vector<int64_t> &_end_attr = *SGInput->end_;
  std::vector<int64_t> &_stride_attr = *SGInput->strides_;
  int64_t &begin_mask_a = *SGAttr->begin_mask_;
  auto begin_mask = Dec2Bin(begin_mask_a);
  int64_t &end_mask_a = *SGAttr->end_mask_;
  auto end_mask = Dec2Bin(end_mask_a);
  int64_t &ellipsis_mask_a = *SGAttr->ellipsis_mask_;
  auto ellipsis_mask = Dec2Bin(ellipsis_mask_a);
  int64_t &new_axis_mask_a = *SGAttr->new_axis_mask_;
  auto new_axis_mask = Dec2Bin(new_axis_mask_a);
  int64_t &shrink_axis_mask_a = *SGAttr->shrink_axis_mask_;
  auto shrink_axis_mask = Dec2Bin(shrink_axis_mask_a);
  std::vector<int64_t> &input_shape = *SGInput->x_shape_;
  std::vector<int64_t> &output_shape = *SGInput->output_shape_value_;
  int i = 0;
  int j = 0;
  int count = 0;
  std::vector<int64_t> begin_new;
  std::vector<int64_t> end_new;
  std::vector<int64_t> stride_new;
  while (i < SGAttr->shape_dim_output || j < SGAttr->slice_len) {
    int64_t begin_j;
    int64_t end_j;
    int64_t stride_j;
    if (j < SGAttr->slice_len) {
      begin_j = _begin_attr[j];
      end_j = _end_attr[j];
      stride_j = _stride_attr[j];
      if (begin_mask[j]) {
        begin_j = _stride_attr[j] < 0 ? static_cast<int64_t>(output_shape[i]) - 1 : 0;
      }
      if (end_mask[j]) {
        end_j = _stride_attr[j] < 0 ? -1 : static_cast<int64_t>(output_shape[i]);
      }
      if (ellipsis_mask[j]) {
        begin_j = 0;
        end_j = static_cast<int64_t>(output_shape[i]);
        stride_j = 1;
      }
      if (new_axis_mask[j]) {
        input_shape.erase(input_shape.begin() + j - count);
        j++;
        count++;
        continue;
      }
      if (shrink_axis_mask[j]) {
        input_shape.insert(input_shape.begin() + j, 1);
        end_j = _begin_attr[j] + 1;
        stride_j = 1;
      }
      if (end_j > output_shape[i]) {
        end_j = output_shape[i];
      }
    } else {
      begin_j = 0;
      end_j = static_cast<int64_t>(output_shape[i]);
      stride_j = 1;
    }
    begin_new.push_back(begin_j);
    end_new.push_back(end_j);
    stride_new.push_back(stride_j);
    i++;
    j++;
  }
  _begin_attr.assign(begin_new.begin(), begin_new.end());
  _end_attr.assign(end_new.begin(), end_new.end());
  _stride_attr.assign(stride_new.begin(), stride_new.end());
}

void FillEmptyDimsSTGrad(std::vector<int64_t> *begin, std::vector<int64_t> *end, std::vector<int64_t> *strides,
                         std::vector<int64_t> *x_shape, std::vector<int64_t> *output_shape_value) {
  std::vector<int64_t> &_begin = *begin;
  std::vector<int64_t> &_end = *end;
  std::vector<int64_t> &_stride = *strides;
  std::vector<int64_t> &_input_shape = *x_shape;
  std::vector<int64_t> &_output_shape_value = *output_shape_value;

  for (size_t i = 0; i < kStridedSliceGradMaxInputShapeSize; i++) {
    if (i >= _input_shape.size()) {
      _input_shape.push_back(1);
    }
    if (i >= _output_shape_value.size()) {
      _output_shape_value.push_back(1);
    }
    int64_t Tim = _output_shape_value[i];
    if (i < _begin.size()) {
      _begin[i] = std::min(_begin[i] < 0 ? std::max(_begin[i] + Tim, int64_t(0)) : _begin[i], Tim - 1);
    } else {
      _begin.push_back(0);
    }

    if (i < _end.size()) {
      _end[i] = _end[i];
    } else {
      _end.push_back(i < _output_shape_value.size() ? (Tim) : 1);
    }

    if (i >= _stride.size()) {
      _stride.push_back(1);
    }
  }
}

uint32_t StridedSliceGradCpuKernel::ParseIndexGradInput(const CpuKernelContext &ctx, uint32_t index,
                                                        std::vector<int64_t> &vec) {
  Tensor *index_tensor = ctx.Input(index);
  KERNEL_CHECK_NULLPTR(index_tensor, KERNEL_STATUS_INNER_ERROR, "[%s] get input[%u] failed.", kStridedSliceGrad, index);
  int64_t tensor_size = index_tensor->NumElements();
  switch (index_tensor->GetDataType()) {
    case DT_INT32: {
      int32_t *tensor_data = static_cast<int32_t *>(index_tensor->GetData());
      vec.insert(vec.begin(), tensor_data, tensor_data + tensor_size);
      break;
    }
    case DT_INT64: {
      int64_t *tensor_data = static_cast<int64_t *>(index_tensor->GetData());
      vec.insert(vec.begin(), tensor_data, tensor_data + tensor_size);
      break;
    }
    default:
      KERNEL_LOG_ERROR("[%s] input[%u] data_tpye must be in {int32 int64}.", kStridedSliceGrad, index);
      return KERNEL_STATUS_PARAM_INVALID;
  }

  KERNEL_LOG_INFO("[%s] get input[%u]: [%s].", kStridedSliceGrad, index, VectorToString(vec).c_str());
  return KERNEL_STATUS_OK;
}

uint32_t StridedSliceGradCpuKernel::GetGradMaskAttr(const CpuKernelContext &ctx, const std::string attr,
                                                    int64_t &mask) const {
  AttrValue *mask_attr = ctx.GetAttr(attr);
  if (mask_attr != nullptr) {
    mask = mask_attr->GetInt();
  } else {
    KERNEL_LOG_WARN("[%s] can not get attr [%s].", kStridedSliceGrad, attr.c_str());
    mask = 0;
  }
  KERNEL_LOG_INFO("[%s] get attr [%s]: [%d].", kStridedSliceGrad, attr.c_str(), mask);
  return KERNEL_STATUS_OK;
}

uint32_t StridedSliceGradCpuKernel::ParseKernelGradParams(const CpuKernelContext &ctx) {
  // get inputs
  Tensor *x_tensor = ctx.Input(4);
  KERNEL_CHECK_NULLPTR(x_tensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get input[0] failed.", kStridedSliceGrad);
  x_shape_ = x_tensor->GetTensorShape()->GetDimSizes();
  KERNEL_LOG_INFO("[%s] get input[4] shape: [%s].", kStridedSliceGrad, VectorToString(x_shape_).c_str());

  KERNEL_HANDLE_ERROR(ParseIndexGradInput(ctx, 0, output_shape_value_), "[%s] parse index input failed.",
                      kStridedSliceGrad);
  KERNEL_HANDLE_ERROR(ParseIndexGradInput(ctx, 1, begin_), "[%s] parse index input failed.", kStridedSliceGrad);
  KERNEL_HANDLE_ERROR(ParseIndexGradInput(ctx, index_two, end_), "[%s] parse index input failed.", kStridedSliceGrad);
  KERNEL_HANDLE_ERROR(ParseIndexGradInput(ctx, index_three, strides_), "[%s] parse index input failed.",
                      kStridedSliceGrad);

  // get masks
  KERNEL_HANDLE_ERROR(GetGradMaskAttr(ctx, "begin_mask", begin_mask_), "[%s] get mask attr failed.", kStridedSliceGrad);
  KERNEL_HANDLE_ERROR(GetGradMaskAttr(ctx, "end_mask", end_mask_), "[%s] get mask attr failed.", kStridedSliceGrad);
  KERNEL_HANDLE_ERROR(GetGradMaskAttr(ctx, "ellipsis_mask", ellipsis_mask_), "[%s] get mask attr failed.",
                      kStridedSliceGrad);
  KERNEL_HANDLE_ERROR(GetGradMaskAttr(ctx, "new_axis_mask", new_axis_mask_), "[%s] get mask attr failed.",
                      kStridedSliceGrad);
  KERNEL_HANDLE_ERROR(GetGradMaskAttr(ctx, "shrink_axis_mask", shrink_axis_mask_), "[%s] get mask attr failed.",
                      kStridedSliceGrad);

  return KERNEL_STATUS_OK;
}

template <typename T, typename S>
bool StridedSliceGradCpuKernel::CalStridedSliceGrad(CpuKernelContext &ctx) {
  T *input = static_cast<T *>(ctx.Input(4)->GetData());
  T *output = static_cast<T *>(ctx.Output(0)->GetData());
  S shape_dim = 8;
  S input_num = ctx.Input(4)->NumElements();
  int64_t output_num = 1;
  if (input_num == 0) {
    for (size_t out_num = 0; out_num < output_shape_value_.size(); out_num++) {
      output_num = output_num * output_shape_value_[out_num];
    }
    T *res_arr = static_cast<T *>(malloc(sizeof(T) * output_num));
    for (int res_len = 0; res_len < output_num; res_len++) {
      res_arr[res_len] = static_cast<T>(0);
    }
    auto zerocpret = memcpy_s(output, output_num * sizeof(T), res_arr, output_num * sizeof(T));
    KERNEL_CHECK_FALSE((zerocpret == EOK), zerocpret, "memcpy_s error, zerocpret=[%u].", zerocpret);
    return KERNEL_STATUS_OK;
  }
  S temp_num = input_num;
  S step = 1;
  T *temp_input = static_cast<T *>(malloc(sizeof(T) * input_num));
  auto cpret = memcpy_s(temp_input, input_num * sizeof(T), input, input_num * sizeof(T));
  KERNEL_CHECK_FALSE((cpret == EOK), cpret, "memcpy_s error, cpret=[%u].", cpret);
  for (S i = shape_dim - 1; i >= 0; --i) {
    temp_num = S(temp_num * output_shape_value_[i] / x_shape_[i]);
    T *temp = static_cast<T *>(malloc(sizeof(T) * temp_num));
    auto res_set = memset_s(temp, sizeof(T) * temp_num, 0, sizeof(T) * temp_num);
    KERNEL_CHECK_FALSE((res_set == EOK), res_set, "memcpy_s error, res_set=[%u].", res_set);

    S start1 = 0;
    S start2 = 0;
    while (start1 < temp_num) {
      S id = 0;
      for (S k = begin_[i]; strides_[i] > 0 ? k < end_[i] : k > end_[i]; k += strides_[i], id++) {
        auto ret =
          memcpy_s(temp + start1 + k * step, step * sizeof(T), temp_input + start2 + id * step, step * sizeof(T));
        KERNEL_CHECK_FALSE((ret == EOK), ret, "memcpy_s error, ret=[%u].", ret);
      }
      start1 += output_shape_value_[i] * step;
      start2 += x_shape_[i] * step;
    }
    step *= output_shape_value_[i];
    temp_input = temp;
    ctx.Output(0)->GetTensorShape()->SetDimSizes({output_shape_value_[i]});
  }
  auto res = memcpy_s(output, temp_num * sizeof(T), temp_input, temp_num * sizeof(T));
  KERNEL_CHECK_FALSE((res == EOK), res, "memcpy_s error, res=[%u].", res);
  free(temp_input);
  return KERNEL_STATUS_OK;
}

template <typename T>
bool StridedSliceGradCpuKernel::StridedSliceGrad(CpuKernelContext &ctx) {
  DataType input_type = ctx.Input(0)->GetDataType();
  if (input_type == DT_INT64) {
    CalStridedSliceGrad<T, int64_t>(ctx);
  } else {
    CalStridedSliceGrad<T, int32_t>(ctx);
  }
  return KERNEL_STATUS_OK;
}

bool StridedSliceGradCpuKernel::CheckValueSupported(DataType input_shape_type, DataType input_begin_type,
                                                    DataType input_end_type, DataType input_strides_type) {
  switch (input_strides_type) {
    case DT_INT32:
    case DT_INT64:
      break;
    default:
      KERNEL_LOG_ERROR("Unsupported input strides data type[%s]", DTypeStr(input_strides_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }

  if (input_begin_type != input_strides_type) {
    KERNEL_LOG_ERROR("input begin data type[%s] must be same as input strides type[%s]",
                     DTypeStr(input_begin_type).c_str(), DTypeStr(input_strides_type).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }

  if (input_end_type != input_strides_type) {
    KERNEL_LOG_ERROR("input end data type[%s] must be same as input strides type[%s]", DTypeStr(input_end_type).c_str(),
                     DTypeStr(input_strides_type).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }

  switch (input_shape_type) {
    case DT_INT32:
    case DT_INT64:
      break;
    default:
      KERNEL_LOG_ERROR("Unsupported input shape data type[%s]", DTypeStr(input_shape_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

uint32_t StridedSliceGradCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "Check StridedSliceGrad params failed.");
  auto begin = ctx.Input(1);
  auto end = ctx.Input(2);
  auto strides = ctx.Input(3);
  auto shape = ctx.Input(0);
  auto dy = ctx.Input(4);
  shape_dim_output = ctx.Input(0)->NumElements();
  slice_len = ctx.Input(1)->NumElements();
  char ret =
    CheckValueSupported(shape->GetDataType(), begin->GetDataType(), end->GetDataType(), strides->GetDataType());
  KERNEL_CHECK_FALSE((ret == KERNEL_STATUS_OK), ret, "Check input param failed, ret=[%u].", ret);
  // parse params
  KERNEL_HANDLE_ERROR(ParseKernelGradParams(ctx), "[%s] parse kernel params failed.", kStridedSliceGrad);
  StridedSliceGradAttr SGAttr;
  SGAttr.begin_mask_ = &begin_mask_;
  SGAttr.end_mask_ = &end_mask_;
  SGAttr.ellipsis_mask_ = &ellipsis_mask_;
  SGAttr.new_axis_mask_ = &new_axis_mask_;
  SGAttr.shrink_axis_mask_ = &shrink_axis_mask_;
  SGAttr.shape_dim_output = shape_dim_output;
  SGAttr.slice_len = slice_len;
  StridedSliceGradInput SGInput;
  SGInput.begin_ = &begin_;
  SGInput.end_ = &end_;
  SGInput.strides_ = &strides_;
  SGInput.x_shape_ = &x_shape_;
  SGInput.output_shape_value_ = &output_shape_value_;
  // init params with masks
  FillEmptyDimsSTGrad(&begin_, &end_, &strides_, &x_shape_, &output_shape_value_);
  ParseStrideSliceGradMasksST(&SGInput, &SGAttr);
  FillEmptyDimsSTGrad(&begin_, &end_, &strides_, &x_shape_, &output_shape_value_);
  KERNEL_LOG_INFO("[%s] x_shape_ with masks: [%s].", kStridedSliceGrad, VectorToString(x_shape_).c_str());
  KERNEL_LOG_INFO("[%s] begin with masks: [%s].", kStridedSliceGrad, VectorToString(begin_).c_str());
  KERNEL_LOG_INFO("[%s] end with masks: [%s].", kStridedSliceGrad, VectorToString(end_).c_str());
  KERNEL_LOG_INFO("[%s] strides with masks: [%s].", kStridedSliceGrad, VectorToString(strides_).c_str());
  switch (dy->GetDataType()) {
    case DT_COMPLEX128:
      StridedSliceGrad<std::complex<double>>(ctx);
      break;
    case DT_COMPLEX64:
      StridedSliceGrad<std::complex<float>>(ctx);
      break;
    case DT_BOOL:
      StridedSliceGrad<bool>(ctx);
      break;
    case DT_FLOAT16:
      StridedSliceGrad<Eigen::half>(ctx);
      break;
    case DT_FLOAT:
      StridedSliceGrad<float>(ctx);
      break;
    case DT_DOUBLE:
      StridedSliceGrad<double>(ctx);
      break;
    case DT_UINT8:
      StridedSliceGrad<uint8_t>(ctx);
      break;
    case DT_UINT16:
      StridedSliceGrad<uint16_t>(ctx);
      break;
    case DT_UINT32:
      StridedSliceGrad<uint32_t>(ctx);
      break;
    case DT_UINT64:
      StridedSliceGrad<uint64_t>(ctx);
      break;
    case DT_INT8:
      StridedSliceGrad<int8_t>(ctx);
      break;
    case DT_INT16:
      StridedSliceGrad<int16_t>(ctx);
      break;
    case DT_INT32:
      StridedSliceGrad<int32_t>(ctx);
      break;
    case DT_INT64:
      StridedSliceGrad<int64_t>(ctx);
      break;
    default:
      KERNEL_LOG_ERROR("Unsupported input dy data type[%s]", DTypeStr(dy->GetDataType()).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  };
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kStridedSliceGrad, StridedSliceGradCpuKernel);
}  // namespace aicpu