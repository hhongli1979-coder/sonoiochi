/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef ENABLE_X86_SSE
#include <string>
#include <vector>
#include <algorithm>
#include <map>
#include "backend/kernel_compiler/cpu/optimization/reduce_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "backend/kernel_compiler/cpu/error/errorcode.h"

namespace mindspore {
namespace kernel {
constexpr size_t kReduceTypeMax = 1;
constexpr size_t kReduceTypeMean = 2;
constexpr size_t kReduceTypeSum = 3;
constexpr size_t kReduceTypeMin = 4;
constexpr size_t kReduceTypeProd = 5;
constexpr size_t kReduceTypeSumSquare = 6;
constexpr size_t kReduceTypeSumASum = 7;
constexpr size_t kReduceTypeSumAll = 8;
// const size_t kMaxDim = 100;

static std::map<std::string, int> reduce_types_map_ = {{"ReduceMax", 1},  {"ReduceMean", 2}, {"ReduceSum", 3},
                                                       {"ReduceMin", 4},  {"ReduceProd", 5}, {"ReduceSumSquare", 6},
                                                       {"ReduceASum", 7}, {"ReduceAll", 8}};

void ReduceCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::string kernel_name = AnfAlgo::GetCNodeName(kernel_node);
  reduce_type_ = reduce_types_map_[kernel_name];
  if (reduce_type_ == 0) {
    MS_LOG(EXCEPTION) << "Array reduce kernel type " << kernel_name << " is not supported.";
  }
  // data_type_ = kNumberTypeFloat32;
  // data_type_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  data_type_ = AnfAlgo::GetPrevNodeOutputInferDataType(kernel_node, 0);
  MS_LOG(INFO)<<"data_type_:"<<data_type_;
  switch (reduce_type_) {
    case kReduceTypeMax: {
      reducer_ = ReduceMax;
      break;
    }
    case kReduceTypeMean: {
      reducer_ = ReduceMean;
      break;
    }
    case kReduceTypeSum: {
      reducer_ = ReduceSum;
      break;
    }
    case kReduceTypeMin: {
      reducer_ = ReduceMin;
      int_reducer_ = IntReduceMin;
      break;
    }
    case kReduceTypeProd: {
      reducer_ = ReduceProd;
      int_reducer_ = IntReduceProd;
      break;
    }
    case kReduceTypeSumSquare: {
      reducer_ = ReduceSum;
      break;
    }
    case kReduceTypeSumASum: {
      reducer_ = ReduceSum;
      break;
    }
    case kReduceTypeSumAll: {
      bool_reducer_ = ReduceAll;
      break;
    }
    default:
      MS_LOG(EXCEPTION) << "Reduce unsupported reduce: " << kernel_name;
  }
  ctx_ = session::Context::GetInstance();
  thread_count_ = ctx_->GetThreadCount();
  shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);  // axes_ = shape_
  MS_LOG(INFO) << "shape:" << shape_;                     //
  if (shape_.empty()) {
    shape_.push_back(1);
  }

  MS_LOG(INFO) << "left_dims_:" << left_dims_ << " stride_:" << stride_;
  reduce_param_ = reinterpret_cast<ReduceParameter *>(malloc(sizeof(ReduceParameter)));
  reduce_param_->reduce_to_end_ = false;
  reduce_param_->mode_ = reduce_type_;
  reduce_param_->coeff = 1.0;
  MS_LOG(INFO) << "shape1:" << shape_;
  auto ret = CheckParameter(kernel_node);
  //  reduce_param_->num_axes_ = axis_.size();
  MS_LOG(INFO) << "shape:2" << shape_;
  if (ret != RET_OK) {
    MS_LOG(EXCEPTION) << "Reduce initialization failed";
  }

  CalculateTmpBufferSize();
  MS_LOG(INFO) << "shape3:" << shape_;
  CalculateInnerOuterSize();
  MS_LOG(INFO) << "shape4:" << shape_;
  ret = MallocTmpBuffer();
  if (ret != RET_OK) {
    FreeTmpBuffer();
  }

  for (size_t i = 0; i < shape_.size(); ++i) {
    if (shape_[i] <= 0) {
      MS_LOG(EXCEPTION) << "shape value is invalid.";
    }
    left_dims_ *= shape_[i];
  }
  MS_LOG(INFO) << "axis_:" << axis_;
  for (size_t i = 0; i < axis_.size(); ++i) {
    stride_ *= shape_[axis_[i]];
  }
  if (stride_ <= 0) {
    MS_LOG(EXCEPTION) << "stride_ must greater than zero.";
  }
  left_dims_ = left_dims_ / stride_;

  MS_LOG(INFO) << "Reduce initialization succeed!";
}

void ReduceCPUKernel::CalculateInnerOuterSize() {
  outer_sizes_.clear();
  inner_sizes_.clear();
  axis_sizes_.clear();
  auto tmp_shape = shape_;
  for (auto i = 0; i < reduce_param_->num_axes_; ++i) {
    int axis = axis_[i];
    auto outer_size = 1;
    for (int j = 0; j < axis; j++) {
      outer_size *= tmp_shape.at(j);
    }
    outer_sizes_.emplace_back(outer_size);
    auto inner_size = 1;
    for (int k = axis + 1; k < static_cast<int>(tmp_shape.size()); k++) {
      inner_size *= tmp_shape.at(k);
    }
    inner_sizes_.emplace_back(inner_size);
    axis_sizes_.emplace_back(tmp_shape.at(axis));
    tmp_shape.at(axis) = 1;
  }
}

void ReduceCPUKernel::CalculateTmpBufferSize() {
  buffer_sizes_.clear();
  auto input_shape = shape_;
  // calculate size of buffer to malloc for each reducing axis
  for (auto i = 0; i < reduce_param_->num_axes_; i++) {
    size_t size = 1;
    for (size_t j = 0; j < input_shape.size(); j++) {
      if (axis_[i] != j) {
        size *= input_shape.at(j);
      }
    }
    buffer_sizes_.emplace_back(size);
    input_shape.at(axis_[i]) = 1;
  }
  MS_LOG(INFO)<<"buffer_sizes_:" <<buffer_sizes_;
}

int ReduceCPUKernel::MallocTmpBuffer() {
  data_buffers_.clear();
  for (auto size : buffer_sizes_) {
    void *buffer = nullptr;

    if (data_type_ == kNumberTypeFloat32) {
      buffer = malloc(size * sizeof(float));
    } else if (data_type_ == kNumberTypeBool) {
      buffer = malloc(size * sizeof(bool));
    } else {
      buffer = malloc(size * sizeof(int));
    }
    if (buffer == nullptr) {
      MS_LOG(ERROR) << "Malloc data failed.";
      return RET_ERROR;
    }
    data_buffers_.emplace_back(buffer);
  }
  return RET_OK;
}

void ReduceCPUKernel::FreeTmpBuffer() {
  for (auto &buffer : data_buffers_) {
    if (buffer != nullptr) {
      free(buffer);
      buffer = nullptr;
    }
  }
  data_buffers_.clear();
  if (reduce_param_ != nullptr) {
    free(reduce_param_);
    reduce_param_ = nullptr;
  }
}

void ReduceCPUKernel::HandleASumAndSumSquare(void *input, int num) {
  if (data_type_ == kNumberTypeBool) {
    return;
  }
  if (reduce_param_->mode_ == static_cast<int>(kReduceTypeSumASum)) {
    if (data_type_ == kNumberTypeFloat32) {
      float *data = reinterpret_cast<float *>(input);
      if (data == nullptr) {
        return;
      }
      num = num / sizeof(float);
      for (int i = 0; i < num; ++i) {
        if (data[i] < 0.0f) {
          data[i] = 0.0f - data[i];
        }
      }
    } else {
      int *data = reinterpret_cast<int *>(input);
      if (data == nullptr) {
        return;
      }
      num = num / sizeof(int);
      for (int i = 0; i < num; ++i) {
        if (data[i] < 0.0f) {
          data[i] = 0.0f - data[i];
        }
      }
    }
  } else if (reduce_param_->mode_ == static_cast<int>(kReduceTypeSumSquare)) {
    if (data_type_ == kNumberTypeFloat32) {
      float *data = reinterpret_cast<float *>(input);
      num = num / sizeof(float);
      for (int i = 0; i < num; ++i) {
        data[i] = data[i] * data[i];
      }
    } else {
      int *data = reinterpret_cast<int *>(input);
      num = num / sizeof(int);
      for (int i = 0; i < num; ++i) {
        data[i] = data[i] * data[i];
      }
    }
  }
}

int ReduceCPUKernel::CallReduceUnit(int task_id) {
  int ret = RET_OK;
  if (data_type_ == kNumberTypeFloat32) {
    ret = reducer_(outer_size_, inner_size_, axis_size_, static_cast<const float *>(src_data_),
                   static_cast<float *>(dst_data_), task_id, thread_count_);
  } else if (data_type_ == kNumberTypeBool) {
    ret = bool_reducer_(outer_size_, inner_size_, axis_size_, static_cast<const bool *>(src_data_),
                        static_cast<bool *>(dst_data_), task_id, thread_count_);
  } else {
    ret = int_reducer_(outer_size_, inner_size_, axis_size_, static_cast<const int *>(src_data_),
                       static_cast<int *>(dst_data_), task_id, thread_count_);
  }

  return ret;
}

int ReduceImpl(void *cdata, int task_id) {
  auto reduce = reinterpret_cast<ReduceCPUKernel *>(cdata);
  auto error_code = reduce->CallReduceUnit(task_id);
  if (error_code != RET_OK) {
    MS_LOG(WARNING) << "Reduce Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

bool ReduceCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspaces*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
  auto t1 = std::chrono::steady_clock::now();
  size_t out_float_size = left_dims_ * sizeof(float);
  size_t in_float_size = stride_ * out_float_size;
//  MS_LOG(INFO) << "out_float_size:" << out_float_size << " outputs[0]->size:" << outputs[0]->size;
//  MS_LOG(INFO) << "in_float_size:" << in_float_size << " inputs[0]->size:" << inputs[0]->size;
  if (inputs[0]->size != in_float_size || outputs[0]->size != out_float_size) {
    MS_LOG(EXCEPTION) << "invalid input or output data size!";
  }
  src_data_ = inputs[0]->addr;
  dst_data_ = outputs[0]->addr;
  int in_size = inputs[0]->size;
  HandleASumAndSumSquare(src_data_, in_size);
  for (size_t i = 0; i < static_cast<size_t>(reduce_param_->num_axes_); ++i) {
//    MS_LOG(INFO)<<"reduce_param_->num_axes_:"<<reduce_param_->num_axes_;
    if (i != static_cast<size_t>(reduce_param_->num_axes_ - 1)) {
      dst_data_ = data_buffers_.at(i);
    } else {
      dst_data_ = outputs[0]->addr;
    }
    outer_size_ = outer_sizes_.at(i);
    inner_size_ = inner_sizes_.at(i);
    axis_size_ = axis_sizes_.at(i);
//    MS_LOG(INFO)<<"outer_size_:"<<outer_size_<<" inner_size_:"<<inner_size_<<" axis_size_:"<<axis_size_;
    auto error_code = ParallelLaunch(ctx_->GetThreadPoolPtr(), ReduceImpl, this, thread_count_);
    if (error_code != RET_OK) {
      MS_LOG(EXCEPTION) << "Reduce run error, error_code[" << error_code << "]";
      return false;
    }
    src_data_ = dst_data_;
  }
  if (reduce_param_->reduce_to_end_ && abs(reduce_param_->coeff - 1.0f) > 1e-5) {
    int out_size = inputs[0]->size / sizeof(float);
    auto ret = CalculateCoeffOutput(dst_data_, out_size);
    if (ret != RET_OK) {
      return false;
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  MS_LOG(INFO) << "Reduce cost time: " << std::chrono::duration<double, std::micro>(t2 - t1).count();
  return true;
}

int ReduceCPUKernel::CalculateCoeffOutput(void *output, int num) {
  if (data_type_ != kNumberTypeFloat32) {
    return RET_ERROR;
  }
  if (output == nullptr) {
    return RET_NULL_PTR;
  }
  float *out_data = reinterpret_cast<float *>(output);
  for (int i = 0; i < num; ++i) {
    out_data[i] *= reduce_param_->coeff;
  }
  return RET_OK;
}

int ReduceCPUKernel::CheckParameter(const CNodePtr &kernel_node) {
  auto axis_addr = AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr(AXIS);
  if (axis_addr->isa<ValueTuple>() || axis_addr->isa<ValueList>()) {
    std::vector<int> attr_axis;
    std::vector<int64_t> attr_axis_me = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, AXIS);
    reduce_param_->num_axes_ = attr_axis_me.size();
    (void)std::transform(attr_axis_me.begin(), attr_axis_me.end(), std::back_inserter(attr_axis),
                         [](const int64_t &value) { return static_cast<int>(value); });
    MS_LOG(INFO) << "attr_axis:" << attr_axis;
    size_t input_rank = shape_.size();
    MS_LOG(INFO) << "input_rank:" << input_rank;
    if (static_cast<size_t>(reduce_param_->num_axes_) > input_rank) {
      MS_LOG(ERROR) << "Reduce op invalid num of reduce axes " << reduce_param_->num_axes_ << " larger than input rank "
                    << input_rank;
      return RET_ERROR;
    }
    if (reduce_param_->num_axes_ > REDUCE_MAX_AXES_NUM) {
      MS_LOG(ERROR) << "Reduce axes number " << reduce_param_->num_axes_ << " is larger than the max number "
                    << REDUCE_MAX_AXES_NUM;
      return RET_ERROR;
    }
    MS_LOG(INFO) << "reduce_param_->num_axes_:" << reduce_param_->num_axes_;
    for (size_t i = 0; i < static_cast<size_t>(reduce_param_->num_axes_); ++i) {
      if (attr_axis[i] < -static_cast<int>(input_rank) || attr_axis[i] >= static_cast<int>(input_rank)) {
        MS_LOG(ERROR) << "Reduce got invalid axis " << attr_axis[i] << ", axis should be in ["
                      << -static_cast<int>(input_rank) << ", " << input_rank - 1 << "].";
        return RET_ERROR;
      }
      if (attr_axis[i] < 0) {
        attr_axis[i] += static_cast<int>(input_rank);
      }
      axis_.push_back(attr_axis[i]);
    }
    if (reduce_param_->reduce_to_end_) {
      // actual num of axes to reduce
      int min_axis = *std::min_element(attr_axis.begin(), attr_axis.end());
      reduce_param_->num_axes_ = static_cast<int>(input_rank) - min_axis;
      for (auto i = 0; i < reduce_param_->num_axes_; ++i) {
        axis_.push_back(min_axis + i);
      }
    }
    if (attr_axis.empty()) {
      for (size_t i = 0; i < input_rank; ++i) {
        axis_.push_back(i);
      }
      reduce_param_->num_axes_ = static_cast<int>(input_rank);
    }
    //    else {
    //      for (auto axis : attr_axis) {
    //        while (axis < 0) {
    //          axis += SizeToInt(shape_.size());
    //        }
    //        if (IntToSize(axis) >= (shape_.size())) {
    //          MS_LOG(EXCEPTION) << "axis value is oversize.";
    //        }
    //        axis_.push_back(IntToSize(axis));
    //      }
    //    }
  } else if (axis_addr->isa<Int64Imm>()) {
    MS_LOG(INFO) << "axis_addr is Int64Imm";
    int axis = static_cast<int64_t>(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, AXIS));
    MS_LOG(INFO) << "axis:" << axis;
    while (axis < 0) {
      axis += SizeToInt(shape_.size());
    }
    if (IntToSize(axis) >= shape_.size()) {
      MS_LOG(EXCEPTION) << "axis value is oversize.";
    }
    axis_.push_back(axis);
    reduce_param_->num_axes_ = axis_.size();
  } else {
    MS_LOG(EXCEPTION) << "Attribute axis type is invalid.";
  }

  return RET_OK;
}

}  // namespace kernel
}  // namespace mindspore

#endif
