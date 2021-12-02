/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/cpu/tensor_copy_slices_cpu_kernel.h"
#include <functional>
#include <unordered_map>
#include "abstract/utils.h"
#include "backend/kernel_compiler/common_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kTensorCopySlicesInputsNum = 2;
constexpr size_t kTensorCopySlicesOutputsNum = 1;
}  // namespace

void TensorCopySlicesCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto update_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  auto output_shape = AnfAlgo::GetOutputInferShape(kernel_node, 0);

  CastShapeSizeToLong(input_shape, &input_shape_);
  CastShapeSizeToLong(update_shape, &update_shape_);
  CastShapeSizeToLong(output_shape, &output_shape_);

  begin_ = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, kAttrBegin);
  end_ = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, kAttrEnd);
  strides_ = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, kAttrStrides);
  data_type_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);

  FillEmptyDims(kernel_node);
  output_shape_ = input_shape_;
  FillUpdateDim();
  CheckAtrrAndShapeValid(kernel_node);
}

bool TensorCopySlicesCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> & /* workspace */,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kTensorCopySlicesInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kTensorCopySlicesOutputsNum, kernel_name_);

  auto input_addr = reinterpret_cast<uint8_t *>(inputs[0]->addr);
  auto update_addr = reinterpret_cast<uint8_t *>(inputs[1]->addr);
  auto output_addr = reinterpret_cast<uint8_t *>(outputs[0]->addr);

  if (memcpy_s(output_addr, outputs[0]->size, input_addr, inputs[0]->size) != EOK) {
    MS_LOG(EXCEPTION) << "TensorCopySlices memcpy input failed";
  }

  // Do Copy Slices
  if (data_type_ == kNumberTypeFloat16) {
    DoCopySlices<float16>(update_addr, output_addr);
  } else if (data_type_ == kNumberTypeFloat32) {
    DoCopySlices<float>(update_addr, output_addr);
  } else if (data_type_ == kNumberTypeFloat64) {
    DoCopySlices<double>(update_addr, output_addr);
  } else if (data_type_ == kNumberTypeInt32) {
    DoCopySlices<int32_t>(update_addr, output_addr);
  } else if (data_type_ == kNumberTypeInt64) {
    DoCopySlices<int64_t>(update_addr, output_addr);
  } else if (data_type_ == kNumberTypeBool) {
    DoCopySlices<bool>(update_addr, output_addr);
  } else {
    MS_LOG(EXCEPTION) << "DataType:" << data_type_ << " not support";
  }
  return true;
}

template <typename T>
void TensorCopySlicesCPUKernel::DoCopySlices(const void *update, void *output) {
  int64_t dim_offset[DIMENSION_8D - 1];
  dim_offset[6] = input_shape_[7];
  dim_offset[5] = input_shape_[6] * dim_offset[6];
  dim_offset[4] = input_shape_[5] * dim_offset[5];
  dim_offset[3] = input_shape_[4] * dim_offset[4];
  dim_offset[2] = input_shape_[3] * dim_offset[3];
  dim_offset[1] = input_shape_[2] * dim_offset[2];
  dim_offset[0] = input_shape_[1] * dim_offset[1];

  size_t update_offset = 0;
  int64_t dim0, dim1, dim2, dim3, dim4, dim5, dim6, dim7;
  for (dim0 = begin_[0]; dim0 < end_[0]; dim0 += strides_[0]) {
    for (dim1 = begin_[1]; dim1 < end_[1]; dim1 += strides_[1]) {
      for (dim2 = begin_[2]; dim2 < end_[2]; dim2 += strides_[2]) {
        for (dim3 = begin_[3]; dim3 < end_[3]; dim3 += strides_[3]) {
          for (dim4 = begin_[4]; dim4 < end_[4]; dim4 += strides_[4]) {
            for (dim5 = begin_[5]; dim5 < end_[5]; dim5 += strides_[5]) {
              for (dim6 = begin_[6]; dim6 < end_[6]; dim6 += strides_[6]) {
                for (dim7 = begin_[7]; dim7 < end_[7]; dim7 += strides_[7]) {
                  int64_t output_offset = dim0 * dim_offset[0] + dim1 * dim_offset[1] + dim2 * dim_offset[2] +
                                          dim3 * dim_offset[3] + dim4 * dim_offset[4] + dim5 * dim_offset[5] +
                                          dim6 * dim_offset[6] + dim7;
                  *((T *)output + output_offset) = *((T *)update + update_offset);
                  update_offset++;
                }
              }
            }
          }
        }
      }
    }
  }
}

void TensorCopySlicesCPUKernel::FillEmptyDims(const CNodePtr &kernel_node) {
  for (size_t i = 0; i < kMaxDims; i++) {
    if (i < begin_.size()) {
      int64_t dim = input_shape_[i];
      begin_[i] = std::min(begin_[i] < 0 ? std::max(begin_[i] + dim, static_cast<int64_t>(0)) : begin_[i], dim - 1);
    } else {
      begin_.push_back(0);
    }

    if (i < end_.size()) {
      int64_t dim = input_shape_[i];
      end_[i] = std::max(end_[i] < 0 ? end_[i] + dim : std::min(end_[i], dim), static_cast<int64_t>(-1));
    } else {
      end_.push_back(i < input_shape_.size() ? input_shape_[i] : 1);
    }

    if (i >= strides_.size()) {
      strides_.push_back(1);
    }

    if (i >= input_shape_.size()) {
      input_shape_.push_back(1);
    }
  }
}

void TensorCopySlicesCPUKernel::FillUpdateDim() {
  for (size_t i = 0; i < kMaxDims; i++) {
    if (begin_[i] <= end_[i] && strides_[i] > 0) {
      update_shape_.push_back((end_[i] - 1 - begin_[i]) / strides_[i] + 1);
    } else if (begin_[i] > end_[i] && strides_[i] < 0) {
      update_shape_.push_back((end_[i] - begin_[i] + 1) / strides_[i] + 1);
    } else {
      update_shape_.push_back(0);
    }
  }
}

void TensorCopySlicesCPUKernel::CheckAtrrAndShapeValid(const CNodePtr &kernel_node) {
  auto update_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  size_t total_update_num = std::accumulate(update_shape.begin(), update_shape.end(), 1, std::multiplies<size_t>());
  if (begin_.size() != end_.size() || end_.size() != strides_.size()) {
    MS_LOG(EXCEPTION) << "Invalid attr begin:" << begin_ << " end:" << end_ << " strides:" << strides_;
  }
  auto len = begin_.size();
  size_t total_input_num = 1;
  for (size_t i = 0; i < len; ++i) {
    total_input_num *= ((end_[i] - begin_[i]) / strides_[i]);
  }
  if (total_input_num != total_update_num) {
    MS_LOG(EXCEPTION) << "Invalid update_shape:" << update_shape << ". Maybe you need to broadcast it.";
  }
}
}  // namespace kernel
}  // namespace mindspore
