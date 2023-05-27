/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ctc_loss_kernels.h"
#include <limits>
#include "common/kernel_errcode.h"
#include "common/kernel_log.h"
#include "common/types.h"

namespace aicpu {
uint32_t CTCLossKernel::ParseKernelParam() {
  ::google::protobuf::Map<::std::string, ::aicpuops::AttrValue> nodedef_attrs = node_def_.attrs();
  // attrs
  preprocess_collapse_repeated_ = nodedef_attrs["preprocess_collapse_repeated"].b();
  ctc_merge_repeated_ = nodedef_attrs["ctc_merge_repeated"].b();
  ignore_longer_outputs_than_inputs_ = nodedef_attrs["ignore_longer_outputs_than_inputs"].b();
  // input_0: inputs
  aicpuops::Tensor inputs_tensor = node_def_.inputs(0);
  input_dtype_ = static_cast<::aicpuops::DataType>(inputs_tensor.tensor_type());
  ::aicpuops::TensorShape inputs_shape = inputs_tensor.tensor_shape();
  if (inputs_shape.dim().size() != 3) {
    AICPU_LOGE("shape size invalid: %d", inputs_shape.dim_size());
    return kAicpuKernelStateInvalid;
  }
  max_time = inputs_shape.dim(0).size();
  batch_size = inputs_shape.dim(1).size();
  auto num_classes_raw = inputs_shape.dim(2).size();
  if (num_classes_raw > std::numeric_limits<int>::max()) {
    AICPU_LOGE("num_classes_raw out of range: %lld", inputs_shape.dim_size());
    return kAicpuKernelStateInvalid;
  }
  num_classes = static_cast<int>(num_classes_raw);
  // input_1: labels_indices
  auto indices_tensor = node_def_.inputs(1);
  auto indices_shape = indices_tensor.tensor_shape();
  indices_len = indices_shape.dim(0).size();
  indices_width = indices_shape.dim(1).size();

  // input_2: labels_values
  auto values_tensor = node_def_.inputs(2);
  auto values_shape = values_tensor.tensor_shape();
  values_len = values_shape.dim(0).size();
  if (indices_len != values_len) {
    AICPU_LOGE("inconsistent label size, labels_indices size: %d,  labels_values size: %d", indices_len, values_len);
    return kAicpuKernelStateInvalid;
  }

  // input_3: seq_len
  aicpuops::Tensor seq_len_tensor = node_def_.inputs(3);
  seq_len_len = seq_len_tensor.tensor_shape().dim(0).size();
  if (batch_size != seq_len_len) {
    AICPU_LOGE("inconsistent batch size, inputs.dim1: %d, seq_len.dim0: %d", batch_size, seq_len_len);
    return kAicpuKernelStateInvalid;
  }
  if (batch_size == 0) {
    AICPU_LOGE("batch_size is 0!");
    return kAicpuKernelStateInvalid;
  }
  AICPU_LOGI(
    "parse done, max_time: %d, batch_size: %d, num_classes: %d, preprocess_collapse_repeated: %d, "
    "ctc_merge_repeated:%d, ignore_longer_outputs_than_inputs:%d",
    max_time, batch_size, num_classes, preprocess_collapse_repeated_, ctc_merge_repeated_,
    ignore_longer_outputs_than_inputs_);
  return kAicpuKernelStateSucess;
}

uint32_t CTCLossKernel::DoCompute() {
  if (input_dtype_ == aicpuops::DataType::MS_FLOAT32) {
    return CalCTCLoss<float>();
  } else if (input_dtype_ == aicpuops::DataType::MS_FLOAT64) {
    return CalCTCLoss<double>();
  } else {
    AICPU_LOGE("unexpected data type: %d", input_dtype_);
    return kAicpuKernelStateInvalid;
  }
}
}  //  namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t CTCLoss(void *param) {
  aicpu::CTCLossKernel ctcLossKernel;
  return ctcLossKernel.Compute(param);
}
}
