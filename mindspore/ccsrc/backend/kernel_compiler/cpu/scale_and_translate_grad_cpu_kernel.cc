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

#include "backend/kernel_compiler/cpu/scale_and_translate_cpu_kernel.h"
#include "backend/kernel_compiler/cpu/scale_and_translate_grad_cpu_kernel.h"
#include "eigen/eigen_tensor_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kScaleAndTranslateGradInputsNum = 4;
constexpr size_t kScaleAndTranslateGradOutputsNum = 1;
}  // namespace

template <typename T>
void ScaleAndTranslateGradCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  input0_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input1_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  input1_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  input2_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 2);
  input3_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 3);
  kernel_type_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "kernel_type");
  antialias_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "antialias");
  // dims check
  if (input0_shape_.size() != 4) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << "The input_grad dims=[" << input0_shape_.size()
                      << "] must be 4-dimensional.";
  }
  if (input1_shape_.size() != 4) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << "The original_image dims=[" << input1_shape_.size()
                      << "] must be 4-dimensional";
  }
  // dtypes check
  if (input1_dtype_ != kNumberTypeFloat32) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", the dtype of input1 must be float, but got = ["
                      << TypeIdLabel(input1_dtype_) << "].";
  }
  if (input2_dtype_ != kNumberTypeFloat32) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", the dtype of input2 must be float, but got = ["
                      << TypeIdLabel(input2_dtype_) << "].";
  }
  if (input3_dtype_ != kNumberTypeFloat32) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", the dtype of input3 must be float, but got = ["
                      << TypeIdLabel(input3_dtype_) << "].";
  }
}

bool ComputeGradSpansCore(const Spans *spans, const int64_t forward_output_size,
                          const int64_t forward_input_size, Spans *grad_spans) {
  struct GradComponent {
    int index;
    float weight;
  };
  std::vector<std::vector<GradComponent>> grad_components(forward_input_size);

  Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> starts_vec(
    spans->starts->data(), spans->starts->dimensions());
  Eigen::TensorMap<Eigen::Tensor<float, 1>> weights_vec(
    spans->weights->data(), spans->weights->dimensions());
  auto shard_grad_output = [&](int start, int end) {
    for (auto output_index = start; output_index < end; ++output_index) {
      int input_index = starts_vec(output_index);
      for (int j = 0; j < spans->span_size; ++j, ++input_index) {
        const float weight = weights_vec(output_index * spans->span_size + j);
        if (weight != 0.0f && input_index < forward_input_size) {
          grad_components[input_index].push_back(
            GradComponent{output_index, weight});
        }
      }
    }
  };
  ParallelLaunchAutoSearch(shard_grad_output, forward_output_size, this, &parallel_search_info_);
  int max_size = 0;
  for (std::vector<GradComponent> &gc : grad_components) {
    if (!gc.empty()) {
      std::sort(gc.begin(), gc.end(),
                [](const GradComponent &x1, const GradComponent &x2) {
                  return x1.index < x2.index;
                });
      max_size = std::max(gc.back().index - gc.front().index + 1, max_size);
    }
  }
  grad_spans->span_size = max_size;

  grad_spans->starts = new Eigen::Tensor<int32_t, 1>(forward_input_size);
  grad_spans->weights =
    new Eigen::Tensor<float, 1>(grad_spans->span_size * forward_input_size);
  Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> grad_starts_vec(
    grad_spans->starts->data(), grad_spans->starts->dimensions());
  Eigen::TensorMap<Eigen::Tensor<float, 1>> grad_weights_vec(
    grad_spans->weights->data(), grad_spans->weights->dimensions());
  grad_weights_vec.setZero();
  auto shard_grad_input = [&](int start, int end) {
    for (int input_index = start; input_index < end; ++input_index) {
      if (!grad_components[input_index].empty()) {
        const int start_span = grad_components[input_index].front().index;
        grad_starts_vec(input_index) = start_span;
        for (const GradComponent &gc : grad_components[input_index]) {
          grad_weights_vec(input_index * grad_spans->span_size + gc.index -
                           start_span) += gc.weight;
        }
      } else {
        grad_starts_vec(input_index) = 0;
      }
    }
  };
  ParallelLaunchAutoSearch(shard_grad_input, forward_input_size, this, &parallel_search_info_);
  return true;
}

bool ComputeGradSpans(const SamplingKernelType kernel_type, const int64_t forward_output_size,
                      const int64_t forward_input_size, const float scale, const float translate,
                      const bool antialias, Spans *grad_spans) {
  Spans spans;
  ScaleAndTranslateCPUKernel::ComputeSpans(kernel_type, forward_output_size, forward_input_size,
                                           scale, translate, antialias, &spans);
  bool status = ComputeGradSpansCore(&spans, forward_output_size,
                                     forward_input_size, grad_spans);
  delete spans.starts;
  delete spans.weights;
  return status;
}

template <typename T>
bool ScaleAndTranslateGradCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kScaleAndTranslateGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kScaleAndTranslateGradOutputsNum, kernel_name_);
  auto input_scale = reinterpret_cast<float *>(inputs[2]->addr);
  auto input_translation = reinterpret_cast<float *>(inputs[3]->addr);
  SamplingKernelType kernel_type_ =
    SamplingKernelTypeFromString(kernel_type_);

  Tensor *input = inputs[0];
  Tensor *output = outputs[0];
  Tensor *original_image = inputs[1];

  const int64_t batch_size = input0_shape_[0];
  const int64_t forward_input_height = input1_shape_[1];
  const int64_t forward_input_width = input1_shape_[2];
  const int64_t channels = input0_shape_[3];

  float row_scale, col_scale;
  row_scale = input_scale[0];
  col_scale = input_scale[1];
  if (row_scale <= 0 || col_scale <= 0) {
    MS_LOG(EXCEPTION) << "row_scale = [" << row_scale << "] and col_scale = [" << col_scale << "] must be of non-zero size";
  }

  float row_translation, col_translation;
  row_translation = input_translation[0];
  col_translation = input_translation[1];

  EigenTensor inputTensor(input, input->addr);

  // output shape should be {batch_size, forward_input_height,
  // forward_input_width, channels};
  EigenTensor outputTensor(output, output->addr);
  TTypes<float, 4>::Tensor input_grad(inputTensor.tensor<float, 4>());
  typename TTypes<T, 4>::Tensor output_grad(outputTensor.tensor<T, 4>());

  const int64_t forward_output_height = input_grad.dimension(1);
  const int64_t forward_output_width = input_grad.dimension(2);

  Spans col_spans;
  ComputeGradSpans(kernel_type_, forward_output_width, forward_input_width,
                   col_scale, col_translation, antialias_, &col_spans);

  Spans row_spans;
  ComputeGradSpans(kernel_type_, forward_output_height,
                   forward_input_height, row_scale, row_translation, antialias_,
                   &row_spans);

  Eigen::Tensor<float, 4> intermediate_tensor_middle(
    batch_size, forward_input_height, forward_output_width, channels);
  Eigen::TensorMap<Eigen::Tensor<float, 4>> intermediate_data(
    intermediate_tensor_middle.data(),
    intermediate_tensor_middle.dimensions());

  Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> row_starts(
    row_spans.starts->data(), row_spans.starts->dimensions());
  Eigen::TensorMap<Eigen::Tensor<float, 1>> row_weights(
    row_spans.weights->data(), row_spans.weights->dimensions());
  Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> col_starts(
    col_spans.starts->data(), col_spans.starts->dimensions());
  Eigen::TensorMap<Eigen::Tensor<float, 1>> col_weights(
    col_spans.weights->data(), col_spans.weights->dimensions());

  ScaleAndTranslateCPUKernel::GatherSpans<T>()(row_spans.span_size, row_starts, row_weights,
                                               col_spans.span_size, col_starts, col_weights, input_grad,
                                               intermediate_data, output_grad);

  delete col_spans.starts;
  delete col_spans.weights;
  delete row_spans.starts;
  delete row_spans.weights;
  return true;
}
}  // namespace kernel
}  // namespace mindspore