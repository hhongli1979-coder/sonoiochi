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
#include "eigen/eigen_tensor_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kScaleAndTranslateInputsNum = 4;
constexpr size_t kScaleAndTranslateOutputsNum = 1;
}  // namespace

template <typename T>
void ScaleAndTranslateCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  input0_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input1_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  input0_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  input1_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  input2_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 2);
  input3_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 3);
  kernel_type_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "kernel_type");
  antialias_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "antialias");
  // dims check
  if (input0_shape_.size() != 4) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", The input0 must be 4-dimensional, but got dimension = ["
                      << input0_shape_.size() << "].";
  }
  if (input1_shape_.size() != 1) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", The input1 must be 1-dimensional, but got dimension = ["
                      << input1_shape_.size() << "].";
  }
  if (input1_shape_[0] != 2) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", The input1 must have two elements, but got = ["
                      << input1_shape_[0] << "].";
  }
  // dtype check
  if (input1_dtype_ != kNumberTypeInt32) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", the dtype of input1 must be int32, but got = ["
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

template <typename T>
inline const T &Clamp(const T &low, const T &high, const T &value) {
  if (high < value) return high;
  if (value < low) return low;
  return value;
}

template <typename Kernel>
bool ComputeSpansCore(const Kernel &kernel, const int64_t output_size, const int64_t input_size,
                      const float scale, const float translate, const bool antialias, Spans *spans) {
  const float inv_scale = 1.0 / scale;
  const float inv_translate = -inv_scale * translate;
  const float kernel_scale = antialias ? std::max(inv_scale, 1.0f) : 1.0f;
  spans->span_size = std::min(
    2 * static_cast<int>(std::ceil(kernel.Radius() * kernel_scale)) + 1,
    static_cast<int>(input_size));

  spans->starts = new Eigen::Tensor<int32_t, 1>(output_size);

  spans->weights = new Eigen::Tensor<float, 1>(spans->span_size * output_size);
  Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> starts_vec(
    spans->starts->data(), spans->starts->dimensions());
  Eigen::TensorMap<Eigen::Tensor<float, 1>> weights_vec(
    spans->weights->data(), spans->weights->dimensions());
  weights_vec.setZero();

  const float one_over_kernel_scale = 1.0f / kernel_scale;
  int max_span_size = 0;
  std::vector<float> temp_weights;
  auto shard_x = [&](int start, int end) {
    for (auto x = start; x < end; ++x) {
      const float col_f = x + 0.5f;
      const float sample_f = col_f * inv_scale + inv_translate;
      // Don't sample when the sampling location is outside the source image.
      if (sample_f < 0 || sample_f > input_size) {
        // Add an empty span. 添加一个空跨度
        starts_vec(x) = 0;
        continue;
      }
      int64_t span_start =
        std::ceil(sample_f - kernel.Radius() * kernel_scale - 0.5f);
      int64_t span_end =
        std::floor(sample_f + kernel.Radius() * kernel_scale - 0.5f);
      span_start = Clamp(static_cast<int64_t>(0), input_size - 1, span_start);
      span_end = Clamp(static_cast<int64_t>(0), input_size - 1, span_end) + 1;
      const int this_span_size = span_end - span_start;
      if (this_span_size > spans->span_size) {
        MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", Span is too large: [" << this_span_size
                          << "] vs [" << spans->span_size << "].";
        return false;
      }
      float total_weight_sum = 0.0f;
      temp_weights.clear();
      for (int source = span_start; source < span_end; ++source) {
        float kernel_pos = static_cast<float>(source) + 0.5f - sample_f;
        float weight = kernel(std::abs(kernel_pos * one_over_kernel_scale));
        total_weight_sum += weight;
        temp_weights.push_back(weight);
      }
      max_span_size = std::max(max_span_size, this_span_size);
      if (std::abs(total_weight_sum) >=
          1000.0f * std::numeric_limits<float>::min()) {
        float one_over_total_weight_sum = 1.0f / total_weight_sum;
        int out_index = spans->span_size * x;
        for (float weight : temp_weights) {
          weights_vec(out_index) = weight * one_over_total_weight_sum;
          ++out_index;
        }
      }
      starts_vec(x) = span_start;
    }
  };
  ParallelLaunchAutoSearch(shard_x, output_size, this, &parallel_search_info_);
  return true;
}

bool ScaleAndTranslateCPUKernel::ComputeSpans(const SamplingKernelType kernel_type, const int64_t output_size,
                  const int64_t input_size, const float scale, const float translate,
                  const bool antialias, Spans *spans) {
  switch (kernel_type) {
    case Lanczos1Kernel: {
      return ComputeSpansCore(CreateLanczos1Kernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    case Lanczos3Kernel: {
      return ComputeSpansCore(CreateLanczos3Kernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    case Lanczos5Kernel: {
      return ComputeSpansCore(CreateLanczos5Kernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    case GaussianKernel: {
      return ComputeSpansCore(CreateGaussianKernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    case BoxKernel: {
      return ComputeSpansCore(CreateBoxKernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    case TriangleKernel: {
      return ComputeSpansCore(CreateTriangleKernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    case KeysCubicKernel: {
      return ComputeSpansCore(CreateKeysCubicKernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    case MitchellCubicKernel: {
      return ComputeSpansCore(CreateMitchellCubicKernel(), output_size,
                              input_size, scale, translate, antialias, spans);
    }
    default:
      MS_LOG(EXCEPTION) << "kernel_type kernel data type [" << kernel_type << "] not support.";
      return false;
  }
  return true;
}

template <typename T>
bool ScaleAndTranslateCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                              const std::vector<kernel::AddressPtr> &,
                                              const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kScaleAndTranslateInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kScaleAndTranslateOutputsNum, kernel_name_);
  auto input_size = reinterpret_cast<int32_t *>(inputs[1]->addr);
  auto input_scale = reinterpret_cast<float *>(inputs[2]->addr);
  auto input_translation = reinterpret_cast<float *>(inputs[3]->addr);
  SamplingKernelType kernel_type_ = SamplingKernelTypeFromString(kernel_type_);
  Tensor *input = inputs[0];
  Tensor *output = outputs[0];

  const int64_t output_height = input_size[0];
  const int64_t output_width = input_size[1];
  const int64_t batch_size = input0_shape_[0];
  const int64_t input_height = input0_shape_[1];
  const int64_t input_width = input0_shape_[2];
  const int64_t channels = input0_shape_[3];
  if (output_height <= 0 || output_width <= 0) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", output_height = [" << output_height << "] and output_width = ["
                      << output_width << "] must be positive.";
  }
  if (channels <= 0) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", image_channel = [" << channels << "] must have at least one.";
  }
  if (input_height <= 0 || input_width <= 0) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", input_height = [" << input_height << "] and input_width = ["
                      << input_width << "] must be of non-zero size.";
  }

  float row_scale, col_scale;
  row_scale = input_scale[0];
  col_scale = input_scale[1];
  if (row_scale <= 0 || col_scale <= 0) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", row_scale = [" << row_scale << "] and col_scale = [" << col_scale
                      << "] must be greater than zero.";
  }

  float row_translation, col_translation;
  row_translation = input_translation[0];
  col_translation = input_translation[1];

  EigenTensor inputTensor(input, input->addr);
  EigenTensor outputTensor(output, output->addr);

  typename TTypes<T, 4>::Tensor image_data(inputTensor.tensor<T, 4>());

  typename TTypes<float, 4>::Tensor output_data(
    outputTensor.tensor<float, 4>());

  Spans col_spans;
  ScaleAndTranslateCPUKernel::ComputeSpans(kernel_type_, output_width, input_width, col_scale,
               col_translation, antialias_, &col_spans);

  Spans row_spans;
  ScaleAndTranslateCPUKernel::ComputeSpans(kernel_type_, output_height, input_height, row_scale,
               row_translation, antialias_, &row_spans);

  Eigen::Tensor<float, 4> intermediate_tensor_middle(batch_size, output_height,
                                                     input_width, channels);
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
                                               col_spans.span_size, col_starts, col_weights, image_data,
                                               intermediate_data, output_data);

  delete col_spans.starts;
  delete col_spans.weights;
  delete row_spans.starts;
  delete row_spans.weights;

  return true;
}

template <typename T>
bool GatherColumns(int span_size, const int32_t *starts, const float *weights, const T *image,
                       const int64_t input_height, const int64_t input_width, const int64_t output_height,
                       const int64_t output_width, const int channels, float *output) {
  const int64_t in_row_size = input_width * channels;
  const int64_t out_row_size = output_width * channels;
  auto shard_column = [&](int start, int end) {
    for (int y = start; y < end; ++y) {
      const T *input_row_start = image + in_row_size * y;
      float *out_pix = output + out_row_size * y;
      for (int x = 0; x < output_width; ++x, out_pix += channels) {
        const T *in_pix = input_row_start + starts[x] * channels;
        const float *weights_start = weights + x * span_size;
        const int real_span_size =
          std::min(starts[x] + span_size, static_cast<int>(input_width)) -
          starts[x];
        const float *weights_end = weights_start + real_span_size;
        for (int c = 0; c < channels; ++c) {
          out_pix[c] = 0.0f;
        }
        for (const float *weight_ptr = weights_start; weight_ptr != weights_end;
             ++weight_ptr) {
          float w = *weight_ptr;
          for (int c = 0; c < channels; ++c) {
            out_pix[c] += w * static_cast<float>(in_pix[c]);
          }
          in_pix += channels;
        }
      }
    }
  };
  ParallelLaunchAutoSearch(shard_column, output_height, this, &parallel_search_info_);
  return true;
}

template <typename T>
inline void AddScaledVector(const T *in_vec, int vec_len, float weight,
                            float *out_vec) {
  float *out_vec_end = out_vec + vec_len;
  for (; out_vec != out_vec_end; ++out_vec, ++in_vec) {
    *out_vec += weight * static_cast<float>(*in_vec);
  }
}

template <typename T>
bool GatherRows(int span_size, const int32_t *starts, const float *weights, const T *image,
                const int64_t input_height, const int64_t input_width,
                const int64_t output_height, const int64_t output_width,
                const int channels, float *output) {
  const int64_t in_row_size = input_width * channels;
  const int64_t out_row_size = output_width * channels;
  auto shard_rows = [&](int start, int end) {
    for (int y = start; y < end; ++y) {
      float *out_row_data = output + out_row_size * y;
      std::fill(out_row_data, out_row_data + out_row_size, 0.0f);
      int in_row = starts[y];
      const T *in_row_data = image + in_row_size * in_row;
      const float *weights_start = weights + y * span_size;
      const int real_span_size =
        std::min(starts[y] + span_size, static_cast<int>(input_height)) -
        starts[y];
      const float *const weights_end = weights_start + real_span_size;

      for (const float *weight_it = weights_start; weight_it != weights_end;
           ++weight_it) {
        AddScaledVector(in_row_data, in_row_size, *weight_it, out_row_data);
        in_row_data += in_row_size;
      }
    }
  };
  ParallelLaunchAutoSearch(shard_rows, output_height, this, &parallel_search_info_);
  return true;
}

template <typename T>
bool ScaleAndTranslateCPUKernel::GatherSpans<T>::operator()(int row_span_size, Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> row_starts,
                                                            Eigen::TensorMap<Eigen::Tensor<float, 1>> row_weights, int col_span_size,
                                                            Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> col_starts,
                                                            Eigen::TensorMap<Eigen::Tensor<float, 1>> col_weights,
                                                            typename TTypes<T, 4>::Tensor images,
                                                            Eigen::TensorMap<Eigen::Tensor<float, 4>> intermediate_buffer,
                                                            typename TTypes<float, 4>::Tensor resized_images) {
  const int batch_size = images.dimension(0);
  const int64_t input_height = images.dimension(1);
  const int64_t input_width = images.dimension(2);
  const int channels = images.dimension(3);

  const int64_t output_height = resized_images.dimension(1);
  const int64_t output_width = resized_images.dimension(2);

  const int64_t input_pix_per_batch = input_width * input_height * channels;
  const int64_t intermediate_pix_per_batch =
    input_width * output_height * channels;
  const int64_t output_pix_per_batch = output_width * output_height * channels;
  float *intermediate_ptr = intermediate_buffer.data();

  const T *image_ptr = images.data();
  float *out_ptr = resized_images.data();

  auto row_start_data = row_starts.data();
  auto row_weights_data = row_weights.data();
  for (int b = 0; b < batch_size; ++b, image_ptr += input_pix_per_batch,
           intermediate_ptr += intermediate_pix_per_batch, out_ptr += output_pix_per_batch) {
    GatherRows(row_span_size, row_start_data, row_weights_data,
               image_ptr, input_height, input_width, output_height, input_width,
               channels, intermediate_ptr);
    GatherColumns(col_span_size, col_starts.data(), col_weights.data(),
                  intermediate_ptr, output_height, input_width, output_height,
                  output_width, channels, out_ptr);
  }
  return true;
}
}  // namespace kernel
}  // namesapce mindspore