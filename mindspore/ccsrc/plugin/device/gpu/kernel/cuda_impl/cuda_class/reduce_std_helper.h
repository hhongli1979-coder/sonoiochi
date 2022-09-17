/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_REDUCE_STD_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_REDUCE_STD_HELPER_H_
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/reduce_std_impl.cuh"

namespace mindspore {
namespace cukernel {
class ReduceStdAttr : public GpuKernelAttrBase {
 public:
  ReduceStdAttr() = default;
  ~ReduceStdAttr() override = default;
  bool unbiased;
  bool keep_dims;
  int64_t dimension;
  std::vector<int64_t> axis;
};

template <typename T>
class ReduceStdHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit ReduceStdHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
    is_null_input_ = false;
  }

  virtual ~ReduceStdHelperGpuKernel() = default;
  int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
    constexpr size_t INPUT_NUM = 1;
    constexpr size_t OUTPUT_NUM = 2;
    ResetResource();
    input_shape_ = input_shapes[0];
    int inp_flag = CalShapesSizeInBytes<T>(input_shapes, INPUT_NUM, kernel_name_, "input_shapes", &input_size_list_);
    if (inp_flag == -1) {
      return inp_flag;
    }
    int out_flag =
      CalShapesSizeInBytes<T>(output_shapes, OUTPUT_NUM, kernel_name_, "output_shapes", &output_size_list_);
    if (out_flag == -1) {
      return out_flag;
    }
    if (!(axis_.empty() || input_shape_.empty() || input_shape_.size() == 1)) {
      work_size_list_.emplace_back((input_size_list_[0] / sizeof(T)) * sizeof(int64_t));
    }
    is_null_input_ = (inp_flag == 1 || out_flag == 1);
    return 0;
  }

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    if (is_null_input_) {
      return 0;
    }
    T *input_ptr = nullptr;
    T *output_std_ptr = nullptr;
    T *output_mean_ptr = nullptr;
    input_size_ = input_size_list_[0] / sizeof(T);
    output_size_ = output_size_list_[0] / sizeof(T);
    int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_ptr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<T>(output_ptrs, 0, kernel_name_, &output_std_ptr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<T>(output_ptrs, 1, kernel_name_, &output_mean_ptr);
    if (flag != 0) {
      return flag;
    }
    if (axis_.empty() || input_shape_.empty() || input_shape_.size() == 1) {
      float input_size = static_cast<float>(input_size_);
      T length = unbiased_ ? static_cast<T>(input_size - 1) : static_cast<T>(input_size);
      CalReduceStd(length, input_size_, input_ptr, output_mean_ptr, output_std_ptr, device_id_,
                   reinterpret_cast<cudaStream_t>(cuda_stream));
    } else {
      (void)GetPosVector();
      int64_t *real_pos_ptr = nullptr;
      flag = GetDeviceAddress<int64_t>(work_ptrs, 0, kernel_name_, &real_pos_ptr);
      if (flag != 0) {
        return flag;
      }
      cudaError_t ret = cudaMemcpyAsync(real_pos_ptr, &real_pos_[0], input_size_ * sizeof(int64_t),
                                        cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(cuda_stream));
      if (ret) {
        MS_LOG(ERROR) << "cudaMemcpyAsync error in ReduceStdHelperGpuKernel::Process, error code is " << ret;
        return -1;
      }
      T stride = static_cast<float>(stride_);
      T length = unbiased_ ? static_cast<T>(stride - 1) : static_cast<T>(stride);
      CalReduceStdWithAxis(stride_, length, output_size_, real_pos_ptr, input_ptr, output_mean_ptr, output_std_ptr,
                           device_id_, reinterpret_cast<cudaStream_t>(cuda_stream));
    }
    return 0;
  }

  void SetKernelParam(const GpuKernelAttrBasePtr &kernel_attr) override {
    attr_ptr_ = std::dynamic_pointer_cast<ReduceStdAttr>(kernel_attr);
    unbiased_ = attr_ptr_->unbiased;
    keep_dims_ = attr_ptr_->keep_dims;
    axis_ = attr_ptr_->axis;
    dimension_ = attr_ptr_->dimension;
    if (!axis_.empty()) {
      for (size_t i = 0; i < axis_.size(); i++) {
        if (axis_[i] < -dimension_ || axis_[i] >= dimension_) {
          MS_LOG(EXCEPTION) << "For reduce std, the each axis element should be in [" << -dimension_ << ", "
                            << dimension_ << "), but got " << axis_[i];
        }
        axis_[i] = axis_[i] < 0 ? dimension_ + axis_[i] : axis_[i];
      }
      sort(axis_.begin(), axis_.end());
      auto last = std::unique(axis_.begin(), axis_.end());
      axis_.erase(last, axis_.end());
    }
  }

  void InitReduceStdWithAxisParam() {
    stride_ = 1;
    std::vector<int64_t> axes(input_shape_.size());
    size_t j = 0;
    size_t k = 0;
    for (int i = 0; i < dimension_; ++i) {
      if (j == axis_.size() || i != axis_[j]) {
        axes[k] = i;
        ++k;
      } else {
        stride_ *= input_shape_[i];
        ++j;
      }
    }
    for (auto &it : axis_) {
      axes[k] = it;
      ++k;
    }
    transpose_shape_.resize(dimension_);
    for (int i = 0; i < dimension_; ++i) {
      transpose_shape_[i] = input_shape_[axes[i]];
    }
    // Calculate strides
    ShapeVector mid_strides(dimension_, 1);
    for (int i = dimension_ - 2; i >= 0; --i) {
      mid_strides[i] = input_shape_[i + 1] * mid_strides[i + 1];
    }
    // Swap shape ans strides and calculate back strides
    strides_.resize(dimension_);
    back_strides_.resize(dimension_);
    for (int i = dimension_ - 1; i >= 0; --i) {
      strides_[i] = mid_strides[axes[i]];
      back_strides_[i] = (transpose_shape_[i] - 1) * strides_[i];
    }
  }

  int SetPos(int start, int pos, int64_t *coordinates) {
    int temp_pos = start * stride_;
    for (int i = dimension_ - 1; i >= 0 && temp_pos != 0; --i) {
      coordinates[i] = temp_pos % transpose_shape_[i];
      pos += coordinates[i] * strides_[i];
      temp_pos /= transpose_shape_[i];
    }
    return pos;
  }

  int GenNextPos(int pos, int64_t *coordinates) {
    for (int i = dimension_ - 1; i >= 0; --i) {
      if (coordinates[i] + 1 == transpose_shape_[i]) {
        coordinates[i] = 0;
        pos -= back_strides_[i];
      } else {
        coordinates[i]++;
        pos += strides_[i];
        break;
      }
    }
    return pos;
  }

  void GetPosVector() {
    (void)InitReduceStdWithAxisParam();
    real_pos_.resize(input_size_);
    int count = 0;
    for (int k = 0; k < SizeToInt(output_size_); k++) {
      int pos = 0;
      int64_t *coordinates = new int64_t[dimension_]();
      pos = SetPos(k, pos, coordinates);
      real_pos_[count] = pos;
      count++;
      pos = GenNextPos(pos, coordinates);
      for (int j = 1; j < static_cast<int>(stride_); ++j) {
        real_pos_[count] = pos;
        count++;
        pos = GenNextPos(pos, coordinates);
      }
      delete[] coordinates;
    }
  }

 private:
  bool unbiased_;
  bool keep_dims_;
  bool is_null_input_;
  size_t input_size_;
  size_t output_size_;
  int64_t dimension_;
  int64_t stride_;
  std::shared_ptr<ReduceStdAttr> attr_ptr_;
  std::vector<int64_t> axis_;
  ShapeVector input_shape_;
  ShapeVector strides_;
  ShapeVector back_strides_;
  ShapeVector transpose_shape_;
  ShapeVector pos_vector_;
  ShapeVector real_pos_;
};
}  // namespace cukernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_REDUCE_STD_HELPER_H_
