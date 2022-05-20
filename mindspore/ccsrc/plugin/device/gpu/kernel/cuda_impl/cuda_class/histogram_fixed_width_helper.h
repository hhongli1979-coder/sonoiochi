 /**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_HISTOGRAM_FIXED_WIDTH_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_HISTOGRAM_FIXED_WIDTH_HELPER_H_

#include <memory>
#include <string>
#include <vector>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/histogram_fixed_width_impl.cuh"

namespace mindspore {
namespace cukernel {
class HistogramFixedWidthAttr : public GpuKernelAttrBase {
 public:
  HistogramFixedWidthAttr() = default;
  ~HistogramFixedWidthAttr() override = default;
  int32_t nbins;
  TypeId dtype = kNumberTypeInt32;
};

template <typename T>
class HistogramFixedWidthHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit HistogramFixedWidthHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
    nbins_ = 1;
    is_null_input_ = false;
  }

  virtual ~HistogramFixedWidthHelperGpuKernel() = default;
  int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
    constexpr size_t INPUT_NUM = 2;
    constexpr size_t OUTPUT_NUM = 1;
    ResetResource();
    int inp_flag = CalShapesSizeInBytes<T>(input_shapes, INPUT_NUM, kernel_name_, "input_shapes", &input_size_list_);
    if (inp_flag == -1) {
      return inp_flag;
    }
    int out_flag =
      CalShapesSizeInBytes<int32_t>(output_shapes, OUTPUT_NUM, kernel_name_, "output_shapes", &output_size_list_);
    if (out_flag == -1) {
      return out_flag;
    }
    is_null_input_ = (inp_flag == 1 || out_flag == 1);
    
    input_x_shape_ = input_shapes[0];
    input_range_shape_ = input_shapes[1];
    if(input_range_shape_.size()!=1 || input_range_shape_[0]!=2)
      {
        MS_LOG(ERROR) << "Shape of range should be [2]!  ";
        return -1;
      }

    return CheckKernelParam();
}

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    if (is_null_input_) {
      return 0;
    }
    T *input_x_ptr = nullptr;
    T *input_range_ptr = nullptr;
    int32_t *output_ptr = nullptr;
    int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_x_ptr);
    if (flag != 0) {
      return flag;
    }

    flag = GetDeviceAddress<T>(input_ptrs, 1, kernel_name_, &input_range_ptr);
    if (flag != 0) {
      return flag;
    }

    if(input_range_ptr[0]>=input_range_ptr[1]){
      MS_LOG(ERROR) << "Range does not satisfy range[0] < range[1].";
      return -1;      
    }
    
    flag = GetDeviceAddress<int32_t>(output_ptrs, 0, kernel_name_, &output_ptr);
    if (flag != 0) {
      return flag;
    }

    int inputx_num_ = 1;
    for (int64_t i = input_x_shape_.size() - 1; i >= 0; i--) {
      inputx_num_ *= input_x_shape_[i];
    }

    // call cuda kernel
    CalHistogramFixedWidth(inputx_num_,input_x_ptr, input_range_ptr, output_ptr,nbins_,reinterpret_cast<cudaStream_t>(cuda_stream));

    return 0;
  }

  void SetKernelParam(const GpuKernelAttrBasePtr &kernel_attr) override {
    attr_ptr_ = std::dynamic_pointer_cast<HistogramFixedWidthAttr>(kernel_attr);
  }

 protected:
  int CheckKernelParam() override {
    nbins_ = attr_ptr_->nbins;
    dtype_ = attr_ptr_->dtype;
    if (nbins_<1) {
      MS_LOG(ERROR) << "nbins cannot be less than 1 ! ";return -1;}
    if (dtype_!=kNumberTypeInt32){
      MS_LOG(ERROR) << "dtype only supports int32 ! ";return -1;}
    return 0;
  }

 private:
  int32_t nbins_;
  TypeId dtype_=kNumberTypeInt32;
  std::shared_ptr<HistogramFixedWidthAttr> attr_ptr_;
  bool is_null_input_;
  std::vector<int64_t> input_x_shape_;
  std::vector<int64_t> input_range_shape_;
};

}// namespace cukernel
}// namespace mindspore
#endif //MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_HISTOGRAM_FIXED_WIDTH_HELPER_H_