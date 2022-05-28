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

#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <limits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/histogram_fixed_width_impl.cuh"

#include <iostream>

namespace mindspore {
namespace cukernel {
class HistogramFixedWidthAttr : public GpuKernelAttrBase {
 public:
  HistogramFixedWidthAttr() = default;
  ~HistogramFixedWidthAttr() override = default;
  int32_t nbins;
};

template <typename T>
class HistogramFixedWidthHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit HistogramFixedWidthHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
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
    MS_LOG(WARNING)<<"help's input_range_shape_[0] is "<<input_range_shape_[0];
    if(input_range_shape_.size()!=1 || input_range_shape_[0]!=2)
      {
        MS_LOG(ERROR) << "Shape of range should be [2],but get"<<input_range_shape_;
        return -1;
      }

    MS_LOG(WARNING)<<"level_size_ is "<<level_size_;
    size_t work_size = level_size_ * sizeof(T);
    work_size_list_.emplace_back(work_size);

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
    // T *levels_ptr = nullptr;
    int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_x_ptr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<T>(input_ptrs, 1, kernel_name_, &input_range_ptr);
    if (flag != 0) {
      return flag;
    }
    MS_LOG(WARNING)<<"input_range_ptr is "<<input_range_ptr;
    
    // 首要任务读到range的值，应该是这边有问题
    // T *h_range_ptr = nullptr;

    // auto a = cudaMemcpyAsync(h_range_ptr,input_range_ptr, 2 * sizeof(T), cudaMemcpyDeviceToHost,reinterpret_cast<cudaStream_t>(cuda_stream));
    
    // MS_LOG(WARNING)<<"copy out "<<a;

    // if(a!=0){
    //   return a; 
    // }

    // MS_LOG(WARNING)<<"h_range_ptr[0] is "<<h_range_ptr[0];
    // MS_LOG(WARNING)<<"h_range_ptr[1] is "<<h_range_ptr[1];

    // if(h_range_ptr[0]>=h_range_ptr[1]){
    //   MS_LOG(ERROR) << "Range does not satisfy range[0] < range[1].";
    //   return -1;      
    // }

    flag = GetDeviceAddress<int32_t>(output_ptrs, 0, kernel_name_, &output_ptr);
    if (flag != 0) {
      return flag;
    }

    // flag = GetDeviceAddress<T>(work_ptrs, 0, kernel_name_, &levels_ptr);
    // if (flag != 0) {
    //   return flag;
    // }

    // d_levels_ = std::vector<T>(level_size_);
    // const double step = static_cast<double>(h_range_ptr[1]-h_range_ptr[0]) / static_cast<double>(nbins_);
    // d_levels_[0]=std::numeric_limits<T>::lowest();
    // for (int i = 1; i < nbins_; i++) {d_levels_[i] =static_cast<T>(static_cast<double>(h_range_ptr[0]) + step * i);}
    // d_levels_[nbins_] = std::numeric_limits<T>::max();

    // for (int i = 0; i<nbins_; i++)
    //   MS_LOG(WARNING)<<"d_levels_ is "<<d_levels_[i];


    // cudaMemcpyAsync(levels_ptr, &d_levels_[0], level_size_ * sizeof(T), cudaMemcpyHostToDevice,reinterpret_cast<cudaStream_t>(cuda_stream));

    int inputx_num_ = 1;
    for (int64_t i = input_x_shape_.size() - 1; i >= 0; i--) {
      inputx_num_ *= input_x_shape_[i];
    }

    MS_LOG(WARNING)<<"inputx_num_ is "<<inputx_num_;

    // call cuda kernel
    // call cuda kernel
    // printf("input_range_ptr[0] is %f ",static_cast<double>(input_range_ptr[0]));

    // MS_LOG(WARNING)<<"pass and wrong "<<inputx_num_;

    CalHistogramFixedWidth(inputx_num_,input_x_ptr, input_range_ptr, output_ptr,nbins_,reinterpret_cast<cudaStream_t>(cuda_stream));

    return 0;
  }

  void SetKernelParam(const GpuKernelAttrBasePtr &kernel_attr) override {
    attr_ptr_ = std::dynamic_pointer_cast<HistogramFixedWidthAttr>(kernel_attr);
    nbins_ = attr_ptr_->nbins;
    level_size_ = nbins_+1;
  }

 protected:
  int CheckKernelParam() override {
    if (nbins_<1) {
      MS_LOG(ERROR) << "nbins cannot be less than 1 ! ";return -1;}
    return 0;
  }

 private:
  std::shared_ptr<HistogramFixedWidthAttr> attr_ptr_;
  int32_t nbins_;
  std::vector<T> d_levels_;
  int64_t level_size_;
  bool is_null_input_;
  std::vector<int64_t> input_x_shape_;
  std::vector<int64_t> input_range_shape_;
};

}// namespace cukernel
}// namespace mindspore
#endif //MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_HISTOGRAM_FIXED_WIDTH_HELPER_H_