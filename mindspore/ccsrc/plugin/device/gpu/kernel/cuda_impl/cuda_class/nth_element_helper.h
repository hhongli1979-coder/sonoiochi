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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_NTH_ELEMENT_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_NTH_ELEMENT_HELPER_H_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/nth_element_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cast_impl.cuh"

namespace mindspore {
namespace cukernel {
class NthElementAttr : public GpuKernelAttrBase {
 public:
  NthElementAttr() = default;
  ~NthElementAttr() override = default;
  bool reverse;
  int32_t n;
};

template <typename T>
class NthElementHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit NthElementHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
    reverse_ = false;
    is_null_input_ = false;
  }

  virtual ~NthElementHelperGpuKernel() = default;
  int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
    // std::cout << "=======================this->n= " << this->n_ << std::endl;
    // constexpr int64_t INPUT_NUM = 2;
    constexpr int64_t OUTPUT_NUM = 1;
    // constexpr int64_t WORKSPACE_NUM = 4;
    ResetResource();

    input_shape_ = input_shapes[0];
    input_n_shape_ = input_shapes[1];
    int32_t last_dim_num = input_shape_[static_cast<int64_t>(input_shape_.size() - 1)];
    k_cut_ = last_dim_num - n_;
    int64_t out_size = 1;
    for (int64_t i = 0; i < static_cast<int64_t>(input_shape_.size() - 1); i++) {
      out_size *= input_shape_[i];
    }
    int64_t inner_size = out_size * last_dim_num;
    out_size *= k_cut_;
    // int inp_flag = CalShapesSizeInBytes<T>(input_shapes, INPUT_NUM, kernel_name_, "input_shapes ",
    // &input_size_list_); if (inp_flag == -1) {
    //   return inp_flag;
    // }
    int64_t inner_n_size = 1;
    input_size_list_.emplace_back(inner_size * sizeof(T));
    input_size_list_.emplace_back(inner_n_size * sizeof(int32_t));
    std::cout << "==============print input_size_list_ =============" << std::endl;
    for (std::vector<int>::size_type i = 0; i != input_size_list_.size(); i++) {
      std::cout << input_size_list_[i] << std::endl;
    }

    int out_flag =
      CalShapesSizeInBytes<T>(output_shapes, OUTPUT_NUM, kernel_name_, "output_shapes ", &output_size_list_);
    if (out_flag == -1) {
      is_null_input_ = true;
      return out_flag;
    }
    std::cout << "==============print output_size_list_ =============" << std::endl;
    for (std::vector<int>::size_type i = 0; i != output_size_list_.size(); i++) {
      std::cout << output_size_list_[i] << std::endl;
    }

    std::cout << "========== ================cal===inner_size " << inner_size << std::endl;
    std::cout << "========== ================cal===outer_size " << out_size << std::endl;
    // std::vector<std::vector<int64_t>> workspace_shapes;
    work_size_list_.emplace_back(out_size * sizeof(T));
    work_size_list_.emplace_back(out_size * sizeof(int32_t));
    if (std::is_same<T, half>::value) {
      work_size_list_.emplace_back(inner_size * sizeof(float));
      work_size_list_.emplace_back(out_size * sizeof(float));
      work_size_list_.emplace_back(out_size / k_cut_ * sizeof(float));
    }
    // int work_flag = CalShapesSizeInBytes<T>(workspace_shapes, WORKSPACE_NUM, kernel_name_, "workspace_shapes ",
    // &work_size_list_); if (work_flag == -1) {
    //   return work_flag;
    // }
    std::cout << "========== in CalMemSize==================" << std::endl;
    // is_null_input_ = (inp_flag == 1 || out_flag == 1);

    return CheckKernelParam();
  }

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    std::cout << "========== in process==================" << std::endl;
    if (is_null_input_) {
      return 0;
    }
    T *input_ptr = nullptr;
    int32_t *input_n_ptr = nullptr;
    T *output_ptr = nullptr;
    T *output_sort_ptr = nullptr;
    int32_t *output_sort_indices_ptr = nullptr;
    // int flag = GetDeviceAddress<int32_t>(input_ptrs, 1, kernel_name_, &input_n_ptr);
    // if (flag != 0) {
    //   std::cout << "==========get n failed= " << std::endl;
    //   return flag;
    // }
    // std::cout << "==========get n successful= " << std::endl;
    // this->n_ = *input_n_ptr;
    // std::cout << "==========test_n= " << *input_n_ptr << std::endl;
    void *test_ptr = input_ptrs[0];
    std::cout << "========== nullptr *==================" << (test_ptr == nullptr) << std::endl;
    std::cout << "========== void *==================" << test_ptr << std::endl;
    T *test_value_ptr = reinterpret_cast<T *>(test_ptr);
    std::cout << "========== nullptr *==================" << (test_value_ptr == nullptr) << std::endl;
    std::cout << "========== T *==================" << test_value_ptr << std::endl;
    // std::cout << "========== T0 *==================" << test_value_ptr[0] << std::endl;
    int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_ptr);
    if (flag != 0) {
      return flag;
    }

    flag = GetDeviceAddress<T>(output_ptrs, 0, kernel_name_, &output_ptr);
    if (flag != 0) {
      return flag;
    }

    flag = GetDeviceAddress<T>(work_ptrs, 0, kernel_name_, &output_sort_ptr);
    if (flag != 0) {
      return flag;
    }

    flag = GetDeviceAddress<int32_t>(work_ptrs, 1, kernel_name_, &output_sort_indices_ptr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<int32_t>(input_ptrs, 1, kernel_name_, &input_n_ptr);
    if (flag != 0) {
      std::cout << "==========get n failed= " << std::endl;
      return flag;
    }
    std::cout << "========== GetDeviceAddress end==================" << std::endl;
    std::cout << "========== ===================n " << n_ << std::endl;
    std::cout << "========== ===================kcut " << k_cut_ << std::endl;
    int outer_size = 1;
    for (int i = 0; i < static_cast<int>(input_shape_.size() - 1); i++) {
      outer_size *= input_shape_[i];
    }

    int inner_size = input_shape_[input_shape_.size() - 1];
    std::cout << "========== ===================inner_size " << inner_size << std::endl;
    std::cout << "========== ===================outer_size " << outer_size << std::endl;
    std::cout << "========== ===================before cuda " << std::endl;
    // int64_t outer_sort_size = outer_size * n_;

    int thread_queue_size = 3;
    if (std::is_same<T, half>::value) {
      const int thread_queue_size_c = thread_queue_size;
      // remove later! urgent fix for bug: topk has incorrect output for float16
      float init_k = std::numeric_limits<float>::lowest();

      // cast to float32
      float *casted_float32_input = nullptr;
      float *casted_float32_top_k_output = nullptr;
      float *casted_float32_nth_output = nullptr;
      flag = GetDeviceAddress<float>(work_ptrs, 2, kernel_name_, &casted_float32_input);
      if (flag != 0) {
        return flag;
      }
      flag = GetDeviceAddress<float>(work_ptrs, 3, kernel_name_, &casted_float32_top_k_output);
      if (flag != 0) {
        return flag;
      }
      flag = GetDeviceAddress<float>(work_ptrs, 4, kernel_name_, &casted_float32_nth_output);
      if (flag != 0) {
        return flag;
      }
      Cast(outer_size * inner_size, input_ptr, casted_float32_input, reinterpret_cast<cudaStream_t>(cuda_stream));

      // call FastTopK with workspace[n], workspace[n+1] as input, output
      NthElement<float, int32_t>(outer_size, inner_size, casted_float32_input, k_cut_, casted_float32_top_k_output,
                                 output_sort_indices_ptr, init_k, casted_float32_nth_output, thread_queue_size_c,
                                 reinterpret_cast<cudaStream_t>(cuda_stream));

      // cast workspace[n+1] back to float16
      Cast(outer_size, casted_float32_nth_output, output_ptr, reinterpret_cast<cudaStream_t>(cuda_stream));
    } else {
      if (std::is_same<T, double>::value || std::is_same<T, double>::value) {
        thread_queue_size = 2;
      }
      std::cout << "========== brfore NthElement==================" << std::endl;
      T init_k = std::numeric_limits<T>::lowest();
      const int thread_queue_size_c = thread_queue_size;
      NthElement<T, int32_t>(outer_size, inner_size, input_ptr, k_cut_, output_sort_ptr, output_sort_indices_ptr,
                             init_k, output_ptr, thread_queue_size_c, reinterpret_cast<cudaStream_t>(cuda_stream));
      std::cout << "========== after NthElement==================" << std::endl;
    }

    // for (int i = 0; i < outer_size * n_; i++) {
    //   *(output_ptr + i) = *(output_ptr + (i * n_ + n_ - 1));
    // }

    // call cuda kernel

    // FastTopK(outer_size_, inner_size_, input_addr, k_cut, output_addr, indices, init_k,
    //          reinterpret_cast<cudaStream_t>(stream_ptr));

    // CalNthElement(input_ptr, bound_, attr_ptr_->n, outer_sort_size, inner_size, output_ptr, work_ptr, device_id_,
    //               init_k, reinterpret_cast<cudaStream_t>(cuda_stream));
    return 0;
  }

  void SetKernelParam(const GpuKernelAttrBasePtr &kernel_attr) override {
    attr_ptr_ = std::dynamic_pointer_cast<NthElementAttr>(kernel_attr);
  }

  // std::vector<size_t> GetWorkSizeList() {
  //   int64_t out_size = 1;
  //   for (int64_t i = 0; i < static_cast<int64_t>(input_shape_.size() - 1); i++) {
  //     out_size *= input_shape_[i];
  //   }
  //   out_size *= n_;
  //   work_size_list_.emplace_back(out_size * sizeof(T));
  //   work_size_list_.emplace_back(out_size * sizeof(int32_t));
  //   int64_t inner_size = out_size * input_shape_[static_cast<int64_t>(input_shape_.size())];
  //   work_size_list_.emplace_back(inner_size * sizeof(float));
  //   work_size_list_.emplace_back(out_size * sizeof(float));
  //   return work_size_list_;
  // }

  // std::vector<size_t> GetOutputSizeList() {
  //   int64_t out_size = 1;
  //   for (int64_t i = 0; i < static_cast<int64_t>(input_shape_.size() - 1); i++) {
  //     out_size *= input_shape_[i];
  //   }
  //   output_size_list_.emplace_back(out_size * sizeof(T));
  //   return output_size_list_;
  // }

 protected:
  int CheckKernelParam() override {
    //  int64_t dims = static_cast<int64_t>(input_shape_.size());
    if (input_n_shape_.size() != 0) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the input n must be a scalar or a 0-D tensor but got a "
                        << input_n_shape_.size() << "-D tensor.";
      return -1;
    }
    if (input_shape_.size() < 1) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', input size must be equal or greater than 1, "
                        << "but got " << input_shape_.size() << ".";
      return -1;
    }
    std::cout << "========== in CheckKernelParam==================" << std::endl;
    return 0;
  }

 private:
  int32_t n_{1};
  int32_t k_cut_{1};
  bool reverse_{false};
  std::shared_ptr<NthElementAttr> attr_ptr_;
  std::vector<int64_t> input_shape_;
  std::vector<int64_t> input_n_shape_;

  bool is_null_input_;
};
}  // namespace cukernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_NthElement_HELPER_H_
