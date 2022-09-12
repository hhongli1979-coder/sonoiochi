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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_NONMAXSUPPRESSIONV3_HELPER_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_NONMAXSUPPRESSIONV3_HELPER_H_
#include <stdio.h>
#include <memory>
#include <string>
#include <vector>
#include <iostream>
#include "mindspore/core/ops/non_max_suppression_v3.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/cuda_class_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/non_max_suppressionv3_impl.cuh"
#include "plugin/device/gpu/kernel/gpu_kernel.h"

namespace mindspore {
namespace cukernel {
class NonMaxSuppressionV3Attr : public GpuKernelAttrBase {
 public:
  NonMaxSuppressionV3Attr() = default;
  ~NonMaxSuppressionV3Attr() override = default;
};

template <typename T, typename S>
class NonMaxSuppressionV3HelperGpuKernel : public GpuKernelHelperBase {
 public:
    explicit NonMaxSuppressionV3HelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
        // bound_ = 0;
        is_null_input_ = false;
        num_input = 0;
        post_output_size_ = 0;
        box_size = 4;
    }

    virtual ~NonMaxSuppressionV3HelperGpuKernel() = default;
    int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
        constexpr int64_t kzero = 0;
        constexpr int64_t kone = 1;
        constexpr int64_t ktwo = 2;
        constexpr int64_t kthree = 3;
        constexpr int64_t kfour = 4;
        ResetResource();
        std::vector<std::vector<int64_t>> input_shapes_1;
        std::vector<std::vector<int64_t>> input_shapes_2;
        std::vector<std::vector<int64_t>> input_shapes_3;
        input_shapes_1.emplace_back(input_shapes[kzero]);
        input_shapes_1.emplace_back(input_shapes[kone]);
        input_shapes_2.emplace_back(input_shapes[ktwo]);
        input_shapes_3.emplace_back(input_shapes[kthree]);
        input_shapes_3.emplace_back(input_shapes[kfour]);
        int inp_flag_1 = CalShapesSizeInBytes<T>(input_shapes_1, ktwo,
                                                        kernel_name_, "input_shapes_1", &input_size_list_);
        if (inp_flag_1 == -1) {
            return inp_flag_1;
        }
        int inp_flag_2 = CalShapesSizeInBytes<S>(input_shapes_2, kone,
                                                        kernel_name_, "input_shapes_2", &input_size_list_);
        if (inp_flag_2 == -1) {
            return inp_flag_2;
        }
        int inp_flag_3 = CalShapesSizeInBytes<float_t>(input_shapes_3,
                                                        ktwo, kernel_name_, "input_shapes_3", &input_size_list_);
        if (inp_flag_3 == -1) {
            return inp_flag_3;
        }
        output_size_list_.emplace_back(input_shapes[kzero][0] * sizeof(int));
        num_input = input_shapes[kzero][0];
        work_size_list_.emplace_back(num_input * sizeof(T) * box_size);        // boxes
        work_size_list_.emplace_back(num_input * sizeof(int));                 // index buff
        work_size_list_.emplace_back(num_input * num_input * sizeof(bool));    // sel mask
        work_size_list_.emplace_back(num_input * sizeof(bool));                // sel boxes
        work_size_list_.emplace_back(num_input * sizeof(T));                   // data buff
        is_null_input_ = (inp_flag_1 == 1 || inp_flag_2 == 1 || inp_flag_3 == 1);
        return CheckKernelParam();
    }

    int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
        if (is_null_input_) {
            return 0;
        }
        T *input_ptr = nullptr;
        T *scores = nullptr;
        S *max_output_size_ =  nullptr;
        float *iou_threshold_ =  nullptr;
        float *score_threshold_ =  nullptr;
        int *output_ptr = nullptr;
        T *boxes = nullptr;
        int *index_buff = nullptr;
        T *data_buff = nullptr;
        bool *sel_mask = nullptr;
        bool *box_mask = nullptr;

        int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_ptr);
        if (flag != 0) {
        return flag;
        }
        flag = GetDeviceAddress<T>(input_ptrs, 1, kernel_name_, &scores);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<S>(input_ptrs, 2, kernel_name_, &max_output_size_);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<float>(input_ptrs, 3, kernel_name_, &iou_threshold_);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<float>(input_ptrs, 4, kernel_name_, &score_threshold_);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<T>(work_ptrs, 0, kernel_name_, &boxes);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<int>(work_ptrs, 1, kernel_name_, &index_buff);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<bool>(work_ptrs, 2, kernel_name_, &sel_mask);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<bool>(work_ptrs, 3, kernel_name_, &box_mask);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<T>(work_ptrs, 4, kernel_name_, &data_buff);
        if (flag != 0) {
            return flag;
        }
        flag = GetDeviceAddress<int>(output_ptrs, 0, kernel_name_, &output_ptr);
        if (flag != 0) {
            return flag;
        }

        float iou_host = 0;
        cudaMemcpy(&iou_host, iou_threshold_, sizeof(float), cudaMemcpyDeviceToHost);
        if (iou_host > 1 || iou_host < 0) {
            MS_EXCEPTION(ValueError) << "iou_threshold must be in [0, 1]";
            return -1;
        }
        S max_host = 0;
        cudaMemcpy(&max_host, max_output_size_, sizeof(S), cudaMemcpyDeviceToHost);
        int max = static_cast<int32_t>(max_host);
        if (max < 0) {
            max_host = 0;
        }
        float score_host = 0;
        cudaMemcpy(&score_host, score_threshold_, sizeof(float), cudaMemcpyDeviceToHost);
        const int b_size = box_size;
        post_output_size_ = DoNms(num_input, scores, input_ptr, iou_host, score_host, index_buff, data_buff, max_host,
                        b_size, boxes, sel_mask, box_mask, output_ptr, reinterpret_cast<cudaStream_t>(cuda_stream));
        return 0;
        }

    void SetKernelParam(const GpuKernelAttrBasePtr &kernel_attr) override {
        attr_ptr_ = std::dynamic_pointer_cast<NonMaxSuppressionV3Attr>(kernel_attr);
    }

    TensorInfo GetOutputTensorInfo() override {
        TensorInfo dyn_out;
        dyn_out.shapes.push_back({{post_output_size_}});
        return dyn_out;
    }

 private:
    std::shared_ptr<NonMaxSuppressionV3Attr> attr_ptr_;
    std::vector<int64_t> input_shape_;
    // S bound_;
    bool is_null_input_;
    int num_input;
    int box_size;
    float iou_threshold;
    int post_output_size_;
};
}  // namespace cukernel
}  // namespace mindspore
#endif  //  MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_NONMAXSUPPRESSIONV3_GPU_KERNEL_H_
