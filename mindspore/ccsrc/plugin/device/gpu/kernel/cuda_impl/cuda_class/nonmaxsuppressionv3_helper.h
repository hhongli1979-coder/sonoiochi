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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_NONMAXSUPPRESSIONV3_HELPER_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_NONMAXSUPPRESSIONV3_HELPER_H_

#include <memory>
#include <string>
#include <vector>
#include <iostream>
#include <stdio.h>
#include "mindspore/core/ops/non_max_suppression_v3.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/non_max_suppression_impl.cuh"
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
        iou_threshold = 0.5;
        post_output_size_ = 0;
    }
    virtual ~NonMaxSuppressionV3HelperGpuKernel() = default;
    int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
        constexpr size_t INPUT_NUM = 5;
        constexpr size_t OUTPUT_NUM = 1;
         // mask list
        ResetResource();
        int inp_flag = CalShapesNum(input_shapes, INPUT_NUM, kernel_name_, "input_shapes", &input_size_list_);
        if (inp_flag == -1) {
            return inp_flag;
        }
        int out_flag = CalShapesSizeInBytes<int32_t>(output_shapes, OUTPUT_NUM, kernel_name_, "output_shapes", &output_size_list_);
        if (out_flag == -1) {
            return out_flag;
        }

        input_size_list_[0] *= sizeof(T);
        input_size_list_[1] *= sizeof(S);
        input_size_list_[2] *= sizeof(int32_t);   //max_output_size
        input_size_list_[3] *= sizeof(float);    //iou_thershold
        input_size_list_[4] *= sizeof(float);    //scores_thershold
        // std::cout<<"input_size_list_"<<std::endl;
        // for (unsigned int i=0;i<input_size_list_.size();i++)
        //   std::cout<<input_size_list_.at(i)<<std::endl;
        num_input = input_shapes[0][0];
        int ceil_power_2 = NMSRoundUpPower2(num_input);
        work_size_list_.emplace_back(num_input * sizeof(T));                   // boxes
        work_size_list_.emplace_back(ceil_power_2 * sizeof(int));              // index buff
        work_size_list_.emplace_back(num_input * num_input * sizeof(bool));    // sel mask
        work_size_list_.emplace_back(num_input * sizeof(bool));                // box mask
        work_size_list_.emplace_back(ceil_power_2 * sizeof(S));                // data buff
        // output_size_list_.emplace_back(num_input * sizeof(int));
        std::cout<<"output_size_list_"<<std::endl;
        for (unsigned int i=0;i<output_size_list_.size();i++)
          std::cout<<output_size_list_.at(i)<<std::endl;
        is_null_input_ = (inp_flag == 1 && out_flag == 1);

        return CheckKernelParam();
    }


   
    int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
        if (is_null_input_) {
            return 0;
        }
        std::cout<<"process"<<std::endl;
        // size_t outer_size = 1;
        // for (int64_t i = Axis - 1; i >= 0; i--) {
        //     outer_size *= input_shape_[i];
        // }
        // size_t inner_size = 1;
        // for (int64_t i = Axis + 1; i < static_cast<int64_t>(input_shape_.size()); i++) {
        //     inner_size *= input_shape_[i];
        // }
        T *input_ptr = nullptr;
        S *scores = nullptr;
        int *max_output_size_ =  nullptr;
        float *iou_threshold_ =  nullptr;
        float *scores_threshold_ =  nullptr;
        int *output_ptr = nullptr;
        T *boxes = nullptr;
        int *index_buff = nullptr;
        S *data_buff = nullptr;
        bool *sel_mask = nullptr;
        bool *box_mask = nullptr;


        int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_ptr);
        if (flag != 0) {
        return flag;
        }

        flag = GetDeviceAddress<S>(input_ptrs, 1, kernel_name_, &scores);
        if (flag != 0) {
            return flag;
        }

        flag = GetDeviceAddress<int>(input_ptrs, 2, kernel_name_, &max_output_size_);
        if (flag != 0) {
            return flag;
        }

        flag = GetDeviceAddress<float>(input_ptrs, 3, kernel_name_, &iou_threshold_);
        if (flag != 0) {
            return flag;
        }

        flag = GetDeviceAddress<float>(input_ptrs, 4, kernel_name_, &scores_threshold_);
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
     
        flag = GetDeviceAddress<S>(work_ptrs, 4, kernel_name_, &data_buff);
        if (flag != 0) {
            return flag;
        }       
     
        flag = GetDeviceAddress<int>(output_ptrs, 0, kernel_name_, &output_ptr);
        if (flag != 0) {
            return flag;
        }
   
        const int box_size = 4;
        post_output_size_ = DoNms(num_input, scores, input_ptr, iou_threshold_, scores_threshold_, index_buff, data_buff, max_output_size_, box_size, boxes, sel_mask, box_mask, output_ptr, reinterpret_cast<cudaStream_t>(cuda_stream));
        // std::cout<<"output_ptr"<<std::endl;
        // for (int i=0;i<output_ptr.size();i++)
        //     std::cout<<output_ptr.at(i)<<std::endl;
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
    float iou_threshold;
    int post_output_size_;
    }; 
} // cukernel
} // mindspore
#endif //MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_NONMAXSUPPRESSIONV3_GPU_KERNEL_H_