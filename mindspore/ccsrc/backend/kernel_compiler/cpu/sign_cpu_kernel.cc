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

#include "backend/kernel_compiler/cpu/sign_cpu_kernel.h"
#include "Eigen/Dense"
#include "Eigen/Core"

namespace mindspore {
    namespace kernel { 
    namespace { 
    const uint32_t kOutputNum = 1;
    const uint32_t kInputNum = 1;
    constexpr int64_t kParallelDataNums = 128 * 1024;

    #define SIGN_COMPUTE_CASE(DTYPE, TYPE, INPUTS, OUTPUTS)             \
    case (DTYPE): {                                       \
        bool result = SignCompute<TYPE>(INPUTS, OUTPUTS);           \
        if (result != true) {                   \
        MS_LOG(EXCEPTION) << "Sign kernel compute failed.";  \
        return result;                                    \
        }                                                   \
        break;                                              \
    }

    #define SIGN_COMPUTE_CASE2(DTYPE, TYPE, INPUTS, OUTPUTS)            \
    case (DTYPE): {                                       \
        bool result = SignComputeComplex<TYPE>(INPUTS, OUTPUTS);          \
        if (result != true) {                   \
        MS_LOG(EXCEPTION) << "Sign kernel compute failed.";  \
        return result;                                    \
        }                                                   \
        break;                                              \
    }
    }  // namespace

        void SignCPUKernel::InitKernel(const CNodePtr &kernel_node) { 
            MS_EXCEPTION_IF_NULL(kernel_node);
            kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
            inputShape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
            inputType = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
            outputShape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
            outputType = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
            for (const uint64_t &d : outputShape) {
                tensor_size_ *= d;
            }
            node_wpt_ = kernel_node;
        }
        bool SignCPUKernel::Launch( 
            const std::vector<kernel::AddressPtr> &inputs, 
            const std::vector<kernel::AddressPtr> &workspace, 
            const std::vector<kernel::AddressPtr> &outputs) { 

            CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
            CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
                    
            TypeId data_type = inputType;
              
            switch (data_type) {
                SIGN_COMPUTE_CASE(kNumberTypeFloat16, Eigen::half, inputs, outputs)
                SIGN_COMPUTE_CASE(kNumberTypeFloat, float, inputs, outputs)
                SIGN_COMPUTE_CASE(kNumberTypeFloat64, double, inputs, outputs)
                SIGN_COMPUTE_CASE(kNumberTypeInt32, int32_t, inputs, outputs)
                SIGN_COMPUTE_CASE(kNumberTypeInt64, int64_t, inputs, outputs)
                SIGN_COMPUTE_CASE2(kNumberTypeComplex64, std::complex<float>, inputs, outputs)
                SIGN_COMPUTE_CASE2(kNumberTypeComplex128, std::complex<double>, inputs, outputs)
                default:
                MS_LOG(EXCEPTION) << "Sign kernel data type [" << TypeIdToType(data_type)->ToString() << "] not support.";
            }
            return false; 
        }

        template <typename T>
        bool SignCPUKernel::SignCompute(const std::vector<kernel::AddressPtr> &inputs,  
                                            const std::vector<kernel::AddressPtr> &outputs) {
            auto input_x = reinterpret_cast<T *>(inputs[0]->addr);
            auto output_y = reinterpret_cast<T *>(outputs[0]->addr);
            int64_t data_num = tensor_size_;
            int64_t data_size = data_num * sizeof(T);
            if(data_size <= kParallelDataNums){
                for (size_t i = 0; i < size_t(data_num); i++) {
                    if(*(input_x + i) > static_cast<T>(0)){
                        *(output_y + i) = static_cast<T>(1);
                    }else if(*(input_x + i) == static_cast<T>(0)){
                        *(output_y + i) = static_cast<T>(0);
                    }else{
                        *(output_y + i) = static_cast<T>(-1);
                    }
                }
            }else{
                auto shard_sign = [&](size_t start, size_t end) {
                for (size_t i = start; i < end; i++) {
                    if(*(input_x + i) > static_cast<T>(0)){
                    *(output_y + i) = static_cast<T>(1);
                    }else if(*(input_x + i) == static_cast<T>(0)){
                    *(output_y + i) = static_cast<T>(0);
                    }else{
                    *(output_y + i) = static_cast<T>(-1);
                    }
                }
                };
                CPUKernelUtils::ParallelFor(shard_sign, data_num);
            }
            return true;
        }

        template <typename T>
        bool SignCPUKernel::SignComputeComplex(const std::vector<kernel::AddressPtr> &inputs, 
                                                 const std::vector<kernel::AddressPtr> &outputs) {
        auto input_x = reinterpret_cast<T *>(inputs[0]->addr);
        auto output_y = reinterpret_cast<T *>(outputs[0]->addr);
        int64_t data_num = tensor_size_;
        int64_t data_size = data_num * sizeof(T);
        if(data_size <= kParallelDataNums){
            for (size_t i = 0; i < (size_t)data_num; i++) {
            if(*(input_x + i) != static_cast<T>(0)){
                *(output_y + i) = ( *(input_x + i) / Eigen::numext::abs(*(input_x + i)));
            }else{
                *(output_y + i) = static_cast<T>(0);
            }
            }
        }else{
            auto shard_sign = [&](size_t start, size_t end) {
            for (size_t i = start; i < end; i++) {
                if(*(input_x + i) != static_cast<T>(0)){
                *(output_y + i) = ( *(input_x + i) / Eigen::numext::abs(*(input_x + i)));
                }else{
                *(output_y + i) = static_cast<T>(0);
             }
            }
            };
            CPUKernelUtils::ParallelFor(shard_sign, data_num);
        }
            return true;
        }
        
    } // namespace kernel 
} // namespace mindspore