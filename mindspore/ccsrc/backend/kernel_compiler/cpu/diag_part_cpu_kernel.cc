// /**
//  * Copyright 2020-2021 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */

// #include <cmath>
// #include "backend/kernel_compiler/cpu/diag_cpu_kernel.h"

// namespace mindspore {
// namespace kernel {

// void DiagCPUKernel::InitKernel(const CNodePtr &kernel_node) 
// { 
//     MS_EXCEPTION_IF_NULL(kernel_node); 
//     kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
// }

// template <typename T>
// bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace, 
//                 const std::vector<AddressPtr> &outputs)
// {
//     auto input_num = AnfAlgo::GetInputTensorNum(kernel_node);
// 	auto output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
// 	CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEqualCountInputsNum, kernel_name_);
// 	CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEqualCountOutputsNum, kernel_name_);
	
// 	const auto *input_addr = reinterpret_cast<T *>(inputs[0]->addr);
// 	auto *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
	
// 	size_t elem_num = (size_t) sqrt(inputs[0]->size / sizeof(int));
// 	for(sise_t i = 0; i < elem_num; i++) {
// 		output_addr[i] = input_addr[i * elem_num + i];
// 	}
	
// 	return true;
// }

// }
// }