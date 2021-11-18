/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/cpu/diag_cpu_kernel.h"

namespace mindspore {
namespace kernel {

void DiagCPUKernel::InitKernel(const CNodePtr &kernel_node) 
{ 
    MS_EXCEPTION_IF_NULL(kernel_node); 
    // node_ = kernel_node; 
    // x_data_type_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0); 
    // type_size_ = GetTypeByte(TypeIdToType(x_data_type_)); 
}

bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace, 
                const std::vector<AddressPtr> &outputs)
{
    auto input_num = AnfAlgo::GetInputTensorNum(kernel_node);

}

}
}