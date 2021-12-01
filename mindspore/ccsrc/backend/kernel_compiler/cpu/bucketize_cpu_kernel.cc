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

#include "backend/kernel_compiler/cpu/bucketize_cpu_kernel.h"
#include "sys/sysinfo.h"
#include "unistd.h"

namespace mindspore {
namespace kernel {
namespace {
  const uint32_t kOutputNum = 1;
  const uint32_t kInputNum = 1;
  const int64_t kParallelDataNumSameShape = 64 * 1024;
  const int64_t kParallelDataNumSameShapeMid = 35 * 1024;
} // namespace

void BucketizeCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  // cnode_ptr_ = kernel_node;
  input_shape_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  boundaries = AnfAlgo::GetNodeAttr<std::vector<float>>(kernel_node, "boundaries");
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
}

bool BucketizeCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                  const std::vector<kernel::AddressPtr> & /* workspace */,
                                  const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  
  if(dtype_ != kNumberTypeInt32 && dtype_ != kNumberTypeInt64 &&
    dtype_ != kNumberTypeFloat32 && dtype_ != kNumberTypeFloat64) {
    MS_LOG(EXCEPTION) << "Input data type must int32 or int64 or float32 or float64, but got data type " << dtype_;
    return false;
  }
  
  // """check output data type"""
  // ,,,,,,,,,,,,,,,,,,,,,
  // """check output data type"""
  std::vector<size_t> input_sizes = {};
  std::vector<size_t> output_sizes = {};
  CPUKernelUtils::GetElementNumEveryDim(input_shape_, &input_sizes);
  CPUKernelUtils::GetElementNumEveryDim(output_shape_, &output_sizes);
  if (input_sizes != output_sizes) {
    MS_LOG(EXCEPTION) << "The tensor shape of input need be same with output.";
    return false;
  }

  switch (dtype_) {
    case kNumberTypeInt32 :
      BucketizeCompute<int32_t>(inputs, outputs);
      break;
    case kNumberTypeInt64 :
      BucketizeCompute<int64_t>(inputs, outputs);
      break;
    case kNumberTypeFloat32 :
      BucketizeCompute<float>(inputs, outputs);
      break;
    case kNumberTypeFloat64 :
      BucketizeCompute<double>(inputs, outputs);
      break;
  default:
    MS_LOG(EXCEPTION) << "Bucketize kernel data type " << dtype_ << "not support.";
    return false;
  }
  return true;
}

// """modify BucketizeCompute"""
template <typename T>
uint32_t BucketizeCPUKernel::BucketizeCompute(const std::vector<AddressPtr> &inputs,
                                              const std::vector<AddressPtr> &outputs) {
  // const int64_t data_num = get_tensor_length(ctx.Input(0));
  auto input_data = reinterpret_cast<T *>(inputs[0]->addr);
  auto output_data = reinterpret_cast<int32_t *>(outputs[0]->addr);
  int64_t data_num = 1;
  for (uint i = 0; i < input_shape_.size(); i++) {
    data_num *= input_shape_[i];
  }

  std::vector<float> boundaries_data = boundaries;
  std::sort(boundaries_data.begin(), boundaries_data.end());

  if (data_num >= kParallelDataNumSameShape) {
    uint32_t min_core_num = 1;
    uint32_t max_core_num =
    std::max(min_core_num, (uint32_t)sysconf(_SC_NPROCESSORS_ONLN) - 2);
  if (data_num <= kParallelDataNumSameShapeMid) {
    max_core_num = std::min(max_core_num, 4U);   // up to 4 cpu cores
  }

  if (max_core_num > data_num) {
    max_core_num = data_num;
  }
 
  auto sharder_bucketize = [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; i++) {
      auto first_bigger_it = std::upper_bound(
          boundaries_data.begin(), boundaries_data.end(), input_data[i]);
      output_data[i] = first_bigger_it - boundaries_data.begin();
    }
  };
  if (max_core_num == 0) {
    MS_LOG(EXCEPTION) << "Divisor max_core_num must not be 0";
  }
  CPUKernelUtils::ParallelFor(sharder_bucketize, data_num, data_num / max_core_num);
  } else {
      for (int64_t i = 0; i < data_num; i++) {
        auto first_bigger_it = std::upper_bound(
            boundaries_data.begin(), boundaries_data.end(), input_data[i]);
        output_data[i] = first_bigger_it - boundaries_data.begin();
      }
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
