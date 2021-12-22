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

#include "backend/kernel_compiler/cpu/multinomial_cpu_kernel.h"
#include <Eigen/Dense>
#include <algorithm>
#include <random>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
template <typename T_in, typename T_out>
void MultinomialCPUKernel<T_in, T_out>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  auto dtype_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "dtype");

  // check input datatype
  auto input0_datatype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  switch (input0_datatype) {
    case kNumberTypeFloat64:
    case kNumberTypeFloat32:
    case kNumberTypeFloat16:
      break;
    default:
      MS_LOG(EXCEPTION) << "Unsupported input[0] type found.";
  }
  auto input1_datatype = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  if (input1_datatype != kNumberTypeInt32) {
    MS_LOG(EXCEPTION) << "Unsupported input[1] type found.";
  }

  input_shape_0_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input_shape_1_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

  // check input dimension
  // The dimensions of input tensor must be 2, with data type of float32.
  if (input_shape_0_.size() == 2) {
    workspace_size_list_.push_back(input_shape_1_[0] * input_shape_0_[0] * sizeof(T_in));
  } else {
    MS_LOG(EXCEPTION) << "Input[0] should be a matrix.";
  }
  if (input_shape_1_.size() != 0) {
    MS_LOG(EXCEPTION) << "Input[1] should be a scalar.";
  }

  seed_ = static_cast<int>(GetValue<int64_t>(AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("seed")));
  seed2_ = static_cast<int>(GetValue<int64_t>(AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("seed2")));

  // set attr dtype to default val
  //  auto data_type = kNumberTypeInt64;
  //  //auto attr_dtype = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "dtype");
  //  //MS_EXCEPTION_IF_NULL(attr_dtype)
  //  //if (attr_dtype != nullptr) {
  //  // check attr dtype
  //  data_type = static_cast<std::string>(AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("dtype"));
  //  if (data_type != kNumberTypeInt32 || data_type != kNumberTypeInt64){
  //    MS_LOG(EXCEPTION) << "Unsupported attr[dtype] type found.";
  //  }
  //
  //  // attr dtype & output type match
  //  auto output_data_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  //  if (data_type != output_data_type) {
  //    MS_LOG(EXCEPTION) << "Multinomial kernel data type not matched, dtype is " << data_type << " , out_data_type is
  //    "
  //    << output_data_type << ".";
  //  }
}

template <typename T_in, typename T_out>
bool MultinomialCPUKernel<T_in, T_out>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                               const std::vector<kernel::AddressPtr> &workspace,
                                               const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.size() != 2) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 2, but got " << inputs.size()
                      << "input(s).";
  }
  if (workspace.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of workspace should be 1, but got "
                      << workspace.size() << "workspace(s).";
  }
  if (outputs.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be 1, but got " << outputs.size()
                      << "output(s).";
  }
  MS_EXCEPTION_IF_NULL(inputs[0]);
  MS_EXCEPTION_IF_NULL(inputs[1]);
  MS_EXCEPTION_IF_NULL(workspace[0]);
  MS_EXCEPTION_IF_NULL(outputs[0]);

  auto *input_tensor = reinterpret_cast<T_in *>(inputs[0]->addr);
  auto num_sample = reinterpret_cast<int32_t *>(inputs[1]->addr)[0];
  auto *output = reinterpret_cast<T_out *>(outputs[0]->addr);
  auto *cumulative_value = reinterpret_cast<T_in *>(workspace[0]->addr);

  // check num_samples nonnegative
  if (num_sample < 0) {
    MS_LOG(EXCEPTION) << "num_samples should be nonnegative, but got " << num_sample << ".";
  }

  MS_EXCEPTION_IF_NULL(input_tensor);
  MS_EXCEPTION_IF_NULL(output);
  MS_EXCEPTION_IF_NULL(cumulative_value);

  int num_row = 1;
  if (input_shape_0_.size() == 2) {
    num_row = input_shape_0_[0];
  }
  // check num_classes positive
  int num_col = input_shape_0_[input_shape_0_.size() - 1];
  if (num_col <= 0) {
    MS_LOG(EXCEPTION) << "num_classes should be positive, but got " << num_col << ".";
  }

  for (int i = 0; i < num_row; ++i) {
    // Compute the cumulative array.
    cumulative_value[i * num_col] = input_tensor[i * num_col];
    for (int j = 1; j < num_col; ++j) {
      size_t index = i * num_col + j;
      cumulative_value[index] = cumulative_value[index - 1] + input_tensor[index];
    }

    // Normalize the cumulative array.
    size_t sum = cumulative_value[(i + 1) * num_col - 1];
    if (sum != 0) {
      for (int k = 0; k < num_col; ++k) {
        size_t index = i * num_col + k;
        // cumulative_value[index] /= sum;
        cumulative_value[index] = cumulative_value[index] / sum;
      }
    }

    // Initialize random generator.
    std::uniform_real_distribution<float> dist(0.0, 1.0);
    int64_t RNG_seed = 0;
    if (seed2_ > 0) {
      RNG_seed = seed2_;
    } else if (seed_ > 0) {
      RNG_seed = seed_;
    } else {
      std::random_device rd;
      RNG_seed = static_cast<int64_t>(rd());
    }
    std::default_random_engine rng{RNG_seed};

    // Sample data from cumulative array.
    for (int n = 0; n < num_sample; ++n) {
      auto rand_prob = dist(rng);
      int begin = 0;
      int end = num_col - 1;

      while (end - begin > 0) {
        int pivot = begin + (end - begin) / 2;
        float pivot_prob = cumulative_value[i * num_col + pivot];
        if (pivot_prob > rand_prob) {
          end = pivot;
        } else {
          begin = pivot + 1;
        }
      }
      output[i * num_sample + n] = begin;
    }
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
