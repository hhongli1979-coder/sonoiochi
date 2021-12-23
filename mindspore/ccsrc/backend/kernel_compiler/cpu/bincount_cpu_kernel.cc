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
#include "backend/kernel_compiler/cpu/bincount_cpu_kernel.h"

#include "runtime/device/cpu/cpu_device_address.h"
#include "mindspore/core/ops/op_utils.h"

namespace {
const size_t kOutputNum = 1;
const size_t kInputNum = 3;
const size_t kParallelDataNum = 64 * 1024;
const size_t kParallelDataNumSameShapeMid = 35 * 1024;
const int kInputIndex2 = 2;

#define BINCOUNT_COMPUTE_CASE(DTYPE, TYPE, CTX)               \
  case (DTYPE): {                                             \
    size_t result = BincountCompute<TYPE>(CTX);               \
    if (result != KERNEL_STATUS_OK) {                         \
      MS_LOG(EXCEPTION) << "Bincount kernel compute failed."; \
      return result;                                          \
    }                                                         \
    break;                                                    \
  }

int64_t get_tensor_length(const std::vector<size_t> &t) {
  size_t length = 1;
  for (uint32_t i = 0; i < t.size(); i++) {
    length *= t[i];
  }
  return length;
}
}  // namespace

namespace mindspore {
namespace kernel {
std::string VectorToString(const std::vector<size_t> &val) {
  std::string str;
  auto size = val.size();
  for (size_t i = 0; i < size; i++) {
    str += std::to_string(val[i]);
    if (i != size - 1) {
      str += ",";
    }
  }
  return str;
}

void BincountCpuKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  input_arr_sizes = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input_size_sizes = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  input_weights_sizes = AnfAlgo::GetInputDeviceShape(kernel_node, kInputIndex2);
  dt_arr = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  dt_size = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  dt_weights = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputIndex2);
  dt_output = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  output_sizes = AnfAlgo::GetOutputInferShape(kernel_node, 0);
}

template <typename T_in, typename T_out>
void BincountTask(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspaces,
                  const std::vector<AddressPtr> &outputs, const std::vector<size_t> &output_sizes, int32_t num_bins,
                  const std::vector<size_t> &input_arr_sizes, const std::vector<size_t> &input_weights_sizes) {
  auto bin_array = reinterpret_cast<T_in *>(inputs[0]->addr);
  auto input_weights = reinterpret_cast<T_in *>(inputs[kInputIndex2]->addr);
  T_out *bin_weights = nullptr;
  if (input_weights_sizes[0] != 0) {
    bin_weights = reinterpret_cast<T_out *>(input_weights);
  }
  auto output_data = reinterpret_cast<T_out *>(outputs[0]->addr);

  const int64_t data_num = get_tensor_length(input_arr_sizes);
  for (int64_t i = 0; i < num_bins; i++) {
    output_data[i] = 0;
  }

  if (true) {
    if (input_weights_sizes[0] == 0) {
      for (int64_t i = 0; i < data_num; i++) {
        T_in value = bin_array[i];
        if (value < num_bins) {
          output_data[value] += T_out(1);
        }
      }
    } else {
      for (int64_t i = 0; i < data_num; i++) {
        T_in value = bin_array[i];
        if (value < num_bins) {
          if (bin_weights != nullptr) {
            output_data[value] += bin_weights[i];
          }
        }
      }
    }
  }
}

void BincountCpuKernel::SetMap() {
  calls_[kNumberTypeInt32][kNumberTypeFloat32] = BincountTask<int32_t, float>;
  calls_[kNumberTypeInt32][kNumberTypeInt32] = BincountTask<int32_t, int32_t>;
  calls_[kNumberTypeInt32][kNumberTypeInt64] = BincountTask<int32_t, int64_t>;
  calls_[kNumberTypeInt32][kNumberTypeFloat64] = BincountTask<int32_t, double>;
}

bool BincountCpuKernel::Compute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspaces,
                                const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  if (input_weights_sizes.size() != 0) {
    if (input_arr_sizes.size() != input_weights_sizes.size()) {
      MS_LOG(EXCEPTION) << "The tensor shape of input_arr [%s] need be same with input_weights [%s].",
        VectorToString(input_arr_sizes).c_str(), VectorToString(input_weights_sizes).c_str();
    }
  }

  MS_EXCEPTION_IF_NULL(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(inputs[1]->addr);
  if (dt_arr != kNumberTypeInt32) {
    MS_LOG(EXCEPTION) << "Input_arr data type must DT_INT32, but got data type" << dt_arr;
  }
  if (dt_size != kNumberTypeInt32) {
    MS_LOG(EXCEPTION) << "Input_size data type must DT_INT32, but got data type" << dt_size;
  }
  if ((dt_weights != kNumberTypeFloat32 && dt_weights != kNumberTypeInt32 && dt_weights != kNumberTypeInt64 &&
       dt_weights != kNumberTypeFloat64)) {
    MS_LOG(EXCEPTION) << "Input_weights data type must DT_FLOAT or DT_INT32 or DT_INT64 or DT_DOUBLE,"
                         "but got data type"
                      << dt_weights;
  }
  if (input_size_sizes.size() != 0) {
    MS_LOG(EXCEPTION) << "Input_size should be a scalar, but got rank [%d].", input_size_sizes.size();
  }
  auto num_bins = reinterpret_cast<int32_t *>(inputs[1]->addr);
  if (*num_bins < 0) {
    MS_LOG(EXCEPTION) << "num_size should be nonnegative, but got" << *num_bins;
  }
  if ((dt_output != kNumberTypeFloat32 && dt_output != kNumberTypeInt32 && dt_output != kNumberTypeInt64 &&
       dt_output != kNumberTypeFloat64)) {
    MS_LOG(EXCEPTION) << "Output data type must DT_FLOAT or DT_INT32 or DT_INT64 or DT_DOUBLE,"
                         "but got data type "
                      << dt_output;
  }
  if (dt_weights != dt_output) {
    MS_LOG(EXCEPTION) << "The data type of input_weights " << dt_weights << " need be same with output " << dt_output;
  }

  SetMap();
  calls_[dt_arr][dt_weights](inputs, workspaces, outputs, output_sizes, *num_bins, input_arr_sizes,
                             input_weights_sizes);
  calls_.clear();

  return true;
}

bool BincountCpuKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspaces,
                               const std::vector<AddressPtr> &outputs) {
  Compute(inputs, workspaces, outputs);
  return true;
}
}  // namespace kernel
}  // namespace mindspore
