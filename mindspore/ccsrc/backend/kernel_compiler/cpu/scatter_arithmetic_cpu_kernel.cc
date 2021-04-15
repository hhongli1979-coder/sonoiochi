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
#include <string>
#include <map>
#include <limits>
#include "backend/kernel_compiler/cpu/scatter_arithmetic_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {

template <typename T>
void ScatterArithmeticCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  auto kernel_name = AnfAlgo::GetCNodeName(kernel_node);
  static const std::map<std::string, OperateType> kScatterArithmeticBinOpTypeMap = {
    {prim::kPrimScatterAdd->name(), SCATTERADD},      {prim::kPrimScatterSub->name(), SCATTERSUB},
    {prim::kPrimScatterMul->name(), SCATTERMUL},      {prim::kPrimScatterDiv->name(), SCATTERDIV},
    {prim::kPrimScatterMax->name(), SCATTERMAX},      {prim::kPrimScatterMin->name(), SCATTERMIN},
    {prim::kPrimScatterUpdate->name(), SCATTERUPDATE}};
  if (kScatterArithmeticBinOpTypeMap.find(kernel_name) != kScatterArithmeticBinOpTypeMap.end()) {
    operate_type_ = kScatterArithmeticBinOpTypeMap.at(kernel_name);
  } else {
    MS_LOG(EXCEPTION) << "Not support " << kernel_name;
  }
  auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  input_size_ = 1;
  inner_size_ = 1;
  for (size_t i = 1; i < input_shape.size(); i++) {
    inner_size_ *= input_shape[i];
  }
  input_size_ = input_shape[0] * inner_size_;
  auto indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  indices_size_ = 1;
  for (size_t i = 0; i < indices_shape.size(); i++) {
    indices_size_ *= indices_shape[i];
  }
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::CheckParam(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != 3) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but ScatterAdd needs 3 inputs.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but ScatterAdd has 1 output.";
  }
}

template <typename T>
bool ScatterArithmeticCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &workspace,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  static const std::map<OperateType, std::function<void(ScatterArithmeticCPUKernel *, T *, const int *, const T *)>>
    kScatterArithmeticBinOpFuncMap{{SCATTERADD, &ScatterArithmeticCPUKernel<T>::ScatterAdd},
                                   {SCATTERSUB, &ScatterArithmeticCPUKernel<T>::ScatterSub},
                                   {SCATTERMUL, &ScatterArithmeticCPUKernel<T>::ScatterMul},
                                   {SCATTERDIV, &ScatterArithmeticCPUKernel<T>::ScatterDiv},
                                   {SCATTERMAX, &ScatterArithmeticCPUKernel<T>::ScatterMax},
                                   {SCATTERMIN, &ScatterArithmeticCPUKernel<T>::ScatterMin},
                                   {SCATTERUPDATE, &ScatterArithmeticCPUKernel<T>::ScatterUpdate}};
  if (kScatterArithmeticBinOpFuncMap.find(operate_type_) != kScatterArithmeticBinOpFuncMap.end()) {
    T *input = reinterpret_cast<T *>(inputs[0]->addr);
    int *indices = reinterpret_cast<int *>(inputs[1]->addr);
    T *updates = reinterpret_cast<T *>(inputs[2]->addr);
    T *output = reinterpret_cast<T *>(outputs[0]->addr);
    kScatterArithmeticBinOpFuncMap.at(operate_type_)(this, input, indices, updates);
    auto ret = memcpy_s(output, input_size_ * sizeof(T), input, input_size_ * sizeof(T));
    if (ret != EOK) {
      MS_LOG(EXCEPTION) << "Memory copy failed!";
    }
  } else {
    MS_LOG(EXCEPTION) << "Not support operator type:" << operate_type_;
  }
  return true;
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::ScatterAdd(T *input, const int *indices, const T *updates) {
  auto task = [this, input, indices, updates](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < inner_size_; j++) {
        input[indices[i] * inner_size_ + j] += updates[i * inner_size_ + j];
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, indices_size_);
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::ScatterSub(T *input, const int *indices, const T *updates) {
  auto task = [this, input, indices, updates](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < inner_size_; j++) {
        input[indices[i] * inner_size_ + j] -= updates[i * inner_size_ + j];
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, indices_size_);
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::ScatterMul(T *input, const int *indices, const T *updates) {
  auto task = [this, input, indices, updates](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < inner_size_; j++) {
        input[indices[i] * inner_size_ + j] *= updates[i * inner_size_ + j];
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, indices_size_);
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::ScatterDiv(T *input, const int *indices, const T *updates) {
  auto task = [this, input, indices, updates](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < inner_size_; j++) {
        auto dividend = input[indices[i] * inner_size_ + j];
        auto divisor = updates[i * inner_size_ + j];
        if (divisor == 0) {
          if (dividend == 0) {
            input[indices[i] * inner_size_ + j] = std::numeric_limits<T>::quiet_NaN();
            continue;
          }
          if (std::numeric_limits<T>::has_infinity) {
            input[indices[i] * inner_size_ + j] =
              dividend > 0 ? std::numeric_limits<T>::infinity() : -std::numeric_limits<T>::infinity();
          } else {
            input[indices[i] * inner_size_ + j] =
              dividend > 0 ? std::numeric_limits<T>::max() : std::numeric_limits<T>::min();
          }
          continue;
        }
        input[indices[i] * inner_size_ + j] = dividend / divisor;
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, indices_size_);
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::ScatterMax(T *input, const int *indices, const T *updates) {
  auto task = [this, input, indices, updates](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < inner_size_; j++) {
        input[indices[i] * inner_size_ + j] = input[indices[i] * inner_size_ + j] > updates[i * inner_size_ + j]
                                                ? input[indices[i] * inner_size_ + j]
                                                : updates[i * inner_size_ + j];
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, indices_size_);
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::ScatterMin(T *input, const int *indices, const T *updates) {
  auto task = [this, input, indices, updates](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < inner_size_; j++) {
        input[indices[i] * inner_size_ + j] = input[indices[i] * inner_size_ + j] < updates[i * inner_size_ + j]
                                                ? input[indices[i] * inner_size_ + j]
                                                : updates[i * inner_size_ + j];
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, indices_size_);
}

template <typename T>
void ScatterArithmeticCPUKernel<T>::ScatterUpdate(T *input, const int *indices, const T *updates) {
  auto task = [this, input, indices, updates](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < inner_size_; j++) {
        input[indices[i] * inner_size_ + j] = updates[i * inner_size_ + j];
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, indices_size_);
}
}  // namespace kernel
}  // namespace mindspore
