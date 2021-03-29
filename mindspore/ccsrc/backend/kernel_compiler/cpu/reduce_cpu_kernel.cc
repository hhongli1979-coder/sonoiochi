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

#include "backend/kernel_compiler/cpu/reduce_cpu_kernel.h"
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_set>

namespace mindspore {
namespace kernel {
template <typename T>
void ReduceCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  auto axis_addr = AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr(AXIS);
  if (axis_addr->isa<ValueTuple>() || axis_addr->isa<ValueList>()) {
    axis_ = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, AXIS);
  } else if (axis_addr->isa<Int64Imm>()) {
    axis_.emplace_back(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, AXIS));
  } else {
    MS_LOG(EXCEPTION) << "Attribute is invalid";
  }

  int dimension = input_shape_.size();
  std::transform(axis_.begin(), axis_.end(), axis_.begin(),
                 [dimension](const auto &a) { return a < 0 ? dimension + a : a; });
  sort(axis_.begin(), axis_.end());
  auto kernel_name = AnfAlgo::GetCNodeName(kernel_node);
  if (kernel_name == "ReduceMax") {
    reduce_type_ = 1;
    reduce_func_ = [](const T *input, size_t pos, T *out) { *out = std::max(input[pos], *out); };
  } else if (kernel_name == "ReduceMin") {
    reduce_type_ = 2;
    reduce_func_ = [](const T *input, size_t pos, T *out) { *out = std::min(input[pos], *out); };
  } else if (kernel_name == "ReduceSum") {
    reduce_type_ = 3;
    reduce_func_ = [](const T *input, size_t pos, T *out) { *out += input[pos]; };
  } else if (kernel_name == "ReduceMean") {
    reduce_type_ = 4;
    reduce_func_ = [](const T *input, size_t pos, T *out) { *out += input[pos]; };
  } else {
    MS_LOG(EXCEPTION) << "unsupported reduce type: " << reduce_type_;
  }
}

template <typename T>
bool ReduceCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                const std::vector<kernel::AddressPtr> & /*workspaces*/,
                                const std::vector<kernel::AddressPtr> &outputs) {
  size_t input_size = inputs[0]->size / sizeof(T);
  auto input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  if (axis_.empty() || input_shape_.empty() || input_shape_.size() == 1) {
    // Get one ret
    *output_addr = input_addr[0];
    for (size_t i = 1; i < input_size; ++i) {
      reduce_func_(input_addr, i, output_addr);
    }
    if (reduce_type_ == 4) {  // 4 is reduce mean
      *output_addr /= input_size;
    }
  } else {
    // Calculate transpose axes and stride
    int dimension = input_shape_.size();
    size_t stride = 1;
    std::vector<size_t> axes(input_shape_.size());
    int j = 0;
    int k = 0;
    for (int i = 0; i < dimension; ++i) {
      if (i != axis_[j]) {
        axes[k] = i;
        ++k;
      } else {
        stride *= input_shape_[i];
        ++j;
      }
    }
    for (auto &it : axis_) {
      axes[k] = it;
      ++k;
    }
    MS_LOG_WARNING << "stride: " << stride;
    MS_LOG_WARNING << axes[0] << "," << axes[1];
    size_t output_size = outputs[0]->size / sizeof(T);
    TransposeIterator iter(output_shape_, std::move(axes), 0, input_shape_);
    for (size_t i = 0; i < output_size; ++i) {
      MS_LOG_WARNING << "pos: " << i << ", input: " << iter.GetPos();
      output_addr[i] = input_addr[iter.GetPos()];
      iter.GenNextPos();
      for (size_t v = 1; v < stride; ++v) {
        MS_LOG_WARNING << "pos: " << i << ", input: " << iter.GetPos();
        reduce_func_(input_addr, iter.GetPos(), &output_addr[i]);
        iter.GenNextPos();
      }
      if (reduce_type_ == 4) {  // 4 is reduce mean
        output_addr[i] /= stride;
      }
    }
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
