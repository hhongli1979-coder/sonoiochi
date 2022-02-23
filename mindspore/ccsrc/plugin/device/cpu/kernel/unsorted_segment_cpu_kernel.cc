/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include <vector>
#include <memory>
#include <complex>
#include <unordered_map>
#include "plugin/device/cpu/kernel/unsorted_segment_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kUnsortedSegmentInputsNum = 2;
constexpr size_t kUnsortedSegmentOutputsNum = 1;
constexpr int16_t kPadNumb = 1;
}  // namespace
template <typename T, typename S>
void UnsortedSegmentCpuKernelMod<T, S>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  segment_ids_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto segment_ids_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  auto output_shape = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  if (output_shape.empty()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of output should be at least 1, but got empty tensor.";
  }
  for (size_t i = 0; i < input_shape.size(); ++i) {
    unit_num_ *= input_shape[i];
    if (i >= segment_ids_shape.size()) {
      input_dim1_ *= input_shape[i];
    }
  }
  output_dim0_ = output_shape[0];
  for (size_t j = 1; j < output_shape.size(); j++) {
    output_dim1_ *= output_shape[j];
  }
  InitComputeFunc();
}

template <typename T, typename S>
void UnsortedSegmentCpuKernelMod<T, S>::InitComputeFunc() {
  static const std::unordered_map<std::string, TypeComputeFunc> unsortedsegmentMathFuncMap{
    {prim::kPrimUnsortedSegmentSum->name(), &UnsortedSegmentCpuKernelMod<T, S>::Sum},
    {prim::kPrimUnsortedSegmentProd->name(), &UnsortedSegmentCpuKernelMod<T, S>::Prod}};
  if (unsortedsegmentMathFuncMap.find(kernel_name_) == unsortedsegmentMathFuncMap.end()) {
    MS_LOG(EXCEPTION) << "For 'UnsortedSegment', only supports operators in " << Unorderedmap2Str(unsortedsegmentMathFuncMap)
                      << ", but got " << kernel_name_;
  }
  compute_func_ = unsortedsegmentMathFuncMap.at(kernel_name_);
}

template <typename T, typename S>
bool UnsortedSegmentCpuKernelMod<T, S>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                               const std::vector<kernel::AddressPtr> &,
                                               const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kUnsortedSegmentInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kUnsortedSegmentOutputsNum, kernel_name_);
  T *input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  S *indices_addr = reinterpret_cast<S *>(inputs[1]->addr);
  bool ret{true};
  ret = compute_func_(this, input_addr, indices_addr, outputs);
  return ret;
}

template <typename T, typename S>
bool UnsortedSegmentCpuKernelMod<T, S>::Sum(const T *input_addr, const S *indices_addr, const std::vector<kernel::AddressPtr> &outputs) {
  T *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  auto ret = memset_s(output_addr, outputs[0]->size, 0, outputs[0]->size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "Output buff memset fail. ret:" << ret;
    return false;
  }
  for (size_t i = 0; i < unit_num_; ++i) {
    size_t j = i / input_dim1_;
    size_t k = i % input_dim1_;
    S index = indices_addr[j];
    if (index < 0 || index >= SizeToInt(output_dim0_)) {
      continue;
    }
    size_t output_index = index * output_dim1_ + k;
    output_addr[output_index] += input_addr[i];
  }
  return true;
}

template <typename T, typename S>
bool UnsortedSegmentCpuKernelMod<T, S>::Prod(const T *input_addr, const S *indices_addr, const std::vector<kernel::AddressPtr> &outputs) {
  T *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  auto ret = memset_s(output_addr, outputs[0]->size, 0, outputs[0]->size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "Output buff memset fail. ret:" << ret;
    return false;
  }
  T pad_numb = (T)kPadNumb;
  for (size_t i = 0; i < outputs[0]->size; i++) {
    output_addr[i] = pad_numb;
  }
  for (size_t i = 0; i < unit_num_; ++i) {
    size_t j = i / input_dim1_;
    size_t k = i % input_dim1_;
    S index = indices_addr[j];
    if (index < 0 || index >= SizeToInt(output_dim0_)) {
      continue;
    }
    size_t output_index = index * output_dim1_ + k;
    output_addr[output_index] *= input_addr[i];
  }
  return true;
}

}  // namespace kernel
}  // namespace mindspore