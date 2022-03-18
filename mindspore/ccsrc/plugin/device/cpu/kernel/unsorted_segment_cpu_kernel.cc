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

#include <map>
#include <vector>
#include <memory>
#include <complex>
#include <string>
#include <utility>
#include <algorithm>
#include <unordered_map>
#include "plugin/device/cpu/kernel/unsorted_segment_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
constexpr size_t kPadNumb1 = 1;
constexpr auto kUnsortedSegmentProd = "UnsortedSegmentProd";
constexpr auto kUnsortedSegmentSum = "UnsortedSegmentSum";

template <typename T, typename S>
class UnsortedSegmentCpuTypeFunc : public CpuKernelFunc {
 public:
  ~UnsortedSegmentCpuTypeFunc() override = default;
  explicit UnsortedSegmentCpuTypeFunc(const CNodePtr &kernel_node) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
    dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
    segment_ids_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
    auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    auto segment_ids_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    auto output_shape = common::AnfAlgo::GetOutputInferShape(kernel_node, 0);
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
    output_dim2_ = output_shape[0];
    for (size_t j = 1; j < output_shape.size(); j++) {
      output_dim1_ *= output_shape[j];
      output_dim2_ *= output_shape[j];
    }
    InitComputeFunc();
  }
  bool Sum(const T *input_addr, const S *indices_addr, const std::vector<kernel::AddressPtr> &outputs);
  bool Prod(const T *input_addr, const S *indices_addr, const std::vector<kernel::AddressPtr> &outputs);

  bool RunFunc(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
               const std::vector<AddressPtr> &outputs) override {
    auto *input_addr = reinterpret_cast<T *>(inputs[0]->addr);
    auto *indices_addr = reinterpret_cast<S *>(inputs[1]->addr);
    bool ret{true};
    ret = compute_func_(this, input_addr, indices_addr, outputs);
    return ret;
  }

 private:
  void InitComputeFunc() {
    static const std::unordered_map<std::string, TypeComputeFunc> unsortedsegmentFuncMap{
      {prim::kPrimUnsortedSegmentSum->name(), &UnsortedSegmentCpuTypeFunc<T, S>::Sum},
      {prim::kPrimUnsortedSegmentProd->name(), &UnsortedSegmentCpuTypeFunc<T, S>::Prod}};
    if (unsortedsegmentFuncMap.find(kernel_name_) == unsortedsegmentFuncMap.end()) {
      MS_LOG(EXCEPTION) << "For 'UnsortedSegment', only supports operators in "
                        << Unorderedmap2Str(unsortedsegmentFuncMap) << ", but got " << kernel_name_;
    }
    compute_func_ = unsortedsegmentFuncMap.at(kernel_name_);
  }
  std::string kernel_name_;
  TypeId dtype_{kTypeUnknown};
  TypeId segment_ids_dtype_{kTypeUnknown};
  size_t unit_num_{1};
  size_t input_dim1_{1};
  size_t output_dim0_{1};
  size_t output_dim1_{1};
  size_t output_dim2_{1};
  using TypeComputeFunc = std::function<bool(UnsortedSegmentCpuTypeFunc *, const T *input_addr, const S *indices_addr,
                                             const std::vector<kernel::AddressPtr> &outputs)>;
  TypeComputeFunc compute_func_{nullptr};
};

template <typename T, typename S>
bool UnsortedSegmentCpuTypeFunc<T, S>::Sum(const T *input_addr, const S *indices_addr,
                                           const std::vector<kernel::AddressPtr> &outputs) {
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
bool UnsortedSegmentCpuTypeFunc<T, S>::Prod(const T *input_addr, const S *indices_addr,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  T *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  auto ret = memset_s(output_addr, output_dim2_, 0, output_dim2_);
  if (ret != EOK) {
    MS_LOG(ERROR) << "Output buff memset fail. ret:" << ret;
    return false;
  }
  T pad_numb1 = static_cast<T>(kPadNumb1);
  for (size_t i = 0; i < output_dim2_; i++) {
    output_addr[i] = pad_numb1;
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

template <typename T, typename S>
std::shared_ptr<CpuKernelFunc> SpecializeUnsortedSegmentFunc(const CNodePtr &kernel_node) {
  return std::make_shared<UnsortedSegmentCpuTypeFunc<T, S>>(kernel_node);
}
using UnsortedSegmentCpuFuncCreator = std::function<std::shared_ptr<CpuKernelFunc>(const CNodePtr &)>;
static std::map<std::string, std::vector<std::pair<KernelAttr, UnsortedSegmentCpuFuncCreator>>> kernel_attr_list = {
  {kUnsortedSegmentSum,
   {{KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
     SpecializeUnsortedSegmentFunc<int8_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
     SpecializeUnsortedSegmentFunc<int16_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
     SpecializeUnsortedSegmentFunc<int32_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
     SpecializeUnsortedSegmentFunc<int64_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
     SpecializeUnsortedSegmentFunc<uint8_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
     SpecializeUnsortedSegmentFunc<uint16_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt32),
     SpecializeUnsortedSegmentFunc<uint32_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt64),
     SpecializeUnsortedSegmentFunc<uint64_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
     SpecializeUnsortedSegmentFunc<float16, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
     SpecializeUnsortedSegmentFunc<float, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
     SpecializeUnsortedSegmentFunc<double, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex64),
     SpecializeUnsortedSegmentFunc<complex64, int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeComplex128),
     SpecializeUnsortedSegmentFunc<complex128, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt8),
     SpecializeUnsortedSegmentFunc<int8_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt16),
     SpecializeUnsortedSegmentFunc<int16_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
     SpecializeUnsortedSegmentFunc<int32_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
     SpecializeUnsortedSegmentFunc<int64_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt8),
     SpecializeUnsortedSegmentFunc<uint8_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt16),
     SpecializeUnsortedSegmentFunc<uint16_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt32),
     SpecializeUnsortedSegmentFunc<uint32_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt64),
     SpecializeUnsortedSegmentFunc<uint64_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat16),
     SpecializeUnsortedSegmentFunc<float16, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
     SpecializeUnsortedSegmentFunc<float, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat64),
     SpecializeUnsortedSegmentFunc<double, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex64),
     SpecializeUnsortedSegmentFunc<complex64, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex128),
     SpecializeUnsortedSegmentFunc<complex128, int64_t>}}},
  {kUnsortedSegmentProd,
   {{KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
     SpecializeUnsortedSegmentFunc<int8_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
     SpecializeUnsortedSegmentFunc<int16_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
     SpecializeUnsortedSegmentFunc<int32_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
     SpecializeUnsortedSegmentFunc<int64_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
     SpecializeUnsortedSegmentFunc<uint8_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
     SpecializeUnsortedSegmentFunc<uint16_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt32),
     SpecializeUnsortedSegmentFunc<uint32_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt64),
     SpecializeUnsortedSegmentFunc<uint64_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
     SpecializeUnsortedSegmentFunc<float16, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
     SpecializeUnsortedSegmentFunc<float, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
     SpecializeUnsortedSegmentFunc<double, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex64),
     SpecializeUnsortedSegmentFunc<complex64, int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeComplex128),
     SpecializeUnsortedSegmentFunc<complex128, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt8),
     SpecializeUnsortedSegmentFunc<int8_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt16),
     SpecializeUnsortedSegmentFunc<int16_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
     SpecializeUnsortedSegmentFunc<int32_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
     SpecializeUnsortedSegmentFunc<int64_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt8),
     SpecializeUnsortedSegmentFunc<uint8_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt16),
     SpecializeUnsortedSegmentFunc<uint16_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt32),
     SpecializeUnsortedSegmentFunc<uint32_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt64),
     SpecializeUnsortedSegmentFunc<uint64_t, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat16),
     SpecializeUnsortedSegmentFunc<float16, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
     SpecializeUnsortedSegmentFunc<float, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat64),
     SpecializeUnsortedSegmentFunc<double, int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex64),
     SpecializeUnsortedSegmentFunc<complex64, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex128),
     SpecializeUnsortedSegmentFunc<complex128, int64_t>}}}};
}  // namespace

void UnsortedSegmentCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  if (kernel_name_ != kernel_type_) {
    MS_LOG(EXCEPTION) << "Need to be " << kernel_type_ << " but got kernel name as " << kernel_name_;
  }

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "UnsortedSegment does not support this kernel data type: " << kernel_attr;
  }
  func_obj_ = kernel_attr_list[kernel_name_][index].second(kernel_node);
}

std::vector<KernelAttr> UnsortedSegmentCpuKernelMod::GetOpSupport() {
  auto iter = kernel_attr_list.find(kernel_type_);
  if (iter == kernel_attr_list.end()) {
    MS_LOG(EXCEPTION) << "UnsortedSegment cpu does not support " << kernel_type_;
  }

  std::vector<KernelAttr> support_list;
  std::transform(iter->second.begin(), iter->second.end(), std::back_inserter(support_list),
                 [](const std::pair<KernelAttr, UnsortedSegmentCpuFuncCreator> &pair) { return pair.first; });

  return support_list;
}

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeCpuKernelMod, UnsortedSegmentSum,
                                 []() { return std::make_shared<UnsortedSegmentCpuKernelMod>(kUnsortedSegmentSum); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeCpuKernelMod, UnsortedSegmentProd,
                                 []() { return std::make_shared<UnsortedSegmentCpuKernelMod>(kUnsortedSegmentProd); });
}  // namespace kernel
}  // namespace mindspore
