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

#include "plugin/device/gpu/kernel/math/broadcast_opt_gpu_kernel.h"
#include <memory>

namespace mindspore {
namespace kernel {
void BroadcastOptGpuKernelMod::BroadcastAndSimplifyShape(const std::vector<int64_t> &lft_shape,
                                                         const std::vector<int64_t> &rht_shape,
                                                         const std::vector<int64_t> &out_shape) {
  size_t out_rank = out_shape.size();
  size_t l_rank = lft_shape.size();
  size_t r_rank = rht_shape.size();
  size_t l_offset = out_rank - l_rank;
  std::vector<int64_t> aligned_lft_shape(lft_shape);
  std::vector<int64_t> aligned_rht_shape(rht_shape);
  // broadcast shape
  if (l_offset > 0) {
    std::vector<int64_t> insert_lft(l_offset, 1);
    aligned_lft_shape.insert(aligned_lft_shape.begin(), insert_lft.begin(), insert_lft.end());
  }
  size_t r_offset = out_rank - r_rank;
  if (r_offset > 0) {
    std::vector<int64_t> insert_rht(r_offset, 1);
    aligned_rht_shape.insert(aligned_rht_shape.begin(), insert_rht.begin(), insert_rht.end());
  }
  // simplify shape
  simplified_lft_shape_.clear();
  simplified_rht_shape_.clear();
  simplified_out_shape_.clear();
  int64_t merged_shape = 1;
  for (size_t idx = 0; idx < out_shape.size(); ++idx) {
    if (aligned_lft_shape[idx] * aligned_rht_shape[idx] > 1 &&
        (aligned_lft_shape[idx] == 1 || aligned_rht_shape[idx] == 1)) {
      if (merged_shape > 1) {
        simplified_lft_shape_.emplace_back(merged_shape);
        simplified_rht_shape_.emplace_back(merged_shape);
        simplified_out_shape_.emplace_back(merged_shape);
      }
      simplified_lft_shape_.emplace_back(aligned_lft_shape[idx]);
      simplified_rht_shape_.emplace_back(aligned_rht_shape[idx]);
      simplified_out_shape_.emplace_back(out_shape[idx]);
      merged_shape = 1;
    } else {
      merged_shape *= out_shape[idx];
    }
  }
  if (merged_shape > 1) {
    simplified_lft_shape_.emplace_back(merged_shape);
    simplified_rht_shape_.emplace_back(merged_shape);
    simplified_out_shape_.emplace_back(merged_shape);
  }
}
bool BroadcastOptGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto iter = kBroadcastOpMap.find(kernel_name_);
  if (iter != kBroadcastOpMap.end()) {
    op_type_ = iter->second;
  } else {
    MS_LOG(ERROR) << "For BroadcastOptGpuKernelMod, it does not support this op: " << kernel_name_;
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = supported_type_map_.find(kernel_name_)->second[index].second;
  return true;
}

int BroadcastOptGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs,
                                     const std::map<uint32_t, tensor::TensorPtr> &) {
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto lft_shape = inputs[kIndex0]->GetShapeVector();
  auto rht_shape = inputs[kIndex1]->GetShapeVector();
  auto out_shape = outputs[kIndex0]->GetShapeVector();
  if (lft_shape.size() == 0) {
    lft_shape.emplace_back(1);
  }
  if (rht_shape.size() == 0) {
    rht_shape.emplace_back(1);
  }
  if (out_shape.size() == 0) {
    out_shape.emplace_back(1);
  }
  is_null_input_ = CHECK_SHAPE_NULL(lft_shape, kernel_name_, "input_0") ||
                   CHECK_SHAPE_NULL(rht_shape, kernel_name_, "input_1") ||
                   CHECK_SHAPE_NULL(out_shape, kernel_name_, "output_0");
  if (is_null_input_) {
    return KRET_OK;
  }
  BroadcastAndSimplifyShape(lft_shape, rht_shape, out_shape);
  auto input0_num = SizeOf(simplified_lft_shape_);
  auto input1_num = SizeOf(simplified_rht_shape_);
  output_num_ = SizeOf(simplified_out_shape_);
  if (input0_num == 1 && input1_num > 1) {
    broadcast_type_ = BroadcastType::left_scalar;
  } else if (input0_num > 1 && input1_num == 1) {
    broadcast_type_ = BroadcastType::right_scalar;
  } else if (common::AnfAlgo::IsTensorBroadcast(lft_shape, rht_shape)) {
    broadcast_type_ = BroadcastType::broadcast;
  } else {
    broadcast_type_ = BroadcastType::element_wise;
  }
  return KRET_OK;
}

template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
bool BroadcastOptGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &outputs) {
  auto lhs = GetDeviceAddress<IN0>(inputs, kIndex0);
  auto rhs = GetDeviceAddress<IN1>(inputs, kIndex1);
  auto out = GetDeviceAddress<OUT>(outputs, kIndex0);
  BinaryOpWithBroadcastCudaFunc<op, IN0, IN1, OUT>(broadcast_type_, output_num_, simplified_lft_shape_,
                                                   simplified_rht_shape_, simplified_out_shape_, lhs, rhs, out,
                                                   device_id_, cuda_stream_);
  return true;
}

std::vector<KernelAttr> BroadcastOptGpuKernelMod::GetOpSupport() {
  auto iter = supported_type_map_.find(kernel_name_);
  std::vector<KernelAttr> support_list;
  if (iter != supported_type_map_.end()) {
    (void)std::transform(
      iter->second.begin(), iter->second.end(), std::back_inserter(support_list),
      [](const std::pair<KernelAttr, BroadcastOptGpuKernelMod::BroadCastFunc> &item) { return item.first; });
  }
  return support_list;
}

#define MS_REG_BROADCAST_OP_SAME_BASE_TYPE(op_type)                                                                    \
  {KernelAttr().AddInputAttr(kNumberTypeBool).AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeBool),            \
   &BroadcastOptGpuKernelMod::LaunchKernel<op_type, bool, bool, bool>},                                                \
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),       \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint8_t, uint8_t, uint8_t>},                                     \
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),    \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint16_t, uint16_t, uint16_t>},                                  \
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),    \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint32_t, uint32_t, uint32_t>},                                  \
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),    \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint64_t, uint64_t, uint64_t>},                                  \
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),          \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int8_t, int8_t, int8_t>},                                        \
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),       \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int16_t, int16_t, int16_t>},                                     \
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),       \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int, int, int>},                                                 \
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),       \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int64_t, int64_t, int64_t>},                                     \
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16), \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, half, half, half>},                                              \
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32), \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, float, float, float>},                                           \
  {                                                                                                                    \
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),  \
      &BroadcastOptGpuKernelMod::LaunchKernel<op_type, double, double, double>                                         \
  }

#define MS_REG_BROADCAST_OP_COMPLEX_TYPE(op_type)                                                           \
  {KernelAttr()                                                                                             \
     .AddInputAttr(kNumberTypeComplex64)                                                                    \
     .AddInputAttr(kNumberTypeComplex64)                                                                    \
     .AddOutputAttr(kNumberTypeComplex64),                                                                  \
   &BroadcastOptGpuKernelMod::LaunchKernel<op_type, Complex<float>, Complex<float>, Complex<float>>},       \
    {KernelAttr()                                                                                           \
       .AddInputAttr(kNumberTypeComplex128)                                                                 \
       .AddInputAttr(kNumberTypeComplex128)                                                                 \
       .AddOutputAttr(kNumberTypeComplex128),                                                               \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, Complex<double>, Complex<double>, Complex<double>>} { \
      KernelAttr()                                                                                          \
        .AddInputAttr(kNumberTypeComplex64)                                                                 \
        .AddInputAttr(kNumberTypeFloat32)                                                                   \
        .AddOutputAttr(kNumberTypeComplex64),                                                               \
      &BroadcastOptGpuKernelMod::LaunchKernel<op_type, Complex<float>, float, Complex<float>>},             \
    {KernelAttr()                                                                                           \
       .AddInputAttr(kNumberTypeComplex128)                                                                 \
       .AddInputAttr(kNumberTypeFloat64)                                                                    \
       .AddOutputAttr(kNumberTypeComplex128),                                                               \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, Complex<double>, double, Complex<double>>},           \
    {KernelAttr()                                                                                           \
       .AddInputAttr(kNumberTypeFloat32)                                                                    \
       .AddInputAttr(kNumberTypeComplex64)                                                                  \
       .AddOutputAttr(kNumberTypeComplex64),                                                                \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, float, Complex<float>, Complex<float>>},              \
  {                                                                                                         \
    KernelAttr()                                                                                            \
      .AddInputAttr(kNumberTypeFloat64)                                                                     \
      .AddInputAttr(kNumberTypeComplex128)                                                                  \
      .AddOutputAttr(kNumberTypeComplex128),                                                                \
      &BroadcastOptGpuKernelMod::LaunchKernel<op_type, double, Complex<double>, Complex<double>>            \
  }

#define MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(op_type)                                                              \
  {KernelAttr().AddInputAttr(kNumberTypeBool).AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeBool),         \
   &BroadcastOptGpuKernelMod::LaunchKernel<op_type, bool, bool, bool>},                                             \
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeBool),     \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint8_t, uint8_t, bool>},                                     \
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeBool),   \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint16_t, uint16_t, bool>},                                   \
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeBool),   \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint32_t, uint32_t, bool>},                                   \
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeBool),   \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, uint64_t, uint64_t, bool>},                                   \
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeBool),       \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int8_t, int8_t, bool>},                                       \
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeBool),     \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int16_t, int16_t, bool>},                                     \
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeBool),     \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int, int, bool>},                                             \
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeBool),     \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, int64_t, int64_t, bool>},                                     \
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool), \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, half, half, bool>},                                           \
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool), \
     &BroadcastOptGpuKernelMod::LaunchKernel<op_type, float, float, bool>},                                         \
  {                                                                                                                 \
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),  \
      &BroadcastOptGpuKernelMod::LaunchKernel<op_type, double, double, double>                                      \
  }

// now only for op named Complex
#define MS_REG_BROADCAST_OP_COMPLEX(op_type)                                                                           \
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeComplex64), \
   &BroadcastOptGpuKernelMod::LaunchKernel<op_type, float, float, Complex<float>>},                                    \
  {                                                                                                                    \
    KernelAttr()                                                                                                       \
      .AddInputAttr(kNumberTypeFloat64)                                                                                \
      .AddInputAttr(kNumberTypeFloat64)                                                                                \
      .AddOutputAttr(kNumberTypeComplex128),                                                                           \
      &BroadcastOptGpuKernelMod::LaunchKernel<op_type, double, double, Complex<double>>                                \
  }

std::map<std::string, std::vector<std::pair<KernelAttr, BroadcastOptGpuKernelMod::BroadCastFunc>>>
  BroadcastOptGpuKernelMod::supported_type_map_ = {
    {"Add",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kAdd), MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kAdd)}},
    {"Sub",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kSub), MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kSub)}},
    {"Mul",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kMul), MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kMul)}},
    {"Div",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kDiv), MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kDiv)}},
    {"Pow",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kPower),
      MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kPower)}},
    {"Xdivy",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kXdivy),
      MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kXdivy)}},
    {"Xlogy",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kXlogy),
      MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kXlogy)}},
    {"RealDiv",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kRealDiv),
      MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kRealDiv)}},
    {"MulNoNan",
     {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kMulNoNan),
      MS_REG_BROADCAST_OP_COMPLEX_TYPE(BinaryOpType::kMulNoNan)}},
    {"Atan2", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kAtan2)}},
    {"AbsGrad", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kAbsGrad)}},
    {"BitwiseAnd", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kBitwiseAnd)}},
    {"BitwiseOr", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kBitwiseOr)}},
    {"BitwiseXor", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kBitwiseXor)}},
    {"DivNoNan", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kDivNoNan)}},
    {"FloorMod", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kFloorMod)}},
    {"FloorDiv", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kFloorDiv)}},
    {"Mod", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kMod)}},
    {"Minimum", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kMinimum)}},
    {"Maximum", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kMaximum)}},
    {"TruncateDiv", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kTruncateDiv)}},
    {"TruncateMod", {MS_REG_BROADCAST_OP_SAME_BASE_TYPE(BinaryOpType::kTruncateMod)}},
    {"Complex", {MS_REG_BROADCAST_OP_COMPLEX(BinaryOpType::kComplex)}},
    {"Greater", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kGreater)}},
    {"Less", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kLess)}},
    {"Equal", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kEqual)}},
    {"GreaterEqual", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kGreaterEqual)}},
    {"LessEqual", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kLessEqual)}},
    {"NotEqual", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kNotEqual)}},
    {"LogicalAnd", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kLogicalAnd)}},
    {"LogicalOr", {MS_REG_BROADCAST_OP_COMPARE_BASE_TYPE(BinaryOpType::kLogicalOr)}},
};

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Add,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Add"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Div,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Div"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Mul,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Mul"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Sub,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Sub"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Atan2,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Atan2"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, AbsGrad,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("AbsGrad"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, BitwiseAnd,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("BitwiseAnd"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, BitwiseOr,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("BitwiseOr"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, BitwiseXor,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("BitwiseXor"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, DivNoNan,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("DivNoNan"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, FloorMod,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("FloorMod"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, FloorDiv,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("FloorDiv"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, MulNoNan,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("MulNoNan"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Mod,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Mod"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Minimum,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Minimum"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Maximum,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Maximum"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Pow,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Pow"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, RealDiv,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("RealDiv"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, TruncateDiv,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("TruncateDiv"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, TruncateMod,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("TruncateMod"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Complex,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Complex"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Xdivy,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Xdivy"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Xlogy,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Xlogy"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Greater,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Greater"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Less,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Less"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, Equal,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("Equal"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, GreaterEqual,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("GreaterEqual"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, LessEqual,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("LessEqual"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, NotEqual,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("NotEqual"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, LogicalAnd,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("LogicalAnd"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, LogicalOr,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("LogicalOr"); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, SquaredDifference,
                                 []() { return std::make_shared<BroadcastOptGpuKernelMod>("SquaredDifference"); });
}  // namespace kernel
}  // namespace mindspore
