/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/math/elementwise_ops_gpu_kernel.h"
#include <memory>
#include <type_traits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
namespace mindspore {
namespace kernel {
template <typename T>
using Complex = mindspore::utils::Complex<T>;

#define ADD_UNARY_SAME_TYPE(Op, NUMBER_TYPE, TYPE)                   \
  KernelAttr().AddInputAttr(NUMBER_TYPE).AddOutputAttr(NUMBER_TYPE), \
    &ElementwiseOpsGpuKernel::UnaryLaunchKernel<Op, TYPE, TYPE>

#define ADD_BINARY_SAME_TYPE(Op, NUMBER_TYPE, TYPE)                                            \
  KernelAttr().AddInputAttr(NUMBER_TYPE).AddInputAttr(NUMBER_TYPE).AddOutputAttr(NUMBER_TYPE), \
    &ElementwiseOpsGpuKernel::BinaryLaunchKernel<Op, TYPE, TYPE, TYPE>

#define ADD_UNARY_DIFF_TYPE(Op, INP_NUM_TYPE, OUT_NUM_TYPE, INP_TYPE, OUT_TYPE) \
  {                                                                             \
    KernelAttr().AddInputAttr(INP_NUM_TYPE).AddOutputAttr(OUT_NUM_TYPE),        \
      &ElementwiseOpsGpuKernel::UnaryLaunchKernel<Op, INP_TYPE, OUT_TYPE>       \
  }

#define REGISTER_UNARY_FLOAT_TYPE(Op)                                                                          \
  {ADD_UNARY_SAME_TYPE(Op, kNumberTypeFloat16, half)}, {ADD_UNARY_SAME_TYPE(Op, kNumberTypeFloat32, float)}, { \
    ADD_UNARY_SAME_TYPE(Op, kNumberTypeFloat64, double)                                                        \
  }

#define REGISTER_UNARY_ALL_INT_TYPE(Op)                                                                               \
  {ADD_UNARY_SAME_TYPE(Op, kNumberTypeBool, bool)}, {ADD_UNARY_SAME_TYPE(Op, kNumberTypeInt8, int8_t)},               \
    {ADD_UNARY_SAME_TYPE(Op, kNumberTypeInt16, int16_t)}, {ADD_UNARY_SAME_TYPE(Op, kNumberTypeInt32, int32_t)},       \
    {ADD_UNARY_SAME_TYPE(Op, kNumberTypeInt64, int64_t)}, {ADD_UNARY_SAME_TYPE(Op, kNumberTypeUInt8, uint8_t)},       \
    {ADD_UNARY_SAME_TYPE(Op, kNumberTypeUInt16, uint16_t)}, {ADD_UNARY_SAME_TYPE(Op, kNumberTypeUInt32, uint32_t)}, { \
    ADD_UNARY_SAME_TYPE(Op, kNumberTypeUInt64, uint64_t)                                                              \
  }

#define REGISTER_UNARY_COMPLEX_TYPE(Op)                              \
  {ADD_UNARY_SAME_TYPE(Op, kNumberTypeComplex64, Complex<float>)}, { \
    ADD_UNARY_SAME_TYPE(Op, kNumberTypeComplex128, Complex<double>)  \
  }

#define ADD_BINARY_SAME_TYPE(Op, NUMBER_TYPE, TYPE)                                            \
  KernelAttr().AddInputAttr(NUMBER_TYPE).AddInputAttr(NUMBER_TYPE).AddOutputAttr(NUMBER_TYPE), \
    &ElementwiseOpsGpuKernel::BinaryLaunchKernel<Op, TYPE, TYPE, TYPE>

#define REGISTER_BINARY_FLOAT_TYPE(Op)                                                                           \
  {ADD_BINARY_SAME_TYPE(Op, kNumberTypeFloat16, half)}, {ADD_BINARY_SAME_TYPE(Op, kNumberTypeFloat32, float)}, { \
    ADD_BINARY_SAME_TYPE(Op, kNumberTypeFloat64, double)                                                         \
  }

#define REGISTER_BINARY_COMPLEX_TYPE(Op)                              \
  {ADD_BINARY_SAME_TYPE(Op, kNumberTypeComplex64, Complex<float>)}, { \
    ADD_BINARY_SAME_TYPE(Op, kNumberTypeComplex128, Complex<double>)  \
  }

#define REGISTER_BINARY_ALL_INT_TYPE(Op)                                                                              \
  {ADD_BINARY_SAME_TYPE(Op, kNumberTypeBool, bool)}, {ADD_BINARY_SAME_TYPE(Op, kNumberTypeInt8, int8_t)},             \
    {ADD_BINARY_SAME_TYPE(Op, kNumberTypeInt16, int16_t)}, {ADD_BINARY_SAME_TYPE(Op, kNumberTypeInt32, int32_t)},     \
    {ADD_BINARY_SAME_TYPE(Op, kNumberTypeInt64, int64_t)}, {ADD_BINARY_SAME_TYPE(Op, kNumberTypeUInt8, uint8_t)},     \
    {ADD_BINARY_SAME_TYPE(Op, kNumberTypeUInt16, uint16_t)}, {ADD_BINARY_SAME_TYPE(Op, kNumberTypeUInt32, uint32_t)}, \
  {                                                                                                                   \
    ADD_BINARY_SAME_TYPE(Op, kNumberTypeUInt64, uint64_t)                                                             \
  }

std::map<std::string, std::vector<std::pair<KernelAttr, ElementwiseOpsGpuKernel::OpsFunc>>>
  ElementwiseOpsGpuKernel::kernel_attr_map_ = {
    {"Sin", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSin), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kSin)}},
    {"Cos", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kCos), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kCos)}},
    {"Tan", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kTan), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kTan)}},
    {"Sinh",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSinh), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kSinh)}},
    {"Cosh",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kCosh), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kCosh)}},
    {"Tanh",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kTanh), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kTanh)}},
    {"Asin",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kAsin), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kAsin)}},
    {"ACos",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kAcos), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kAcos)}},
    {"Atan",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kAtan), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kAtan)}},
    {"Asinh",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kAsinh), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kAsinh)}},
    {"Acosh",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kAcosh), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kAcosh)}},
    {"Atanh",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kAtanh), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kAtanh)}},
    {"SiLU",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSiLU), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kSiLU)}},
    {"Erfinv", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kErfinv)}},
    {"Erf", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kErf)}},
    {"Erfc", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kErfc)}},
    {"Abs",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kAbs), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kAbs),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kAbs)}},
    {"Sqrt",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kSqrt), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSqrt),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kSqrt)}},
    {"Invert", {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kInvert)}},
    {"Rsqrt",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kRsqrt), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kRsqrt)}},
    {"Sign",
     {{ADD_UNARY_SAME_TYPE(ElementwiseOpType::kSign, kNumberTypeInt32, int32_t)},
      {ADD_UNARY_SAME_TYPE(ElementwiseOpType::kSign, kNumberTypeInt64, int64_t)},
      REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSign),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kSign)}},
    {"Square",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kSquare), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSquare),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kSquare)}},
    {"Exp",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kExp), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kExp),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kExp)}},
    {"Sigmoid",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSigmoid),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kSigmoid)}},
    {"ReLU",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kReLU), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kReLU)}},
    {"Log", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kLog), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kLog)}},
    {"Log1p",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kLog1p), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kLog1p)}},
    {"Neg",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kNeg), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kNeg),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kNeg)}},
    {"Reciprocal",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kReciprocal),
      REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kReciprocal),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kReciprocal)}},
    {"Inv",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kReciprocal),
      REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kReciprocal),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kReciprocal)}},
    {"Expm1",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kExpm1), REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kExpm1)}},
    {"Mish", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kMish)}},
    {"Softsign", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kSoftsign)}},
    {"Trunc",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kTrunc), REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kTrunc)}},
    {"Floor", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kFloor)}},
    {"Ceil", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kCeil)}},
    {"Round",
     {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kRound),
      {ADD_UNARY_SAME_TYPE(ElementwiseOpType::kRound, kNumberTypeInt32, int32_t)},
      {ADD_UNARY_SAME_TYPE(ElementwiseOpType::kRound, kNumberTypeInt64, int64_t)}}},
    {"OnesLike",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kOnesLike),
      REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kOnesLike),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kOnesLike)}},
    {"Rint", {REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kRint)}},
    {"LogicalNot", {{ADD_UNARY_SAME_TYPE(ElementwiseOpType::kLogicalNot, kNumberTypeBool, bool)}}},
    {"Conj",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kConj), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kConj),
      REGISTER_UNARY_COMPLEX_TYPE(ElementwiseOpType::kConj)}},
    {"Imag",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kImag), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kImag),
      ADD_UNARY_DIFF_TYPE(ElementwiseOpType::kImag, kNumberTypeComplex64, kNumberTypeFloat32, Complex<float>, float),
      ADD_UNARY_DIFF_TYPE(ElementwiseOpType::kImag, kNumberTypeComplex128, kNumberTypeFloat64, Complex<double>,
                          double)}},
    {"Real",
     {REGISTER_UNARY_ALL_INT_TYPE(ElementwiseOpType::kReal), REGISTER_UNARY_FLOAT_TYPE(ElementwiseOpType::kReal),
      ADD_UNARY_DIFF_TYPE(ElementwiseOpType::kReal, kNumberTypeComplex64, kNumberTypeFloat32, Complex<float>, float),
      ADD_UNARY_DIFF_TYPE(ElementwiseOpType::kReal, kNumberTypeComplex128, kNumberTypeFloat64, Complex<double>,
                          double)}},
    {"ComplexAbs",
     {ADD_UNARY_DIFF_TYPE(ElementwiseOpType::kComplexAbs, kNumberTypeComplex64, kNumberTypeFloat32, Complex<float>,
                          float),
      ADD_UNARY_DIFF_TYPE(ElementwiseOpType::kComplexAbs, kNumberTypeComplex128, kNumberTypeFloat64, Complex<double>,
                          double)}},
    {"AsinGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kAsinGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kAsinGrad)}},
    {"ACosGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kACosGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kACosGrad)}},
    {"AtanGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kAtanGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kAtanGrad)}},
    {"AsinhGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kAsinhGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kAsinhGrad)}},
    {"AcoshGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kAcoshGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kAcoshGrad)}},
    {"TanhGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kTanhGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kTanhGrad)}},
    {"SqrtGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kSqrtGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kSqrtGrad)}},
    {"RsqrtGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kRsqrtGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kRsqrtGrad)}},
    {"ReciprocalGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kReciprocalGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kReciprocalGrad)}},
    {"InvGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kReciprocalGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kReciprocalGrad)}},  // same as kReciprocalGrad
    {"Zeta",
     {{ADD_BINARY_SAME_TYPE(ElementwiseOpType::kZeta, kNumberTypeFloat32, float)},
      {ADD_BINARY_SAME_TYPE(ElementwiseOpType::kZeta, kNumberTypeFloat64, double)}}},
    {"SigmoidGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kSigmoidGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kSigmoidGrad)}},
    {"SiLUGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kSiLUGrad),
      REGISTER_BINARY_COMPLEX_TYPE(ElementwiseOpType::kSiLUGrad)}},
    {"ReLUGrad",
     {REGISTER_BINARY_FLOAT_TYPE(ElementwiseOpType::kReLUGrad),
      REGISTER_BINARY_ALL_INT_TYPE(ElementwiseOpType::kReLUGrad)}},
};
bool ElementwiseOpsGpuKernel::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  kernel_name_ = base_operator->name();
  auto iter = kernel_attr_map_.find(kernel_name_);
  if (iter == kernel_attr_map_.end()) {
    MS_LOG(ERROR) << "For 'elementwise op', the kernel name must be in "
                  << kernel::Map2Str<std::map, std::vector<std::pair<KernelAttr, ElementwiseOpsGpuKernel::OpsFunc>>>(
                       kernel_attr_map_)
                  << ", but got " << kernel_name_;
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = iter->second[index].second;
  return true;
}

int ElementwiseOpsGpuKernel::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &) {
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  ele_num_ = SizeOf(inputs.at(kIndex0)->GetShapeVector());
  is_null_input_ = (ele_num_ == 0);
  if (is_null_input_) {
    return KRET_OK;
  }
  return KRET_OK;
}

std::vector<KernelAttr> ElementwiseOpsGpuKernel::GetOpSupport() {
  auto iter = kernel_attr_map_.find(kernel_name_);
  if (iter == kernel_attr_map_.end()) {
    MS_LOG(ERROR) << "For 'elementwise op', the kernel name must be in "
                  << kernel::Map2Str<std::map, std::vector<std::pair<KernelAttr, ElementwiseOpsGpuKernel::OpsFunc>>>(
                       kernel_attr_map_)
                  << ", but got " << kernel_name_;
    return std::vector<KernelAttr>{};
  }
  std::vector<KernelAttr> support_list;
  (void)std::transform(iter->second.begin(), iter->second.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, OpsFunc> &item) { return item.first; });
  return support_list;
}
template <ElementwiseOpType Op, typename Inp_t, typename Out_t>
bool ElementwiseOpsGpuKernel::UnaryLaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                const std::vector<kernel::AddressPtr> &outputs) {
  auto input_ptr = reinterpret_cast<Inp_t *>(inputs.at(kIndex0)->addr);
  auto output_ptr = reinterpret_cast<Out_t *>(outputs.at(kIndex0)->addr);
  auto ret = ElementwiseOpsUnaryCudaFunc<Op, Inp_t, Out_t>(ele_num_, input_ptr, output_ptr,
                                                           reinterpret_cast<cudaStream_t>(cuda_stream_));
  CHECK_CUDA_STATUS(ret, kernel_name_);
  return true;
}
template <ElementwiseOpType Op, typename In0_t, typename In1_t, typename Out_t>
bool ElementwiseOpsGpuKernel::BinaryLaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                 const std::vector<kernel::AddressPtr> &outputs) {
  auto in0_ptr = reinterpret_cast<In0_t *>(inputs.at(kIndex0)->addr);
  auto in1_ptr = reinterpret_cast<In1_t *>(inputs.at(kIndex1)->addr);
  auto out_ptr = reinterpret_cast<Out_t *>(outputs.at(kIndex0)->addr);
  auto ret = ElementwiseOpsBinaryCudaFunc<Op, In0_t, In1_t, Out_t>(ele_num_, in0_ptr, in1_ptr, out_ptr,
                                                                   reinterpret_cast<cudaStream_t>(cuda_stream_));
  CHECK_CUDA_STATUS(ret, kernel_name_);
  return true;
}
#define MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(kernel)   \
  MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, kernel, \
                                   []() { return std::make_shared<ElementwiseOpsGpuKernel>(#kernel); });

MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Sin);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Cos);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Tan);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Sinh);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Cosh);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Tanh);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Asin);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(ACos);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Atan);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Asinh);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Acosh);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Atanh);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Erfinv);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Erf);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Erfc);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Abs);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Sqrt);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Inv);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Invert);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Rsqrt);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Sign);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Square);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Exp);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Sigmoid);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(ReLU);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Log);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Log1p);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Neg);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Reciprocal);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Expm1);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Mish);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Softsign);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Trunc);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Floor);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Ceil);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Round);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(OnesLike);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Rint);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(LogicalNot);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Conj);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(SiLU);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Imag);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Real);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(ComplexAbs);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(AsinGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(ACosGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(AtanGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(AsinhGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(AcoshGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(TanhGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(SqrtGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(RsqrtGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(ReciprocalGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(InvGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(Zeta);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(SigmoidGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(SiLUGrad);
MS_ELEMENTWISE_KERNEL_FACTORY_REG_BY_CREATOR(ReLUGrad);
}  // namespace kernel
}  // namespace mindspore
