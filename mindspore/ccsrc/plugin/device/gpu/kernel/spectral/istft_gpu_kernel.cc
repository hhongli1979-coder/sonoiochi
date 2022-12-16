/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/spectral/istft_gpu_kernel.h"
#include "mindspore/core/ops/istft.h"

namespace mindspore {
namespace kernel {
namespace {
const int64_t kISTFTInputNum = 2;
const int64_t kISTFTOutputNum = 1;
const int64_t kISTFTWorkSpaceNum = 4;
}  // namespace
bool ISTFTGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  auto kernel_ptr = std::dynamic_pointer_cast<ops::ISTFT>(base_operator);
  MS_EXCEPTION_IF_NULL(kernel_ptr);
  n_fft_ = kernel_ptr->get_n_fft();
  hop_length_ = kernel_ptr->get_hop_length();
  win_length_ = kernel_ptr->get_win_length();
  center_ = kernel_ptr->get_center();
  normalized_ = kernel_ptr->get_normalized();
  onesided_ = kernel_ptr->get_onesided();
  if (normalized_) {
    norm_coe_.real(static_cast<double>(std::sqrt(n_fft_)));
  } else {
    norm_coe_.real(1.0);
  }
  unit_size_ = sizeof(Complex128);
  // external dim for envelop computation
  envelop_dim_ = (n_fft_ + hop_length_ - 1) / hop_length_;

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;

  return true;
}

int ISTFTGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs,
                              const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }

  x_shape_ = inputs.at(kIndex0)->GetShapeVector();
  window_shape_ = inputs.at(kIndex1)->GetShapeVector();
  y_shape_ = outputs.at(kIndex0)->GetShapeVector();

  const int64_t x_rank = SizeToLong(x_shape_.size());
  batches_ = x_rank == 3 ? x_shape_[0] : 1;
  fft_size_ = x_shape_[x_rank - 2];
  n_frames_ = x_shape_[x_rank - 1];

  out_signal_len_ = y_shape_[y_shape_.size() - 1];
  expected_out_signal_len_ = (n_frames_ - 1) * hop_length_ + n_fft_;

  // apply space for full stft matrix which is recontructed from input matrix
  workspace_size_list_.emplace_back(batches_ * n_fft_ * n_frames_ * unit_size_);
  // apply space for y_envelop
  workspace_size_list_.emplace_back(batches_ * expected_out_signal_len_ * envelop_dim_ * unit_size_);
  // apply space for window_temp which should be padded if win_length < n_fft
  workspace_size_list_.emplace_back(n_fft_ * unit_size_);
  // apply space for window_envelop
  workspace_size_list_.emplace_back(expected_out_signal_len_ * envelop_dim_ * unit_size_);
  return KRET_OK;
}

template <typename X_T, typename W_T, typename Y_T>
bool ISTFTGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  CHECK_KERNEL_INPUTS_NUM(SizeToLong(inputs.size()), kISTFTInputNum, kernel_name_);
  CHECK_KERNEL_WORKSPACE_SIZE(SizeToLong(workspace.size()), kISTFTWorkSpaceNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(SizeToLong(outputs.size()), kISTFTOutputNum, kernel_name_);

  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);

  auto x = GetDeviceAddress<X_T>(inputs, kIndex0);
  auto window = GetDeviceAddress<W_T>(inputs, kIndex1);
  auto y = GetDeviceAddress<Y_T>(outputs, kIndex0);
  auto full_x = GetDeviceAddress<Complex128>(workspace, kIndex0);
  auto y_envelop = GetDeviceAddress<Complex128>(workspace, kIndex1);
  auto window_temp = GetDeviceAddress<Complex128>(workspace, kIndex2);
  auto window_envelop = GetDeviceAddress<Complex128>(workspace, kIndex3);

  const int64_t output_size = SizeToLong(SizeOf(y_shape_));

  CudaISTFT(output_size, x, window, y, full_x, y_envelop, window_temp, window_envelop, norm_coe_, onesided_, center_,
            n_fft_, hop_length_, win_length_, fft_size_, n_frames_, expected_out_signal_len_, out_signal_len_,
            batches_, envelop_dim_, device_id_, cuda_stream_);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaGetLastError(), "ISTFT kernel failed.");

  return true;
}

#define ISTFI_GPU_REG(MX_T, MW_T, MY_T, X_T, W_T, Y_T)                    \
  KernelAttr().AddInputAttr(MX_T).AddInputAttr(MW_T).AddOutputAttr(MY_T), \
    &ISTFTGpuKernelMod::LaunchKernel<X_T, W_T, Y_T>

std::vector<std::pair<KernelAttr, ISTFTGpuKernelMod::ISTFTLaunchFunc>> ISTFTGpuKernelMod::func_list_ = {
  // return_complex = True
  {ISTFI_GPU_REG(kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeComplex64, Complex64, float, Complex64)},
  {ISTFI_GPU_REG(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeComplex128, Complex64, double, Complex128)},
  {ISTFI_GPU_REG(kNumberTypeComplex64, kNumberTypeComplex64, kNumberTypeComplex64, Complex64, Complex64, Complex64)},
  {ISTFI_GPU_REG(kNumberTypeComplex64, kNumberTypeComplex128, kNumberTypeComplex128, Complex64, Complex128,
                 Complex128)},
  {ISTFI_GPU_REG(kNumberTypeComplex128, kNumberTypeFloat32, kNumberTypeComplex128, Complex128, float, Complex128)},
  {ISTFI_GPU_REG(kNumberTypeComplex128, kNumberTypeFloat64, kNumberTypeComplex128, Complex128, double, Complex128)},
  {ISTFI_GPU_REG(kNumberTypeComplex128, kNumberTypeComplex64, kNumberTypeComplex128, Complex128, Complex64,
                 Complex128)},
  {ISTFI_GPU_REG(kNumberTypeComplex128, kNumberTypeComplex128, kNumberTypeComplex128, Complex128, Complex128,
                 Complex128)},
  // return_complex = False
  {ISTFI_GPU_REG(kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeFloat32, Complex64, float, float)},
  {ISTFI_GPU_REG(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeFloat64, Complex64, double, double)},
  {ISTFI_GPU_REG(kNumberTypeComplex128, kNumberTypeFloat32, kNumberTypeFloat64, Complex128, float, double)},
  {ISTFI_GPU_REG(kNumberTypeComplex128, kNumberTypeFloat64, kNumberTypeFloat64, Complex128, double, double)}};

std::vector<KernelAttr> ISTFTGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, ISTFTGpuKernelMod::ISTFTLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, ISTFT, ISTFTGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
