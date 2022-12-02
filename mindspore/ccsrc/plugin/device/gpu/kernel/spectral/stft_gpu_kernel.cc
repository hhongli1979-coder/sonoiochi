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

#include "plugin/device/gpu/kernel/spectral/stft_gpu_kernel.h"

#include "plugin/device/gpu/hal/device/gpu_device_address.h"
#include "mindspore/core/ops/stft.h"

namespace mindspore {
namespace kernel {
namespace {
const size_t kSTFTInputsNum = 2;
const size_t kSTFTOutputsNum = 1;
const int64_t kSTFTInputMaxDim = 2;
const int64_t kSTFTInputMinDim = 1;
const int64_t kSTFTNum0 = 0;
const int64_t kSTFTNum1 = 1;
const int64_t kSTFTNum2 = 2;
}  // namespace

bool STFTGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                            const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();

  batch_rank_ = base_operator->get_batch_rank();

  auto kernel_ptr = std::dynamic_pointer_cast<ops::STFT>(base_operator);
  n_fft_ = kernel_ptr->get_n_fft();
  hop_length_ = kernel_ptr->get_hop_length();
  win_length_ = kernel_ptr->get_win_length();
  if (win_length_ < n_fft_) {
    pad_window_ = true;
  }
  normalized_ = kernel_ptr->get_normalized();
  if (normalized_) {
    norm_coe_.real(static_cast<double>(1.0 / std::sqrt(n_fft_)));
  } else {
    norm_coe_.real(1.0);
  }
  onesided_ = kernel_ptr->get_onesided();
  if (onesided_) {
    fft_length_ = n_fft_ / kSTFTNum2 + kSTFTNum1;
  } else {
    fft_length_ = n_fft_;
  }

  window_type_ = inputs[kIndex1]->GetDtype();

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;

  return true;
}

int STFTGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs,
                             const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != 0) {
    return ret;
  }

  signal_shape_ = inputs[kIndex0]->GetShapeVector();
  // input shape (vmap_B, [batches], input_len)
  // window shape (vmap_B, win_length)
  // output shape (vmap_B, [batches], fft_length_, n_frames, [2])
  // get vmap batch size
  for (int64_t index = 0; index < batch_rank_; index++) {
    vmap_batches_ *= signal_shape_[index];
  }
  int64_t signal_shape_size = static_cast<int64_t>(signal_shape_.size());
  // check input is 1D or 2D
  if (signal_shape_size - batch_rank_ == kSTFTInputMinDim) {
    has_batches_ = false;
    batches_ = kSTFTNum1;
    signal_len_ = signal_shape_[batch_rank_];
  } else if (signal_shape_size - batch_rank_ == kSTFTInputMaxDim) {
    has_batches_ = true;
    batches_ = signal_shape_[batch_rank_];
    signal_len_ = signal_shape_[batch_rank_ + kIndex1];
  } else {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of input should be in ["
                  << kSTFTInputMinDim + batch_rank_ << ", " << kSTFTInputMaxDim + batch_rank_ << "], but got "
                  << signal_shape_size << ".";
    return KRET_RESIZE_FAILED;
  }
  // for window padding
  switch (window_type_) {
    case kNumberTypeFloat32:
      (void)workspace_size_list_.emplace_back((sizeof(float) * n_fft_));
      break;
    case kNumberTypeFloat64:
      (void)workspace_size_list_.emplace_back((sizeof(double) * n_fft_));
      break;
    case kNumberTypeComplex64:
      (void)workspace_size_list_.emplace_back((sizeof(Complex64) * n_fft_));
      break;
    case kNumberTypeComplex128:
      (void)workspace_size_list_.emplace_back((sizeof(Complex128) * n_fft_));
      break;
    default:
      MS_LOG(ERROR) << "STFT kernel does not support " << TypeIdToString(window_type_);
      return KRET_RESIZE_FAILED;
  }

  n_frames_ = 1 + (signal_len_ - n_fft_) / hop_length_;
  window_left_ = pad_window_ ? (n_fft_ - win_length_) / kSTFTNum2 : 0;

  // for calculate index
  parallel_num_ = static_cast<size_t>(batches_ * fft_length_);
  return KRET_OK;
}

template <typename T, typename S, typename R>
bool STFTGpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                    const std::vector<AddressPtr> &workspace,
                                    const std::vector<kernel::AddressPtr> &outputs, void *stream_ptr) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSTFTInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSTFTOutputsNum, kernel_name_);
  const auto *signal = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  const auto *window = reinterpret_cast<S *>(inputs[kIndex1]->addr);
  auto *window_paded = reinterpret_cast<S *>(workspace[kIndex0]->addr);
  auto *output = reinterpret_cast<R *>(outputs[kIndex0]->addr);

  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);

  for (int64_t vmap_b = 0; vmap_b < vmap_batches_; vmap_b++) {
    // padding
    memset(static_cast<void *>(window_paded), 0, workspace[kIndex0]->size);
    for (int64_t index = 0; index < win_length_; ++index) {
      window_paded[window_left_ + index] = window[index];
    }
    // FFT
    STFT_(signal, window_paded, output, signal_len_, n_fft_, fft_length_, n_frames_, hop_length_, norm_coe_,
          parallel_num_, device_id_, cuda_stream_);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaGetLastError(), "STFT kernel failed.");

    signal += batches_ * signal_len_;
    window += win_length_;
    output += batches_ * fft_length_ * n_frames_;
  }

  return true;
}

#define STFT_GPU_REG(MS_T, MS_S, MS_R, T, S, R) \
  KernelAttr().AddInputAttr(MS_T).AddInputAttr(MS_S).AddOutputAttr(MS_R), &STFTGpuKernelMod::LaunchKernel<T, S, R>

std::vector<std::pair<KernelAttr, STFTGpuKernelMod::STFTLaunchFunc>> STFTGpuKernelMod::func_list_ = {
  {STFT_GPU_REG(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeComplex64, float, float, Complex64)},
  {STFT_GPU_REG(kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeComplex128, float, double, Complex128)},
  {STFT_GPU_REG(kNumberTypeFloat32, kNumberTypeComplex64, kNumberTypeComplex64, float, Complex64, Complex64)},
  {STFT_GPU_REG(kNumberTypeFloat32, kNumberTypeComplex128, kNumberTypeComplex128, float, Complex128, Complex128)},
  {STFT_GPU_REG(kNumberTypeFloat64, kNumberTypeFloat32, kNumberTypeComplex128, double, float, Complex128)},
  {STFT_GPU_REG(kNumberTypeFloat64, kNumberTypeFloat64, kNumberTypeComplex128, double, double, Complex128)},
  {STFT_GPU_REG(kNumberTypeFloat64, kNumberTypeComplex64, kNumberTypeComplex128, double, Complex64, Complex128)},
  {STFT_GPU_REG(kNumberTypeFloat64, kNumberTypeComplex128, kNumberTypeComplex128, double, Complex128, Complex128)},
  {STFT_GPU_REG(kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeComplex64, Complex64, float, Complex64)},
  {STFT_GPU_REG(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeComplex128, Complex64, double, Complex128)},
  {STFT_GPU_REG(kNumberTypeComplex64, kNumberTypeComplex64, kNumberTypeComplex64, Complex64, Complex64, Complex64)},
  {STFT_GPU_REG(kNumberTypeComplex64, kNumberTypeComplex128, kNumberTypeComplex128, Complex64, Complex128, Complex128)},
  {STFT_GPU_REG(kNumberTypeComplex128, kNumberTypeFloat32, kNumberTypeComplex128, Complex128, float, Complex128)},
  {STFT_GPU_REG(kNumberTypeComplex128, kNumberTypeFloat64, kNumberTypeComplex128, Complex128, double, Complex128)},
  {STFT_GPU_REG(kNumberTypeComplex128, kNumberTypeComplex64, kNumberTypeComplex128, Complex128, Complex64, Complex128)},
  {STFT_GPU_REG(kNumberTypeComplex128, kNumberTypeComplex128, kNumberTypeComplex128, Complex128, Complex128,
                Complex128)}};

std::vector<KernelAttr> STFTGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, STFTGpuKernelMod::STFTLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, STFT, STFTGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
