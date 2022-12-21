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

#include "plugin/device/cpu/kernel/istft_cpu_kernel.h"
#include <mutex>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "mindspore/core/ops/istft.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
const size_t kISTFTInputNum = 2;
const size_t kISTFTOutputNum = 1;
const size_t kISTFTWorkSpaceNum = 4;
const double KISTFTPI = 3.14159265358979323846;

template <typename T>
void ISTFTC2Y(T *y, const size_t &idx, const complex128 &res) {
  y[idx] = static_cast<T>(res.real());
}

template <>
void ISTFTC2Y(complex64 *y, const size_t &idx, const complex128 &res) {
  y[idx].real(static_cast<float>(res.real()));
  y[idx].imag(static_cast<float>(res.imag()));
}

template <>
void ISTFTC2Y(complex128 *y, const size_t &idx, const complex128 &res) {
  y[idx].real(res.real());
  y[idx].imag(res.imag());
}
}  // namespace

bool ISTFTCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  auto kernel_ptr = std::dynamic_pointer_cast<ops::ISTFT>(base_operator);
  MS_EXCEPTION_IF_NULL(kernel_ptr);
  n_fft_ = LongToSize(kernel_ptr->get_n_fft());
  hop_length_ = LongToSize(kernel_ptr->get_hop_length());
  win_length_ = LongToSize(kernel_ptr->get_win_length());
  center_ = kernel_ptr->get_center();
  normalized_ = kernel_ptr->get_normalized();
  onesided_ = kernel_ptr->get_onesided();
  if (normalized_) {
    norm_coe_.real(static_cast<double>(std::sqrt(n_fft_)));
  } else {
    norm_coe_.real(1.0);
  }
  unit_size_ = sizeof(complex128);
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

int ISTFTCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs,
                              const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }

  x_shape_ = inputs.at(kIndex0)->GetShapeVector();
  window_shape_ = inputs.at(kIndex1)->GetShapeVector();
  y_shape_ = outputs.at(kIndex0)->GetShapeVector();

  const size_t x_rank = x_shape_.size();
  batches_ = LongToSize(x_rank == 3 ? x_shape_[0] : 1);
  fft_size_ = LongToSize(x_shape_[x_rank - 2]);
  n_frames_ = LongToSize(x_shape_[x_rank - 1]);

  out_signal_len_ = LongToSize(y_shape_[y_shape_.size() - 1]);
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
bool ISTFTCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kISTFTInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kISTFTOutputNum, kernel_name_);
  CHECK_KERNEL_WORKSPACE_SIZE(workspace.size(), kISTFTWorkSpaceNum, kernel_name_);

  auto x = GetDeviceAddress<X_T>(inputs, kIndex0);
  auto window = GetDeviceAddress<W_T>(inputs, kIndex1);
  auto y = GetDeviceAddress<Y_T>(outputs, kIndex0);
  auto full_x = GetDeviceAddress<complex128>(workspace, kIndex0);
  auto y_envelop = GetDeviceAddress<complex128>(workspace, kIndex1);
  auto window_temp = GetDeviceAddress<complex128>(workspace, kIndex2);
  auto window_envelop = GetDeviceAddress<complex128>(workspace, kIndex3);

  // set y to zero
  memset(static_cast<void *>(y), 0, outputs[kIndex0]->size);
  // set y_envelop to zero
  memset(static_cast<void *>(y_envelop), 0, workspace[kIndex1]->size);
  // set window_temp and window_envelop to all zero
  memset(static_cast<void *>(window_temp), 0, workspace[kIndex2]->size);
  memset(static_cast<void *>(window_envelop), 0, workspace[kIndex3]->size);

  // padding window in both sides and compute it's square
  const size_t left = win_length_ != n_fft_ ? (n_fft_ - win_length_) / 2 : 0;
  auto task_padding_and_pow = [window_temp, window, left](const size_t start, const size_t end) {
    for (size_t i = start; i < end; ++i) {
      window_temp[i + left] = window[i];
      window_temp[i + left] = std::pow(window_temp[i + left], 2);
    }
  };
  ParallelLaunchAutoSearch(task_padding_and_pow, win_length_, this, &parallel_search_info_);

  auto task_envelop1 = [this, window_envelop, window_temp](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      const size_t row = i / this->n_frames_, col = i % this->n_frames_;
      const size_t target_row = col * this->hop_length_ + row;
      const size_t target_col = col - (target_row - this->n_fft_ + this->hop_length_) / this->hop_length_;
      window_envelop[target_row * this->envelop_dim_ + target_col] = window_temp[row];
    }
  };
  ParallelLaunchAutoSearch(task_envelop1, n_frames_ * n_fft_, this, &parallel_search_info_);

  auto task_envelop2 = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      size_t index_start = i * envelop_dim_;
      for (size_t j = 1; j < envelop_dim_; ++j) {
        window_envelop[index_start] += window_envelop[index_start + j];
      }
      window_envelop[index_start] += kISTFTLowestValue;
      MS_LOG(ERROR) << "\nwindow_envelop [" << std::to_string(i)
                    << "] : " << std::to_string(static_cast<int64_t>(window_envelop[index_start].real())) << "\n";
    }
  };
  ParallelLaunchAutoSearch(task_envelop2, expected_out_signal_len_, this, &parallel_search_info_);

  // compute DFT(-1)*STFT_MATRIX
  // get full_x
  const size_t full_x_inner_size = n_fft_ * n_frames_;
  const size_t x_inner_size = fft_size_ * n_frames_;
  const size_t y_envelop_inner_size = expected_out_signal_len_ * envelop_dim_;
  auto task_full_x = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      const size_t batch = i / full_x_inner_size, id = i % full_x_inner_size;
      const size_t row = id / n_frames_, col = id % n_frames_;
      if (onesided_ && row >= fft_size_) {
        size_t real_row = n_fft_ - row;
        full_x[i] = std::conj(x[batch * x_inner_size + real_row * n_frames_ + col]);
      } else {
        full_x[i] = x[batch * x_inner_size + row * n_frames_ + col];
      }
    }
  };
  ParallelLaunchAutoSearch(task_full_x, batches_ * full_x_inner_size, this, &parallel_search_info_);

  // reverse stft
  const complex128 complex_n_fft{static_cast<double>(n_fft_)};
  auto task_reverse_stft = [&](size_t start, size_t end) {
    for (size_t idx = start; idx < end; ++idx) {
      const size_t batch = idx / full_x_inner_size, id = idx % full_x_inner_size;
      const size_t i = id / n_frames_, j = id % n_frames_;
      const size_t pos0 = batch * full_x_inner_size;
      complex128 tmp = kISTFTComplexZero;
      for (size_t k = 0; k < n_fft_; ++k) {
        tmp += full_x[pos0 + k * n_frames_ + j] * (exp(kISTFTI * (2 * KISTFTPI * i * k / n_fft_)) / complex_n_fft);
      }
      tmp *= norm_coe_ * window_temp[i];
      size_t row = j * hop_length_ + i;
      size_t col = j - (row - n_fft_ + hop_length_) / hop_length_;
      y_envelop[batch * y_envelop_inner_size + row * envelop_dim_ + col] = tmp;
    }
  };
  ParallelLaunchAutoSearch(task_reverse_stft, batches_ * full_x_inner_size, this, &parallel_search_info_);

  // write res to output
  const size_t start = center_ ? n_fft_ / 2 : 0;
  const size_t _len =
    expected_out_signal_len_ - start < out_signal_len_ ? expected_out_signal_len_ - start : out_signal_len_;
  auto task_out = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const size_t batch = i / _len, id = i % _len;
      const size_t pos0 = batch * y_envelop_inner_size + (start + id) * envelop_dim_;
      complex128 val_y{0, 0};
      for (size_t j = 0; j < envelop_dim_; ++j) {
        val_y += y_envelop[pos0 + j];
      }
      complex128 val_w = window_envelop[(start + id) * envelop_dim_];
      complex128 res = val_y / val_w;
      ISTFTC2Y(y, batch * out_signal_len_ + id, res);
    }
  };
  ParallelLaunchAutoSearch(task_out, batches_ * _len, this, &parallel_search_info_);

  return true;
}

#define ISTFI_CPU_REG(MX_T, MW_T, MY_T, X_T, W_T, Y_T)                    \
  KernelAttr().AddInputAttr(MX_T).AddInputAttr(MW_T).AddOutputAttr(MY_T), \
    &ISTFTCpuKernelMod::LaunchKernel<X_T, W_T, Y_T>

std::vector<std::pair<KernelAttr, ISTFTCpuKernelMod::ISTFTLaunchFunc>> ISTFTCpuKernelMod::func_list_ = {
  // return_complex = True
  {ISTFI_CPU_REG(kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeComplex64, complex64, float, complex64)},
  {ISTFI_CPU_REG(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeComplex128, complex64, double, complex128)},
  {ISTFI_CPU_REG(kNumberTypeComplex64, kNumberTypeComplex64, kNumberTypeComplex64, complex64, complex64, complex64)},
  {ISTFI_CPU_REG(kNumberTypeComplex64, kNumberTypeComplex128, kNumberTypeComplex128, complex64, complex128,
                 complex128)},
  {ISTFI_CPU_REG(kNumberTypeComplex128, kNumberTypeFloat32, kNumberTypeComplex128, complex128, float, complex128)},
  {ISTFI_CPU_REG(kNumberTypeComplex128, kNumberTypeFloat64, kNumberTypeComplex128, complex128, double, complex128)},
  {ISTFI_CPU_REG(kNumberTypeComplex128, kNumberTypeComplex64, kNumberTypeComplex128, complex128, complex64,
                 complex128)},
  {ISTFI_CPU_REG(kNumberTypeComplex128, kNumberTypeComplex128, kNumberTypeComplex128, complex128, complex128,
                 complex128)},
  // return_complex = False
  {ISTFI_CPU_REG(kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeFloat32, complex64, float, float)},
  {ISTFI_CPU_REG(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeFloat64, complex64, double, double)},
  {ISTFI_CPU_REG(kNumberTypeComplex128, kNumberTypeFloat32, kNumberTypeFloat64, complex128, float, double)},
  {ISTFI_CPU_REG(kNumberTypeComplex128, kNumberTypeFloat64, kNumberTypeFloat64, complex128, double, double)}};

std::vector<KernelAttr> ISTFTCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, ISTFTCpuKernelMod::ISTFTLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ISTFT, ISTFTCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
