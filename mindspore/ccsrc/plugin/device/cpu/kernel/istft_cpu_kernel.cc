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
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "mindspore/core/ops/istft.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
const int64_t kISTFTInputNum = 2;
const int64_t kISTFTOutputNum = 1;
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
  n_fft_ = kernel_ptr->get_n_fft();
  hop_length_ = kernel_ptr->get_hop_length();
  win_length_ = kernel_ptr->get_win_length();
  center_ = kernel_ptr->get_center();
  normalized_ = kernel_ptr->get_normalized();
  onesided_ = kernel_ptr->get_onesided();
  return_complex_ = kernel_ptr->get_return_complex();
  if (normalized_) {
    norm_coe_.real(static_cast<double>(std::sqrt(n_fft_)));
  } else {
    norm_coe_.real(1.0);
  }
  unit_size_ = sizeof(complex128);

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

  const int64_t x_rank = SizeToLong(x_shape_.size());
  batches_ = x_rank == 3 ? x_shape_[0] : 1;
  fft_size_ = x_shape_[x_rank - 2];
  n_frames_ = x_shape_[x_rank - 1];

  out_signal_len_ = y_shape_[y_shape_.size() - 1];
  expected_out_signal_length_ = (n_frames_ - 1) * hop_length_ + n_fft_;

  // apply space for full stft matrix which is recontructed from input matrix
  workspace_size_list_.emplace_back(n_fft_ * n_frames_ * unit_size_);
  // apply space for y_envelop
  workspace_size_list_.emplace_back(expected_out_signal_length_ * unit_size_);
  // apply space for window_temp which should be padded if win_length < n_fft
  workspace_size_list_.emplace_back(n_fft_ * unit_size_);
  // apply space for window_envelop
  workspace_size_list_.emplace_back(expected_out_signal_length_ * unit_size_);
  return KRET_OK;
}

template <typename X_T, typename W_T, typename Y_T>
bool ISTFTCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(SizeToLong(inputs.size()), kISTFTInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(SizeToLong(outputs.size()), kISTFTOutputNum, kernel_name_);

  auto x = GetDeviceAddress<X_T>(inputs, kIndex0);
  auto window = GetDeviceAddress<W_T>(inputs, kIndex1);
  auto y = GetDeviceAddress<Y_T>(outputs, kIndex0);
  auto full_x = GetDeviceAddress<complex128>(workspace, kIndex0);
  auto y_envelop = GetDeviceAddress<complex128>(workspace, kIndex1);
  auto window_temp = GetDeviceAddress<complex128>(workspace, kIndex2);
  auto window_envelop = GetDeviceAddress<complex128>(workspace, kIndex3);

  const size_t n_fft = static_cast<size_t>(n_fft_);
  const size_t hop_length = static_cast<size_t>(hop_length_);
  const size_t win_length = static_cast<size_t>(win_length_);
  const size_t fft_size = static_cast<size_t>(fft_size_);
  const size_t n_frames = static_cast<size_t>(n_frames_);
  const size_t expected_out_signal_len = static_cast<size_t>(expected_out_signal_length_);
  const size_t out_signal_len = static_cast<size_t>(out_signal_len_);
  const size_t batches = static_cast<size_t>(batches_);

  // set y to zero
  memset(static_cast<void *>(y), 0, outputs[kIndex0]->size);
  // set window_temp and window_envelop to all zero
  memset(static_cast<void *>(window_temp), 0, workspace[kIndex2]->size);
  memset(static_cast<void *>(window_envelop), 0, workspace[kIndex3]->size);
  // padding window in both sides
  const size_t left = win_length != n_fft ? (n_fft - win_length) / 2 : 0;
  // for (int64_t i = 0; i < win_length_; ++i) {
  //   window_temp[i + left] = window[i];
  // }
  auto task_0 = [window_temp, window, left](const size_t start, const size_t end) {
    for (size_t i = start; i < end; ++i) {
      window_temp[i + left] = window[i];
    }
  };
  ParallelLaunchAutoSearch(task_0, win_length, this, &parallel_search_info_);
  // compute window_envelop
  // for (int64_t i = 0; i < n_frames_; ++i) {
  //   int64_t offset = i * hop_length_;
  //   for (int64_t j = 0; j < n_fft_; ++j) {
  //     window_envelop[offset + j] += std::pow(window_temp[j], 2);
  //   }
  // }
  for (size_t j = 0; j < n_fft; ++j) {
    const complex128 cur_val = std::pow(window_temp[j], 2);
    auto task_1 = [window_envelop, hop_length, j, &cur_val](size_t start, size_t end) {
      for (size_t i = start; i < end; ++i) {
        window_envelop[i * hop_length + j] += cur_val;
      }
    };
    ParallelLaunchAutoSearch(task_1, n_frames, this, &parallel_search_info_);
  }
  // add eps if window_envelop is zero
  // for (int64_t i = 0; i < expected_out_signal_length_; ++i) {
  //   window_envelop[i] = abs(window_envelop[i]) < abs(kISTFTLowestValue) ? kISTFTLowestValue : window_envelop[i];
  // }
  auto task_2 = [window_envelop](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      window_envelop[i] = abs(window_envelop[i]) < abs(kISTFTLowestValue) ? kISTFTLowestValue : window_envelop[i];
    }
  };
  ParallelLaunchAutoSearch(task_2, expected_out_signal_len, this, &parallel_search_info_);
  // compute DFT(-1)*STFT_MATRIX along batch dim
  for (size_t batch = 0; batch < batches; ++batch) {
    size_t cur_batch_start_index = batch * fft_size * n_frames;
    // reconstruct full stft matrix whose space will be reused in each batch
    // for (int64_t idx = 0; idx < n_fft_ * n_frames_; ++idx) {
    //   int64_t row = idx / n_frames_, col = idx % n_frames_;
    //   if (onesided_ && row > fft_size_) {
    //     int64_t real_row = n_fft_ - row;
    //     full_x[row * n_frames_ + col] = std::conj(x[cur_batch_start_index + real_row * n_frames_ + col]);
    //   } else {
    //     full_x[row * n_frames_ + col] = x[cur_batch_start_index + row * n_frames_ + col];
    //   }
    // }
    auto task_3 = [this, full_x, x, &n_fft, &n_frames, &fft_size, &cur_batch_start_index](size_t start, size_t end) {
      for (size_t idx = start; idx < end; ++idx) {
        size_t row = idx / n_frames, col = idx % n_frames;
        if (this->onesided_ && row > fft_size) {
          size_t real_row = n_fft - row;
          full_x[row * n_frames + col] = std::conj(x[cur_batch_start_index + real_row * n_frames + col]);
        } else {
          full_x[row * n_frames + col] = x[cur_batch_start_index + row * n_frames + col];
        }
      }
    };
    ParallelLaunchAutoSearch(task_3, n_fft * n_frames, this, &parallel_search_info_);
    // set y_envelop to zero
    memset(static_cast<void *>(y_envelop), 0, workspace[kIndex1]->size);
    // reverse stft
    const complex128 complex_n_fft{static_cast<double>(n_fft_)};
    for (int64_t idx = 0; idx < n_fft_ * n_frames_; ++idx) {
      int64_t i = idx / n_frames_, j = idx % n_frames_;
      complex128 tmp = kISTFTComplexZero;
      for (int64_t k = 0; k < n_fft_; ++k) {
        tmp += full_x[k * n_frames_ + j] * (exp(kISTFTI * (2 * KISTFTPI * i * k / n_fft_)) / complex_n_fft);
      }
      tmp *= norm_coe_;
      y_envelop[j * hop_length_ + i] += tmp;
    }
    // compute y_envelop's slice index
    const size_t start = center_ ? n_fft / 2 : 0;
    // write res to output
    size_t out_start_index = batch * out_signal_len;
    size_t _len = expected_out_signal_len - start < out_signal_len ? expected_out_signal_len - start : out_signal_len;
    auto task_out = [&y, &y_envelop, &window_envelop, &start, &out_start_index](size_t pos_1, size_t pos_2) {
      for (size_t i = pos_1; i < pos_2; ++i) {
        complex128 res = y_envelop[start + i] / window_envelop[start + i];
        ISTFTC2Y(y, out_start_index + i, res);
      }
    };
    ParallelLaunchAutoSearch(task_out, _len, this, &parallel_search_info_);
    // for (int64_t i = 0; i < _len; ++i) {
    //   complex128 res = y_envelop[start + i] / window_envelop[start + i];
    //   out_df(y, out_start_index + i, res);
    // }
  }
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
