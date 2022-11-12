/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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

#include "stft.h"
#include <Eigen/Dense>
#include <unsupported/Eigen/FFT>
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"

using namespace std;

namespace {
const int64_t kOne = 1;
const int64_t kTwo = 2;
const int64_t real_real_no_window{1};
const int64_t real_real_with_window{2};
const int64_t complex_complex_no_window{1};
const int64_t complex_complex_with_window{2};
const int64_t complex_real_with_window{3};
const int64_t real_complex_with_window{4};
const uint32_t kInputNum = 1;
const uint32_t kInputNumWithWindow = 2;
const uint32_t kOutputNum = 1;
const char *kSTFT = "STFT";

#define fft_complex_multi(result, a, b)                                    \
  {                                                                        \
    (result).real((a).real() * ((b).real()) - (a).imag() * ((b).imag()));  \
    (result).imag((a).real() * ((b).imag()) + (a).imag() * ((b).real()));  \
  }
} // namespace

namespace aicpu {
uint32_t STFTCpuKernel::Compute(CpuKernelContext &ctx) {
  if (ctx.GetInputsSize() == kInputNum) {
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                        "STFT normal check failed.");
    KERNEL_HANDLE_ERROR(STFTCheck(ctx), "STFT check params failed.");
    AttrValue *Attr_onesided = ctx.GetAttr("onesided");
    if (input_type == DT_COMPLEX64 || input_type == DT_COMPLEX128) {
      onesided = (Attr_onesided == nullptr) ? false : Attr_onesided->GetBool();
    } else {
      onesided = (Attr_onesided == nullptr) ? true : Attr_onesided->GetBool();
    }
    if (input_type == DT_FLOAT) {
      return STFTComputeReal<float, float, float>(ctx, real_real_no_window);
    } else if (input_type == DT_DOUBLE) {
      return STFTComputeReal<double, double, double>(ctx, real_real_no_window);
    } else if (input_type == DT_COMPLEX64) {
      return STFTComputeComplex<float, float, float>(ctx, complex_complex_no_window);
    } else if (input_type == DT_COMPLEX128) {
      return STFTComputeComplex<double, double, double>(ctx, complex_complex_no_window);
    } else {
      KERNEL_LOG_ERROR("STFT kernel data type [%s] not support.", DTypeStr(input_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
    }
  } else {
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNumWithWindow, kOutputNum),
                        "STFT check input and output number failed.");
    KERNEL_HANDLE_ERROR(STFTCheck(ctx), "STFT check params failed.");
    window_type = ctx.Input(1)->GetDataType();
    AttrValue *Attr_onesided = ctx.GetAttr("onesided");
    if (input_type == DT_COMPLEX64 || input_type == DT_COMPLEX128 ||
        window_type == DT_COMPLEX64 || window_type == DT_COMPLEX128) {
      onesided = (Attr_onesided == nullptr) ? false : Attr_onesided->GetBool();
    } else {
      onesided = (Attr_onesided == nullptr) ? true : Attr_onesided->GetBool();
    }
    if (input_type == DT_FLOAT && window_type == DT_FLOAT) {
      return STFTComputeReal<float, float, float>(ctx, real_real_with_window);
    } else if ((input_type == DT_DOUBLE && window_type == DT_DOUBLE)) {
      return STFTComputeReal<double, double, double>(ctx, real_real_with_window);
    } else if ((input_type == DT_FLOAT && window_type == DT_DOUBLE)) {
      return STFTComputeReal<float, double, double>(ctx, real_real_with_window);
    } else if ((input_type == DT_DOUBLE && window_type == DT_FLOAT)) {
      return STFTComputeReal<double, float, double>(ctx, real_real_with_window);
    } else if ((input_type == DT_COMPLEX64 && window_type == DT_COMPLEX64)) {
      return STFTComputeComplex<float, float, float>(ctx, complex_complex_with_window);
    } else if ((input_type == DT_COMPLEX128 && window_type == DT_COMPLEX128)) {
      return STFTComputeComplex<double, double, double>(ctx, complex_complex_with_window);
    } else if ((input_type == DT_COMPLEX64 && window_type == DT_COMPLEX128)) {
      return STFTComputeComplex<float, double, double>(ctx, complex_complex_with_window);
    } else if ((input_type == DT_COMPLEX128 && window_type == DT_COMPLEX64)) {
      return STFTComputeComplex<double, float, double>(ctx, complex_complex_with_window);
    } else if ((input_type == DT_COMPLEX64 && window_type == DT_FLOAT)) {
      return STFTComputeComplex<float, float, float>(ctx, complex_real_with_window);
    } else if ((input_type == DT_COMPLEX128 && window_type == DT_DOUBLE)) {
      return STFTComputeComplex<double, double, double>(ctx, complex_real_with_window);
    } else if ((input_type == DT_COMPLEX64 && window_type == DT_DOUBLE)) {
      return STFTComputeComplex<float, double, double>(ctx, complex_real_with_window);
    } else if ((input_type == DT_COMPLEX128 && window_type == DT_FLOAT)) {
      return STFTComputeComplex<double, float, double>(ctx, complex_real_with_window);
    } else if ((input_type == DT_FLOAT && window_type == DT_COMPLEX64)) {
      return STFTComputeComplex<float, float, float>(ctx, real_complex_with_window);
    } else if ((input_type == DT_DOUBLE && window_type == DT_COMPLEX128)) {
      return  STFTComputeComplex<double, double, double>(ctx, real_complex_with_window);
    } else if ((input_type == DT_FLOAT && window_type == DT_COMPLEX128)) {
      return STFTComputeComplex<float, double, double>(ctx, real_complex_with_window);
    } else if ((input_type == DT_DOUBLE && window_type == DT_COMPLEX64)) {
      return  STFTComputeComplex<double, float, double>(ctx, real_complex_with_window);
    } else {
      KERNEL_LOG_ERROR("STFT kernel data type x: [%s], window: [%s] not support.",
                       DTypeStr(input_type).c_str(), DTypeStr(window_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
    }
  }
  return KERNEL_STATUS_OK;
}

uint32_t STFTCpuKernel::STFTCheck(CpuKernelContext &ctx) {
  input_type = ctx.Input(0)->GetDataType();
  auto input_shape = ctx.Input(0)->GetTensorShape();
  const int64_t kBatchRank = 2;
  int64_t input_rank = input_shape->GetDims();
  if (input_rank == kBatchRank) {
    len = input_shape->GetDimSize(1);
    batch = input_shape->GetDimSize(0);
  } else {
    len = input_shape->GetDimSize(0);
    batch = 1;
  }
  AttrValue *Attr_n_fft = ctx.GetAttr("n_fft");
  KERNEL_CHECK_FALSE((!(Attr_n_fft == nullptr)), KERNEL_STATUS_PARAM_INVALID,
                     "Attr 'n_fft' is required, but missed now.");
  n_fft = Attr_n_fft->GetInt();
  n_fft_real =  (n_fft / kTwo + kOne);
  KERNEL_CHECK_FALSE((n_fft > 0 && n_fft <= len), KERNEL_STATUS_PARAM_INVALID,
                     "Expected 0 < n_fft <= %d.", len);
  AttrValue *Attr_hop_length = ctx.GetAttr("hop_length");
  if (Attr_hop_length == nullptr || (Attr_hop_length->GetInt()) == 0) {
    hop_length = (n_fft >> kTwo);
  } else {
    hop_length = Attr_hop_length->GetInt();
  }
  KERNEL_CHECK_FALSE((hop_length > 0), KERNEL_STATUS_PARAM_INVALID, "Expected hop_length > 0.");
  AttrValue *Attr_win_length = ctx.GetAttr("win_length");
  if (Attr_win_length == nullptr || (Attr_win_length->GetInt()) == 0) {
    win_length = n_fft;
  } else {
    win_length = Attr_win_length->GetInt();
  }
  KERNEL_CHECK_FALSE((win_length > 0 && win_length <= n_fft), KERNEL_STATUS_PARAM_INVALID,
                     "Expected 0 < win_length <= %d.", n_fft);
  AttrValue *Attr_normalized = ctx.GetAttr("normalized");
  normalized = (Attr_normalized == nullptr) ? false : Attr_normalized->GetBool();
  n_frames = kOne + (len - n_fft) / hop_length;
  left = (n_fft - win_length) / kTwo;
  return KERNEL_STATUS_OK;
}

template  <typename T, typename S, typename V>
uint32_t STFTCpuKernel::STFTComputeReal(CpuKernelContext &ctx, const int64_t option) {
  auto input_prim = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  auto output = reinterpret_cast<complex<V> *>(ctx.Output(0)->GetData());
  vector<complex<T>> input(batch * len);
  vector<complex<S>> window0(n_fft);
  for (int64_t i = 0; i < batch * len; i++) {
    input[i].real(input_prim[i]);
  }
  switch (option) {
    case real_real_no_window: {
      for (int64_t i = left; i < left + win_length; i++) {
        window0[i].real(1);
      }
      break;
    }
    case real_real_with_window: {
      auto window = reinterpret_cast<S *>(ctx.Input(1)->GetData());
      for (int64_t i = left; i < left + win_length; i++) {
        window0[i].real(window[i - left]);
      }
      break;
    }
    default:
      break;
  }
  vector<complex<double>> temp_x;
  vector<complex<double>> temp_y;
  for (int64_t i = 0; i < batch; i++) {
    for (int64_t j = 0; j < n_frames; j++) {
      for (int64_t k = 0; k < n_fft; k++) {
        complex<double> temp;
        fft_complex_multi(temp, input[i * len + j * hop_length + k], window0[k]);
        temp_x.push_back(temp);
      }
      Eigen::FFT<double, Eigen::default_fft_impl<double>> fft;
      fft.fwd(temp_y, temp_x);
      for (int64_t k = 0; k < n_fft; k++) {
        complex<double> temp;
        temp = normalized ? (temp_y[k] / sqrt(n_fft)) : temp_y[k];
        int64_t n_final = onesided ? n_fft_real : n_fft;
        output[i * n_frames * n_final + k * n_frames + j].real(temp.real());
        output[i * n_frames * n_final + k * n_frames + j].imag(temp.imag());
      }
      temp_y.clear();
      temp_x.clear();
    }
  }
  return KERNEL_STATUS_OK;
}

template  <typename T, typename S, typename V>
uint32_t STFTCpuKernel::STFTComputeComplex(CpuKernelContext &ctx, const int64_t option) {
  KERNEL_CHECK_FALSE((!onesided), KERNEL_STATUS_PARAM_INVALID,
                     "Cannot have onesided output if window or input is complex.");
  auto output = reinterpret_cast<complex<V> *>(ctx.Output(0)->GetData());
  vector<complex<T>> input(batch * len);
  vector<complex<S>> window0(n_fft);
  switch (option) {
    case complex_complex_no_window: {
      auto input_prim = reinterpret_cast<complex<T> *>(ctx.Input(0)->GetData());
      for (int64_t i = 0; i < batch * len; i++) {
        input[i].real(input_prim[i].real());
        input[i].imag(input_prim[i].imag());
      }
      for (int64_t i = left; i < left + win_length; i++) {
        window0[i].real(1);
      }
      break;
    }
    case complex_complex_with_window: {
      auto input_prim = reinterpret_cast<complex<T> *>(ctx.Input(0)->GetData());
      auto window = reinterpret_cast<complex<S> *>(ctx.Input(1)->GetData());
      for (int64_t i = 0; i < batch * len; i++) {
        input[i].real(input_prim[i].real());
        input[i].imag(input_prim[i].imag());
      }
      for (int64_t i = left; i < left + win_length; i++) {
        window0[i].real(window[i - left].real());
        window0[i].imag(window[i - left].imag());
      }
      break;
    }
    case complex_real_with_window: {
      auto input_prim = reinterpret_cast<complex<T> *>(ctx.Input(0)->GetData());
      auto window = reinterpret_cast<S *>(ctx.Input(1)->GetData());
      for (int64_t i = 0; i < batch * len; i++) {
        input[i].real(input_prim[i].real());
        input[i].imag(input_prim[i].imag());
      }
      for (int64_t i = left; i < left + win_length; i++) {
        window0[i].real(window[i - left]);
      }
      break;
    }
    case real_complex_with_window: {
      auto input_prim = reinterpret_cast<T *>(ctx.Input(0)->GetData());
      auto window = reinterpret_cast<complex<S> *>(ctx.Input(1)->GetData());
      for (int64_t i = 0; i < batch * len; i++) {
        input[i].real(input_prim[i]);
      }
      for (int64_t i = left; i < left + win_length; i++) {
        window0[i].real(window[i - left].real());
        window0[i].imag(window[i - left].imag());
      }
      break;
    }
    default:
      break;
  }
  vector<complex<double>> temp_x;
  vector<complex<double>> temp_y;
  for (int64_t i = 0; i < batch; i++) {
    for (int64_t j = 0; j < n_frames; j++) {
      for (int64_t k = 0; k < n_fft; k++) {
        complex<double> temp;
        fft_complex_multi(temp, input[i * len + j * hop_length + k], window0[k]);
        temp_x.push_back(temp);
      }
      Eigen::FFT<double, Eigen::default_fft_impl<double>> fft;
      fft.fwd(temp_y, temp_x);
      for (int64_t k = 0; k < n_fft; k++) {
        complex<double> temp;
        temp = normalized ? (temp_y[k] / sqrt(n_fft)) : temp_y[k];
        output[i * n_frames * n_fft + k * n_frames + j].real(temp.real());
        output[i * n_frames * n_fft + k * n_frames + j].imag(temp.imag());
      }
      temp_y.clear();
      temp_x.clear();
    }
  }
  return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(kSTFT, STFTCpuKernel);
} // namespace aicpu
