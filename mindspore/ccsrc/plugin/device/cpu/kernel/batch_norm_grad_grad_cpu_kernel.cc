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

#include "plugin/device/cpu/kernel/batch_norm_grad_grad_cpu_kernel.h"
#include <cmath>
#include <numeric>
#include <vector>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "mindspore/core/ops/grad/batch_norm_grad_grad.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputsNum = 8;
constexpr size_t kOutputsNum = 3;
constexpr size_t kParallelDataNum = 4;
constexpr size_t kParallelDataNumMid = 16;

}  // namespace

bool BatchNormGradGradCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  auto op = std::dynamic_pointer_cast<ops::BatchNormGradGrad>(base_operator);
  kernel_name_ = base_operator->name();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << " does not support this kernel data type: " << kernel_attr;
  }
  is_training = op->get_is_training();
  epsilon_ = op->get_epsilon();
  if (epsilon_ <= 0) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << ", 'epsilon' must be greater than 0.";
  }
  data_format = op->get_format();
  if (data_format != kOpFormat_NHWC && data_format != kOpFormat_NCHW) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << ", 'data_format' must be NHWC or NCHW, but got " << data_format;
  }
  data_format = (data_format == kOpFormat_NHWC) ? "NHWC" : "NCHW";
  
  std::vector<int64_t> x_shape = inputs.at(kIndex0)->GetShapeVector();
  std::transform(x_shape.begin(), x_shape.end(), std::back_inserter(x_shape_), LongToSize);
  x_num = static_cast<int>(std::accumulate(x_shape_.begin(), x_shape_.end(), 1, std::multiplies<size_t>()));
  N_num = static_cast<int>(x_shape_[0]);
  std::vector<int64_t> scale_shape = inputs.at(kIndex2)->GetShapeVector();
  std::transform(scale_shape.begin(), scale_shape.end(), std::back_inserter(scale_shape_), LongToSize);
  C_num = static_cast<int>(std::accumulate(scale_shape_.begin(), scale_shape_.end(), 1, std::multiplies<size_t>()));

  kernel_func_ = func_list_[index].second;
  return true;
}

int BatchNormGradGradCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs,
                                          const std::map<uint32_t, tensor::TensorPtr> &) {
  int ret = KRET_OK;
  if ((ret = NativeCpuKernelMod::Resize(base_operator, inputs, outputs)) != 0) {
    return ret;
  }
  if ((data_format == "NHWC" && x_shape_[3] != C_num) || (data_format == "NCHW" && x_shape_[1] != C_num)) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << " the size of 1D tensor should be equal to the size of C dim of 'x'";
  }
  return ret;
}

template <typename T>
bool BatchNormGradGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                 const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputsNum, kernel_name_);

  auto reserve_space_2 = reinterpret_cast<float *>(inputs.at(kIndex4)->addr);  // fp32
  for (int j = 0; j < C_num; j++) {
    if (*(reserve_space_2 + j) < 0) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << ", 'reserve_space_2' must be no less than zero.";
    }
  }
  if (is_training && data_format == "NHWC") {
    TrainingComputeNHWC<T>(inputs, outputs);
  } else if (!is_training && data_format == "NHWC") {
    InferenceComputeNHWC<T>(inputs, outputs);
  } else if (is_training && data_format == "NCHW") {
    TrainingComputeNCHW<T>(inputs, outputs);
  } else if (!is_training && data_format == "NCHW") {
    InferenceComputeNCHW<T>(inputs, outputs);
  }

  return true;
}

template <typename T>
void BatchNormGradGradCpuKernelMod::TrainingComputeNHWC(const std::vector<kernel::AddressPtr> &inputs,
                                                        const std::vector<kernel::AddressPtr> &outputs) {
  auto x = reinterpret_cast<T *>(inputs.at(kIndex0)->addr);
  auto dy = reinterpret_cast<T *>(inputs.at(kIndex1)->addr);
  auto scale_ori = reinterpret_cast<float *>(inputs.at(kIndex2)->addr);            // fp32
  auto reserve_space_1_ori = reinterpret_cast<float *>(inputs.at(kIndex3)->addr);  // batch_mean  fp32
  auto reserve_space_2_ori = reinterpret_cast<float *>(inputs.at(kIndex4)->addr);  // batch_var  fp32
  auto ddx = reinterpret_cast<T *>(inputs.at(kIndex5)->addr);
  auto ddscale_ori = reinterpret_cast<float *>(inputs.at(kIndex6)->addr);   // fp32
  auto ddoffset_ori = reinterpret_cast<float *>(inputs.at(kIndex7)->addr);  // fp32
  auto dx = reinterpret_cast<T *>(outputs.at(kIndex0)->addr);
  auto ddy = reinterpret_cast<T *>(outputs.at(kIndex1)->addr);
  auto dscale = reinterpret_cast<float *>(outputs.at(kIndex2)->addr);  // fp32

  int NHW_num = static_cast<int>(x_num / C_num);
  int HW_num = static_cast<int>(NHW_num / N_num);

  // change dtype from 'fp32' to 'T'
  T *scale = new T[C_num];
  T *reserve_space_1 = new T[C_num];
  T *reserve_space_2 = new T[C_num];
  T *ddscale = new T[C_num];
  T *ddoffset = new T[C_num];

  for (int j = 0; j < C_num; j++) {
    *(scale + j) = static_cast<T>(*(scale_ori + j));
    *(reserve_space_1 + j) = static_cast<T>(*(reserve_space_1_ori + j));
    *(reserve_space_2 + j) = static_cast<T>(*(reserve_space_2_ori + j));
    *(ddscale + j) = static_cast<T>(*(ddscale_ori + j));
    *(ddoffset + j) = static_cast<T>(*(ddoffset_ori + j));
  }

  T epsilon = static_cast<T>(epsilon_);
  T num_1 = T(1.0);
  T num_3 = T(3.0);
  T M = static_cast<T>(NHW_num);

  // create intermediate variables
  T *inv_std = new T[C_num];
  T *x_hat = new T[x_num];

  for (int j = 0; j < C_num; j++) {
    *(inv_std + j) = num_1 / sqrt(*(reserve_space_2 + j) + epsilon);
  }

  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(x_hat + index) = (*(inv_std + j)) * (*(x + index) - *(reserve_space_1 + j));
      }
    }
  }

  // create intermediate variables
  T *sum_dy = new T[C_num];
  T *sum_dy_x_hat = new T[C_num];
  T *sum_ddx = new T[C_num];
  T *sum_ddx_x_hat = new T[C_num];
  T *sum_dy_ddx = new T[C_num];

  // initialize
  for (int j = 0; j < C_num; j++) {
    *(sum_dy + j) = T(0);
    *(sum_dy_x_hat + j) = T(0);
    *(sum_ddx + j) = T(0);
    *(sum_ddx_x_hat + j) = T(0);
    *(sum_dy_ddx + j) = T(0);
  }

  // compute np.sum(to C dim)
  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(sum_dy + j) += *(dy + index);
        *(sum_dy_x_hat + j) += (*(x_hat + index)) * (*(dy + index));
        *(sum_ddx + j) += *(ddx + index);
        *(sum_ddx_x_hat + j) += (*(x_hat + index)) * (*(ddx + index));
        *(sum_dy_ddx + j) += (*(dy + index)) * (*(ddx + index));
      }
    }
  }

  // create intermediate variables
  T *dx_term_0 = new T[x_num];
  T *dx_term_1 = new T[x_num];
  T *dx_term_2 = new T[x_num];
  T *dx_term = new T[x_num];
  T *scale_term = new T[x_num];

  // calculate dx
  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(dx_term_0 + index) = (*(x_hat + index)) *
                               ((*(sum_ddx + j)) * (*(sum_dy + j)) / M - (*(sum_dy_ddx + j)) +
                                num_3 * (*(sum_dy_x_hat + j)) * (*(sum_ddx_x_hat + j)) / M) /
                               M;
        *(dx_term_1 + index) = (*(sum_ddx_x_hat + j)) * ((*(sum_dy + j)) / M - (*(dy + index))) / M;
        *(dx_term_2 + index) = (*(sum_dy_x_hat + j)) * ((*(sum_ddx + j)) / M - (*(ddx + index))) / M;
      }
    }
  }

  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(dx_term + index) = (*(scale + j)) / ((*(reserve_space_2 + j)) + epsilon) *
                             ((*(dx_term_0 + index)) + (*(dx_term_1 + index)) + (*(dx_term_2 + index)));
        *(scale_term + index) =
          (*(ddscale + j)) * (*(inv_std + j)) *
          ((*(dy + index)) - (*(sum_dy + j)) / M - (*(sum_dy_x_hat + j)) / M * (*(x_hat + index)));
      }
    }
  }

  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(dx + index) = (*(dx_term + index)) + (*(scale_term + index));
      }
    }
  }

  // calculate ddy
  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(ddy + index) = (*(scale + j)) * (*(inv_std + j)) / M *
                           (M * (*(ddx + index)) - (*(sum_ddx + j)) - (*(x_hat + index)) * (*(sum_ddx_x_hat + j))) +
                         (*(ddscale + j)) * (*(x_hat + index)) + (*(ddoffset + j)) * num_1;
      }
    }
  }

  // calculate dscale
  for (int j = 0; j < C_num; j++) {
    *(dscale + j) = 0;
  }

  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(dscale + j) +=
          static_cast<float>((*(ddx + index)) * (*(inv_std + j)) *
                             ((*(dy + index)) - (*(sum_dy + j)) / M - (*(sum_dy_x_hat + j)) / M * (*(x_hat + index))));
      }
    }
  }

  return;
}

template <typename T>
void BatchNormGradGradCpuKernelMod::InferenceComputeNHWC(const std::vector<kernel::AddressPtr> &inputs,
                                                         const std::vector<kernel::AddressPtr> &outputs) {
  auto x = reinterpret_cast<T *>(inputs.at(kIndex0)->addr);
  auto dy = reinterpret_cast<T *>(inputs.at(kIndex1)->addr);
  auto scale_ori = reinterpret_cast<float *>(inputs.at(kIndex2)->addr);            // fp32
  auto reserve_space_1_ori = reinterpret_cast<float *>(inputs.at(kIndex3)->addr);  // batch_mean  fp32
  auto reserve_space_2_ori = reinterpret_cast<float *>(inputs.at(kIndex4)->addr);  // batch_var  fp32
  auto ddx = reinterpret_cast<T *>(inputs.at(kIndex5)->addr);
  auto ddscale_ori = reinterpret_cast<float *>(inputs.at(kIndex6)->addr);   // fp32
  auto ddoffset_ori = reinterpret_cast<float *>(inputs.at(kIndex7)->addr);  // fp32
  auto dx = reinterpret_cast<T *>(outputs.at(kIndex0)->addr);
  auto ddy = reinterpret_cast<T *>(outputs.at(kIndex1)->addr);
  auto dscale = reinterpret_cast<float *>(outputs.at(kIndex2)->addr);  // fp32

  int HW_num = static_cast<int>(x_num / (N_num * C_num));

  // change dtype from 'fp32' to 'T'
  T *scale = new T[C_num];
  T *reserve_space_1 = new T[C_num];
  T *reserve_space_2 = new T[C_num];
  T *ddscale = new T[C_num];
  T *ddoffset = new T[C_num];

  for (int j = 0; j < C_num; j++) {
    *(scale + j) = static_cast<T>(*(scale_ori + j));
    *(reserve_space_1 + j) = static_cast<T>(*(reserve_space_1_ori + j));
    *(reserve_space_2 + j) = static_cast<T>(*(reserve_space_2_ori + j));
    *(ddscale + j) = static_cast<T>(*(ddscale_ori + j));
    *(ddoffset + j) = static_cast<T>(*(ddoffset_ori + j));
  }

  T epsilon = static_cast<T>(epsilon_);
  T num_1 = T(1.0);

  // create intermediate variables
  T *inv_std = new T[C_num];
  T *x_hat = new T[x_num];

  for (int j = 0; j < C_num; j++) {
    *(inv_std + j) = num_1 / sqrt(*(reserve_space_2 + j) + epsilon);
  }

  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(x_hat + index) = (*(inv_std + j)) * (*(x + index) - *(reserve_space_1 + j));
      }
    }
  }

  // initialize dscale
  for (int j = 0; j < C_num; j++) {
    *(dscale + j) = 0;
  }

  // calculate dx, ddy, dscale
  for (int i = 0; i < N_num; i++) {
    for (int k = 0; k < HW_num; k++) {
      for (int j = 0; j < C_num; j++) {
        int index = i * HW_num * C_num + k * C_num + j;
        *(dx + index) = (*(ddscale + j)) * (*(inv_std + j)) * (*(dy + index));
        *(ddy + index) = (*(ddx + index)) * (*(inv_std + j)) * (*(scale + j)) + (*(ddscale + j)) * (*(x_hat + index)) +
                         *(ddoffset + j);
        *(dscale + j) += static_cast<float>((*(ddx + index)) * (*(dy + index)) * (*(inv_std + j)));
      }
    }
  }

  return;
}

template <typename T>
void BatchNormGradGradCpuKernelMod::TrainingComputeNCHW(const std::vector<kernel::AddressPtr> &inputs,
                                                        const std::vector<kernel::AddressPtr> &outputs) {
  auto x = reinterpret_cast<T *>(inputs.at(kIndex0)->addr);
  auto dy = reinterpret_cast<T *>(inputs.at(kIndex1)->addr);
  auto scale_ori = reinterpret_cast<float *>(inputs.at(kIndex2)->addr);            // fp32
  auto reserve_space_1_ori = reinterpret_cast<float *>(inputs.at(kIndex3)->addr);  // batch_mean  fp32
  auto reserve_space_2_ori = reinterpret_cast<float *>(inputs.at(kIndex4)->addr);  // batch_var  fp32
  auto ddx = reinterpret_cast<T *>(inputs.at(kIndex5)->addr);
  auto ddscale_ori = reinterpret_cast<float *>(inputs.at(kIndex6)->addr);   // fp32
  auto ddoffset_ori = reinterpret_cast<float *>(inputs.at(kIndex7)->addr);  // fp32
  auto dx = reinterpret_cast<T *>(outputs.at(kIndex0)->addr);
  auto ddy = reinterpret_cast<T *>(outputs.at(kIndex1)->addr);
  auto dscale = reinterpret_cast<float *>(outputs.at(kIndex2)->addr);  // fp32

  int CHW_num = static_cast<int>(x_num / N_num);
  int NHW_num = static_cast<int>(x_num / C_num);
  int HW_num = static_cast<int>(NHW_num / N_num);

  // change dtype from 'fp32' to 'T'
  T *scale = new T[C_num];
  T *reserve_space_1 = new T[C_num];
  T *reserve_space_2 = new T[C_num];
  T *ddscale = new T[C_num];
  T *ddoffset = new T[C_num];

  for (int j = 0; j < C_num; j++) {
    *(scale + j) = static_cast<T>(*(scale_ori + j));
    *(reserve_space_1 + j) = static_cast<T>(*(reserve_space_1_ori + j));
    *(reserve_space_2 + j) = static_cast<T>(*(reserve_space_2_ori + j));
    *(ddscale + j) = static_cast<T>(*(ddscale_ori + j));
    *(ddoffset + j) = static_cast<T>(*(ddoffset_ori + j));
  }

  T epsilon = static_cast<T>(epsilon_);
  T num_1 = T(1.0);
  T num_3 = T(3.0);
  T M = static_cast<T>(NHW_num);

  // create intermediate variables
  T *inv_std = new T[C_num];
  T *x_hat = new T[x_num];

  for (int j = 0; j < C_num; j++) {
    *(inv_std + j) = num_1 / sqrt(*(reserve_space_2 + j) + epsilon);
  }

  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(x_hat + index) = (*(inv_std + j)) * (*(x + index) - *(reserve_space_1 + j));
      }
    }
  }

  // create intermediate variables
  T *sum_dy = new T[C_num];
  T *sum_dy_x_hat = new T[C_num];
  T *sum_ddx = new T[C_num];
  T *sum_ddx_x_hat = new T[C_num];
  T *sum_dy_ddx = new T[C_num];

  // initialize
  for (int j = 0; j < C_num; j++) {
    *(sum_dy + j) = T(0);
    *(sum_dy_x_hat + j) = T(0);
    *(sum_ddx + j) = T(0);
    *(sum_ddx_x_hat + j) = T(0);
    *(sum_dy_ddx + j) = T(0);
  }

  // compute np.sum(to C dim)
  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(sum_dy + j) += *(dy + index);
        *(sum_dy_x_hat + j) += (*(x_hat + index)) * (*(dy + index));
        *(sum_ddx + j) += *(ddx + index);
        *(sum_ddx_x_hat + j) += (*(x_hat + index)) * (*(ddx + index));
        *(sum_dy_ddx + j) += (*(dy + index)) * (*(ddx + index));
      }
    }
  }

  // create intermediate variables
  T *dx_term_0 = new T[x_num];
  T *dx_term_1 = new T[x_num];
  T *dx_term_2 = new T[x_num];
  T *dx_term = new T[x_num];
  T *scale_term = new T[x_num];

  // calculate dx
  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(dx_term_0 + index) = (*(x_hat + index)) *
                               ((*(sum_ddx + j)) * (*(sum_dy + j)) / M - (*(sum_dy_ddx + j)) +
                                num_3 * (*(sum_dy_x_hat + j)) * (*(sum_ddx_x_hat + j)) / M) /
                               M;
        *(dx_term_1 + index) = (*(sum_ddx_x_hat + j)) * ((*(sum_dy + j)) / M - (*(dy + index))) / M;
        *(dx_term_2 + index) = (*(sum_dy_x_hat + j)) * ((*(sum_ddx + j)) / M - (*(ddx + index))) / M;
      }
    }
  }

  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(dx_term + index) = (*(scale + j)) / ((*(reserve_space_2 + j)) + epsilon) *
                             ((*(dx_term_0 + index)) + (*(dx_term_1 + index)) + (*(dx_term_2 + index)));
        *(scale_term + index) =
          (*(ddscale + j)) * (*(inv_std + j)) *
          ((*(dy + index)) - (*(sum_dy + j)) / M - (*(sum_dy_x_hat + j)) / M * (*(x_hat + index)));
      }
    }
  }

  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(dx + index) = (*(dx_term + index)) + (*(scale_term + index));
      }
    }
  }

  // calculate ddy
  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(ddy + index) = (*(scale + j)) * (*(inv_std + j)) / M *
                           (M * (*(ddx + index)) - (*(sum_ddx + j)) - (*(x_hat + index)) * (*(sum_ddx_x_hat + j))) +
                         (*(ddscale + j)) * (*(x_hat + index)) + (*(ddoffset + j)) * num_1;
      }
    }
  }

  // calculate dscale
  for (int j = 0; j < C_num; j++) {
    *(dscale + j) = 0;
  }

  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(dscale + j) +=
          static_cast<float>((*(ddx + index)) * (*(inv_std + j)) *
                             ((*(dy + index)) - (*(sum_dy + j)) / M - (*(sum_dy_x_hat + j)) / M * (*(x_hat + index))));
      }
    }
  }

  return;
}

template <typename T>
void BatchNormGradGradCpuKernelMod::InferenceComputeNCHW(const std::vector<kernel::AddressPtr> &inputs,
                                                         const std::vector<kernel::AddressPtr> &outputs) {
  auto x = reinterpret_cast<T *>(inputs.at(kIndex0)->addr);
  auto dy = reinterpret_cast<T *>(inputs.at(kIndex1)->addr);
  auto scale_ori = reinterpret_cast<float *>(inputs.at(kIndex2)->addr);            // fp32
  auto reserve_space_1_ori = reinterpret_cast<float *>(inputs.at(kIndex3)->addr);  // batch_mean  fp32
  auto reserve_space_2_ori = reinterpret_cast<float *>(inputs.at(kIndex4)->addr);  // batch_var  fp32
  auto ddx = reinterpret_cast<T *>(inputs.at(kIndex5)->addr);
  auto ddscale_ori = reinterpret_cast<float *>(inputs.at(kIndex6)->addr);   // fp32
  auto ddoffset_ori = reinterpret_cast<float *>(inputs.at(kIndex7)->addr);  // fp32
  auto dx = reinterpret_cast<T *>(outputs.at(kIndex0)->addr);
  auto ddy = reinterpret_cast<T *>(outputs.at(kIndex1)->addr);
  auto dscale = reinterpret_cast<float *>(outputs.at(kIndex2)->addr);  // fp32

  int CHW_num = static_cast<int>(x_num / N_num);
  int HW_num = static_cast<int>(CHW_num / C_num);

  // change dtype from 'fp32' to 'T'
  T *scale = new T[C_num];
  T *reserve_space_1 = new T[C_num];
  T *reserve_space_2 = new T[C_num];
  T *ddscale = new T[C_num];
  T *ddoffset = new T[C_num];

  for (int j = 0; j < C_num; j++) {
    *(scale + j) = static_cast<T>(*(scale_ori + j));
    *(reserve_space_1 + j) = static_cast<T>(*(reserve_space_1_ori + j));
    *(reserve_space_2 + j) = static_cast<T>(*(reserve_space_2_ori + j));
    *(ddscale + j) = static_cast<T>(*(ddscale_ori + j));
    *(ddoffset + j) = static_cast<T>(*(ddoffset_ori + j));
  }

  T epsilon = static_cast<T>(epsilon_);

  T num_1 = T(1.0);

  // create intermediate variables
  T *inv_std = new T[C_num];
  T *x_hat = new T[x_num];

  for (int j = 0; j < C_num; j++) {
    *(inv_std + j) = num_1 / sqrt(*(reserve_space_2 + j) + epsilon);
  }

  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(x_hat + index) = (*(inv_std + j)) * (*(x + index) - *(reserve_space_1 + j));
      }
    }
  }

  // initialize dscale
  for (int j = 0; j < C_num; j++) {
    *(dscale + j) = 0;
  }

  // calculate dx, ddy, dscale
  for (int i = 0; i < N_num; i++) {
    for (int j = 0; j < C_num; j++) {
      for (int k = 0; k < HW_num; k++) {
        int index = i * CHW_num + j * HW_num + k;
        *(dx + index) = (*(ddscale + j)) * (*(inv_std + j)) * (*(dy + index));
        *(ddy + index) = (*(ddx + index)) * (*(inv_std + j)) * (*(scale + j)) + (*(ddscale + j)) * (*(x_hat + index)) +
                         *(ddoffset + j);
        *(dscale + j) += static_cast<float>((*(ddx + index)) * (*(dy + index)) * (*(inv_std + j)));
      }
    }
  }

  return;
}

std::vector<std::pair<KernelAttr, BatchNormGradGradCpuKernelMod::BatchNormGradGradFunc>>
  BatchNormGradGradCpuKernelMod::func_list_ = {{KernelAttr()
                                                  .AddInputAttr(kNumberTypeFloat32)    // x
                                                  .AddInputAttr(kNumberTypeFloat32)    // dy
                                                  .AddInputAttr(kNumberTypeFloat32)    // scale
                                                  .AddInputAttr(kNumberTypeFloat32)    // reserve_space_1
                                                  .AddInputAttr(kNumberTypeFloat32)    // reserve_space_2
                                                  .AddInputAttr(kNumberTypeFloat32)    // ddx
                                                  .AddInputAttr(kNumberTypeFloat32)    // ddscale
                                                  .AddInputAttr(kNumberTypeFloat32)    // ddoffset
                                                  .AddOutputAttr(kNumberTypeFloat32)   // dx
                                                  .AddOutputAttr(kNumberTypeFloat32)   // ddy
                                                  .AddOutputAttr(kNumberTypeFloat32),  // dscale
                                                &BatchNormGradGradCpuKernelMod::LaunchKernel<float>},
                                               {KernelAttr()
                                                  .AddInputAttr(kNumberTypeFloat16)    // x
                                                  .AddInputAttr(kNumberTypeFloat16)    // dy
                                                  .AddInputAttr(kNumberTypeFloat32)    // scale
                                                  .AddInputAttr(kNumberTypeFloat32)    // reserve_space_1
                                                  .AddInputAttr(kNumberTypeFloat32)    // reserve_space_2
                                                  .AddInputAttr(kNumberTypeFloat16)    // ddx
                                                  .AddInputAttr(kNumberTypeFloat32)    // ddscale
                                                  .AddInputAttr(kNumberTypeFloat32)    // ddoffset
                                                  .AddOutputAttr(kNumberTypeFloat16)   // dx
                                                  .AddOutputAttr(kNumberTypeFloat16)   // ddy
                                                  .AddOutputAttr(kNumberTypeFloat32),  // dscale
                                                &BatchNormGradGradCpuKernelMod::LaunchKernel<float16>}};

std::vector<KernelAttr> BatchNormGradGradCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, BatchNormGradGradFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, BatchNormGradGrad, BatchNormGradGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
