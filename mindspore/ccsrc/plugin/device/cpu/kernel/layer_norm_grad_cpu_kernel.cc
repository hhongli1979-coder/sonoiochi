/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/layer_norm_grad_cpu_kernel.h"
#include "kernel/common_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kLayerNormGradInputsNum = 5;
constexpr size_t kLayerNormGradOutputsNum = 3;
}  // namespace

void LayerNormGradCpuKernelMod::InitInputOutputSize(const CNodePtr &kernel_node) {
  DeprecatedNativeCpuKernelMod::InitInputOutputSize(kernel_node);
  if (use_onednn_) {
    size_t type_size = sizeof(float);
    size_t tensor_size = static_cast<size_t>(param_num_) * 2 * type_size;
    input_size_list_.pop_back();
    // [2, c] to store scale and bias
    (void)workspace_size_list_.emplace_back(tensor_size);
    // [2, c] to store diff_scale and diff_bias
    (void)workspace_size_list_.emplace_back(tensor_size);
  }
}

void LayerNormGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto shape_signed = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  if (IsDynamic(shape_signed)) {
    return;
  }
  auto x_shape = Convert2SizeTClipNeg(shape_signed);
  auto begin_norm_axis = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "begin_norm_axis");
  auto begin_params_axis = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "begin_params_axis");
  if (begin_norm_axis < 0) {
    begin_norm_axis += SizeToLong(x_shape.size());
  }
  if (begin_params_axis < 0) {
    begin_params_axis += SizeToLong(x_shape.size());
  }
  for (size_t i = 0; i < LongToSize(begin_norm_axis); i++) {
    block_num_ *= x_shape[i];
  }
  for (size_t i = LongToSize(begin_norm_axis); i < x_shape.size(); i++) {
    block_size_ *= x_shape[i];
  }
  for (size_t i = 0; i < LongToSize(begin_params_axis); i++) {
    param_size_ *= x_shape[i];
  }
  for (size_t i = LongToSize(begin_params_axis); i < x_shape.size(); i++) {
    param_num_ *= x_shape[i];
  }
  if (block_num_ == 0 || block_size_ == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of 'input_x' must be at least 1, but got "
                      << Vector2Str(x_shape);
  }
  if (begin_norm_axis == static_cast<int64_t>(x_shape.size() - 1) &&
      begin_params_axis == static_cast<int64_t>(x_shape.size() - 1) && dtype_ == kNumberTypeFloat32) {
    use_onednn_ = true;
    dnnl::memory::desc x_desc = GetDefaultMemDesc(shape_signed);
    dnnl::memory::desc scale_bias_desc = GetDefaultMemDesc({2, static_cast<int64_t>(param_num_)});
    auto prop_kind = dnnl::prop_kind::forward_inference;
    auto normalization_flags = dnnl::normalization_flags::use_scale_shift;
    auto desc = CreateDesc<dnnl::layer_normalization_forward::desc>(prop_kind, x_desc, eps_, normalization_flags);
    auto forward_prim_desc = CreateDesc<dnnl::layer_normalization_forward::primitive_desc>(desc, engine_);
    auto backward_desc = CreateDesc<dnnl::layer_normalization_backward::desc>(dnnl::prop_kind::backward, x_desc, x_desc,
                                                                              eps_, normalization_flags);
    auto backward_prim_desc =
      CreateDesc<dnnl::layer_normalization_backward::primitive_desc>(backward_desc, engine_, forward_prim_desc);
    auto wksp_desc = GetWorkspaceDesc(forward_prim_desc);
    auto mean = GetMeanDesc(forward_prim_desc);
    auto variance = GetVarianceDesc(forward_prim_desc);
    primitive_ = CreatePrimitive<dnnl::layer_normalization_backward>(backward_prim_desc);
    AddArgument(DNNL_ARG_SRC, x_desc);
    AddArgument(DNNL_ARG_MEAN, mean);
    AddArgument(DNNL_ARG_VARIANCE, variance);
    AddArgument(DNNL_ARG_SCALE_SHIFT, scale_bias_desc);
    AddArgument(DNNL_ARG_WORKSPACE, wksp_desc);
    AddArgument(DNNL_ARG_DST, x_desc);
    AddArgument(DNNL_ARG_DIFF_DST, x_desc);
    AddArgument(DNNL_ARG_DIFF_SRC, x_desc);
    AddArgument(DNNL_ARG_DIFF_SCALE_SHIFT, scale_bias_desc);
  }
}

bool LayerNormGradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &workspace,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kLayerNormGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kLayerNormGradOutputsNum, kernel_name_);
  if (use_onednn_) {
    auto wksp_in = reinterpret_cast<float *>(workspace[SCALE_BIAS]->addr);
    auto scale_ret = memcpy_s(wksp_in, workspace[SCALE_BIAS]->size, inputs[SCALE]->addr, inputs[SCALE]->size);
    if (scale_ret != 0) {
      MS_LOG(EXCEPTION) << "Scale memcpy error!";
    }
    auto max_size = workspace[SCALE_BIAS]->size - inputs[SCALE]->size;
    auto bias_ret = memset_s(wksp_in + (inputs[SCALE]->size / sizeof(float)), max_size, 0, max_size);
    if (bias_ret != 0) {
      MS_LOG(EXCEPTION) << "Bias memset 0 error.";
    }

    SetArgumentHandle(DNNL_ARG_DIFF_DST, inputs[Y_BACKPROP]->addr);
    SetArgumentHandle(DNNL_ARG_SRC, inputs[X]->addr);
    SetArgumentHandle(DNNL_ARG_MEAN, inputs[SAVE_MEAN]->addr);
    SetArgumentHandle(DNNL_ARG_VARIANCE, inputs[SAVE_VARIANCE]->addr);
    SetArgumentHandle(DNNL_ARG_SCALE_SHIFT, workspace[SCALE_BIAS]->addr);
    SetArgumentHandle(DNNL_ARG_DIFF_SRC, outputs[DX]->addr);
    SetArgumentHandle(DNNL_ARG_DIFF_SCALE_SHIFT, workspace[DIFF_SCALE_BIAS]->addr);
    ExecutePrimitive();

    auto wksp_out = reinterpret_cast<float *>(workspace[DIFF_SCALE_BIAS]->addr);
    auto diff_scale_ret = memcpy_s(outputs[DSCALE]->addr, outputs[DSCALE]->size, wksp_out, inputs[SCALE]->size);
    if (diff_scale_ret != 0) {
      MS_LOG(EXCEPTION) << "Diff_scale memcpy to output[1] error.";
    }
    auto diff_bias_ret = memcpy_s(outputs[DBIAS]->addr, outputs[DBIAS]->size,
                                  wksp_out + (outputs[DSCALE]->size / sizeof(float)), outputs[DBIAS]->size);
    if (diff_bias_ret != 0) {
      MS_LOG(EXCEPTION) << "Diff_bias memcpy to  to output[2] error.";
    }
    return true;
  }

  if (dtype_ == kNumberTypeFloat16) {
    LaunchKernel<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32 || dtype_ == kNumberTypeFloat64) {
    LaunchKernel<float>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dtype of 'input_x' must be float16, float32, or float64, but got " << dtype_;
  }
  return true;
}

template <typename T>
void LayerNormGradCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                             const std::vector<AddressPtr> &outputs) {
  auto *x = reinterpret_cast<T *>(inputs[0]->addr);
  auto *dy = reinterpret_cast<T *>(inputs[1]->addr);
  auto *var = reinterpret_cast<T *>(inputs[2]->addr);
  auto *mean = reinterpret_cast<T *>(inputs[3]->addr);
  auto *gamma = reinterpret_cast<T *>(inputs[4]->addr);
  auto *dx = reinterpret_cast<T *>(outputs[0]->addr);
  auto *dg = reinterpret_cast<T *>(outputs[1]->addr);
  auto *db = reinterpret_cast<T *>(outputs[2]->addr);
  size_t thread_num = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  auto thread_num1 = param_num_ < thread_num ? param_num_ : thread_num;
  std::vector<common::Task> tasks1;
  tasks1.reserve(thread_num1);
  auto thread_num2 = block_num_ < thread_num ? block_num_ : thread_num;
  std::vector<common::Task> tasks2;
  tasks2.reserve(thread_num2);
  auto task1 = [this, &x, &dy, &var, &mean, &dg, &db, thread_num1](size_t start) {
    for (size_t c = 0; c < ceil(static_cast<double>(param_num_) / thread_num1); ++c) {
      if (c * thread_num1 + start >= param_num_) {
        continue;
      }
      size_t param_index = c * thread_num1 + start;
      T dgamma = (T)0.0;
      T dbeta = (T)0.0;
      for (size_t j = param_index; j < param_size_ * param_num_; j += param_num_) {
        auto norm_shift = static_cast<int>(j / block_size_);
        dgamma += dy[j] * (T)std::pow(static_cast<double>(var[norm_shift]) + eps_, -0.5) * (x[j] - mean[norm_shift]);
        dbeta += dy[j];
      }
      dg[param_index] = dgamma;
      db[param_index] = dbeta;
    }
  };
  auto task2 = [this, &x, &dy, &var, &mean, &dx, &gamma, thread_num2](size_t start) {
    for (size_t c = 0; c < ceil(static_cast<double>(block_num_) / thread_num2); ++c) {
      if (c * thread_num2 + start >= block_num_) {
        continue;
      }
      size_t block_index = c * thread_num2 + start;
      T sum1 = (T)0.0;
      T sum2 = (T)0.0;
      T sum3 = (T)0.0;
      for (size_t j = block_index * block_size_; j < (block_index + 1) * block_size_; ++j) {
        auto param_shift = j % param_num_;
        auto norm_shift = static_cast<int>(j / block_size_);
        auto dxm = x[j] - mean[norm_shift];
        auto dyg = dy[j] * gamma[param_shift];
        sum1 += (T)(-0.5) * dyg * dxm * (T)std::pow(static_cast<double>(var[norm_shift]) + eps_, -1.5);
        sum2 += dyg;
        sum3 += (T)(-2.0) * dxm;
      }
      for (size_t j = block_index * block_size_; j < (block_index + 1) * block_size_; ++j) {
        auto param_shift = j % param_num_;
        auto norm_shift = static_cast<int>(j / block_size_);
        auto var_sqrt = (T)std::pow(static_cast<double>(var[norm_shift]) + eps_, -0.5);
        auto dx1 = dy[j] * gamma[param_shift] * var_sqrt;
        auto dx2 = sum1 * static_cast<T>(2.0) / (static_cast<T>(block_size_)) * (x[j] - mean[norm_shift]);
        auto dx3 = ((T)(-1.0) * var_sqrt * sum2 + ((T)1.0 / (T)block_size_) * sum1 * sum3) * ((T)1.0 / (T)block_size_);
        dx[j] = dx1 + dx2 + dx3;
      }
    }
  };
  for (size_t i = 0; i < thread_num1; ++i) {
    auto block = [&, i]() {
      task1(i);
      return common::SUCCESS;
    };
    (void)tasks1.emplace_back(block);
  }
  ParallelLaunch(tasks1);
  for (size_t i = 0; i < thread_num2; ++i) {
    auto block = [&, i]() {
      task2(i);
      return common::SUCCESS;
    };
    (void)tasks2.emplace_back(block);
  }
  ParallelLaunch(tasks2);
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, LayerNormGrad, LayerNormGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
