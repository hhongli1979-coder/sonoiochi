/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "backend/kernel_compiler/cpu/sparse_apply_ftrl_cpu_kernel.h"
#include "backend/kernel_compiler/common_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseApplyFtrlInputSize = 5;

template <typename T>
void ComputeFtrl(MultiThreadComputeParams<T> *input_params, size_t start, size_t end) {
  MS_EXCEPTION_IF_NULL(input_params);
  auto var = input_params->var_;
  auto accum = input_params->accum_;
  auto linear = input_params->linear_;
  const auto lr = input_params->lr_;
  const auto l1 = input_params->l1_;
  const auto l2_plus = 2 * input_params->l2_;
  const auto lr_power = input_params->lr_power_;
  const auto unique_sparse_grad = input_params->sparse_grad_;
  const auto var_first_dim_size = input_params->var_first_dim_size_;
  const auto var_outer_dim_size = input_params->var_outer_dim_size_;
  for (size_t i = start; i < end; ++i) {
    T index = unique_sparse_grad.indices_[i];
    if (index < 0 || LongToSize(index) >= var_first_dim_size) {
      MS_LOG(EXCEPTION) << "Index " << index << " in indices is out of range after unique process";
    }
    
    size_t start_index = var_outer_dim_size * index;
    size_t end_index = start_index + var_outer_dim_size;
    size_t j = start_index;
    size_t k = var_outer_dim_size * i;

#ifdef ENABLE_AVX_    
    constexpr size_t C8NUM = 8;
    size_t c8 = (end_index - start_index) / C8NUM * C8NUM;

    float *summed_ptr = unique_sparse_grad_value_ + k;
    float *accum_ptr = accum + j;
    float *linear_ptr = linear + j;
    float *var_ptr = var + j;

    __m256 lr_r = _mm256_set1_ps(lr);
    for (; j < c8; j += C8NUM, k += C8NUM) {
      __m256 summed_r, accum_r, tmp_r1, tmp_r2, tmp_r3, y_r;
      summed_r = _mm256_loadu_ps(summed_ptr);
      tmp_r1 = _mm256_mul_ps(summed_r, summed_r);
      accum_r = _mm256_loadu_ps(accum_ptr);
      __m256 accum_new_r = _mm256_add_ps(tmp_r1, accum_r);
      __m256 linear_r = _mm256_loadu_ps(linear_ptr);
      if(lr_power == -0.5f) {
        y_r = _mm256_sqrt_ps(accum_new_r);
        tmp_r2 = _mm256_sub_ps(y_r, _mm256_sqrt_ps(accum_r));
        tmp_r3 = _mm256_div_ps(tmp_r2, _mm256_mul_ps(lr_r, _mm256_loadu_ps(var_ptr)));
        tmp_r2 = _mm256_add_ps(linear_r, _mm256_sub_ps(summed_r, tmp_r3));
        _mm256_storeu_ps(linear_ptr, tmp_r2);

      } else {
        y_r = _mm256_set_ps(std::pow(accum_ptr[0] + summed_ptr[0] * summed_ptr[0], -lr_power),
                            std::pow(accum_ptr[1] + summed_ptr[1] * summed_ptr[1], -lr_power),
                            std::pow(accum_ptr[2] + summed_ptr[2] * summed_ptr[2], -lr_power),
                            std::pow(accum_ptr[3] + summed_ptr[3] * summed_ptr[3], -lr_power),
                            std::pow(accum_ptr[4] + summed_ptr[4] * summed_ptr[4], -lr_power),
                            std::pow(accum_ptr[5] + summed_ptr[5] * summed_ptr[5], -lr_power),
                            std::pow(accum_ptr[6] + summed_ptr[6] * summed_ptr[6], -lr_power),
                            std::pow(accum_ptr[7] + summed_ptr[7] * summed_ptr[7], -lr_power));
        tmp_r1 = _mm256_set_ps(std::pow(accum_ptr[0], -lr_power), std::pow(accum_ptr[1], -lr_power),
                               std::pow(accum_ptr[2], -lr_power), std::pow(accum_ptr[3], -lr_power),
                               std::pow(accum_ptr[4], -lr_power), std::pow(accum_ptr[5], -lr_power),
                               std::pow(accum_ptr[6], -lr_power), std::pow(accum_ptr[7], -lr_power));
        y_r = _mm256_set1_ps(1.0f);
        tmp_r1 = _mm256_set1_ps(1.0f);
        tmp_r2 = _mm256_sub_ps(y_r, tmp_r1);
        // var_r = _mm256_loadu_ps(var_ptr);
        tmp_r3 = _mm256_div_ps(tmp_r2, _mm256_mul_ps(lr_r, _mm256_loadu_ps(var_ptr)));
        tmp_r1 = _mm256_add_ps(linear_r, _mm256_sub_ps(summed_r, tmp_r3));
        _mm256_storeu_ps(linear_ptr, tmp_r1);
      }
      _mm256_storeu_ps(accum_ptr, accum_new_r);

      // sign(linear)
      tmp_r1 = _mm256_setzero_ps();
      tmp_r2 = _mm256_and_ps(_mm256_cmp_ps(linear_r, tmp_r2, _CMP_GT_OS), _mm256_set1_ps(1.0f));
      tmp_r3 = _mm256_and_ps(_mm256_cmp_ps(linear_r, tmp_r2, _CMP_LT_OS), _mm256_set1_ps(-1.0f));
      tmp_r1 = _mm256_or_ps(tmp_r2, tmp_r3);

      tmp_r2 = _mm256_set1_ps(l1);
      tmp_r3 = _mm256_mul_ps(tmp_r1, tmp_r2);
      tmp_r1 = _mm256_sub_ps(tmp_r3, linear_r);  // x

      tmp_r2 = _mm256_div_ps(y_r, lr_r);
      tmp_r3 = _mm256_add_ps(tmp_r2, _mm256_set1_ps(l2_plus)); // y

      __m256 sign_bit = _mm256_set1_ps(-0.0f);
      tmp_r2 = _mm256_andnot_ps(sign_bit, linear_r);  // std::fabs(linear[j])
      __m256 mask_r = _mm256_cmp_ps(tmp_r2, _mm256_set1_ps(l1), _CMP_GE_OS);
      tmp_r2 = _mm256_blendv_ps(_mm256_div_ps(tmp_r1, tmp_r3), _mm256_set1_ps(0.0f), mask_r);
      _mm256_storeu_ps(var_ptr, tmp_r2);

      summed_ptr += C8NUM;
      accum_ptr += C8NUM;
      linear_ptr += C8NUM;
      var_ptr += C8NUM;
    }

#endif
    
    for (/*size_t j = start_index, k = var_outer_dim_size * i*/ ; j < end_index; ++j, ++k) {
      auto summed_grad = unique_sparse_grad.value_[k];
      auto accum_new = accum[j] + summed_grad * summed_grad;
      float y;
      if (lr_power == -0.5) {
        y = std::sqrt(accum_new);
        linear[j] += summed_grad - (y - std::sqrt(accum[j])) / lr * var[j];
      } else {
        y = std::pow(accum_new, -lr_power);
        linear[j] += summed_grad - (y - std::pow(accum[j], -lr_power)) / lr * var[j];
      }
      accum[j] = accum_new;
      auto x = Sign(linear[j]) * l1 - linear[j];
      y = y / lr + l2_plus;

      var[j] = std::fabs(linear[j]) > l1 ? x / y : 0;
    }
  }
}
}  // namespace

template <typename T>
void SparseApplyFtrlCPUKernel::InitWorkspaceSize() {
  (void)workspace_size_list_.emplace_back(indices_size_ * var_outer_dim_size_ * sizeof(float));
  (void)workspace_size_list_.emplace_back(indices_size_ * sizeof(T));
  (void)workspace_size_list_.emplace_back(indices_size_ * var_outer_dim_size_ * sizeof(float));
  (void)workspace_size_list_.emplace_back(indices_size_ * sizeof(T));
}

void SparseApplyFtrlCPUKernel::InitInputOutputSize(const CNodePtr &kernel_node) {
  CPUKernel::InitInputOutputSize(kernel_node);
  if (indices_data_type_ == kNumberTypeInt32) {
    InitWorkspaceSize<int>();
  } else {
    InitWorkspaceSize<int64_t>();
  }
}

void SparseApplyFtrlCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> var_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  std::vector<size_t> accum_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  std::vector<size_t> linear_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 2);
  std::vector<size_t> grad_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 3);
  std::vector<size_t> indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 4);
  if (!IsSameShape(var_shape, accum_shape)) {
    MS_LOG(EXCEPTION) << "var and accum should have the same shape";
  }
  if (!IsSameShape(var_shape, linear_shape)) {
    MS_LOG(EXCEPTION) << "var and linear should have the same shape";
  }
  if (var_shape.empty()) {
    MS_LOG(EXCEPTION) << "var must be at least 1D";
  }
  var_first_dim_size_ = var_shape[0];
  for (size_t i = 1; i < var_shape.size(); ++i) {
    if (var_shape[i] != grad_shape[i]) {
      MS_LOG(EXCEPTION) << "The shape of var and grad must equal in dimension " << i;
    }
    var_outer_dim_size_ *= var_shape[i];
  }
  if (indices_shape.size() != 1) {
    MS_LOG(EXCEPTION) << "Indices must be a 1D vector!";
  }
  indices_size_ = indices_shape[0];
  if (grad_shape[0] != indices_size_) {
    MS_LOG(EXCEPTION) << "The first dimension of grad shape must be equal to indices";
  }
  lr_ = AnfAlgo::GetNodeAttr<float>(kernel_node, "lr");
  if (lr_ <= 0) {
    MS_LOG(EXCEPTION) << "lr should be a positive scalar";
  }
  l1_ = AnfAlgo::GetNodeAttr<float>(kernel_node, "l1");
  if (l1_ < 0) {
    MS_LOG(EXCEPTION) << "l1 should be a non-negative scalar";
  }
  l2_ = AnfAlgo::GetNodeAttr<float>(kernel_node, "l2");
  if (l2_ < 0) {
    MS_LOG(EXCEPTION) << "l2 should be a non-negative scalar";
  }
  lr_power_ = AnfAlgo::GetNodeAttr<float>(kernel_node, "lr_power");
  if (lr_power_ > 0) {
    MS_LOG(EXCEPTION) << "lr_power should be a non-positive scalar";
  }
  indices_data_type_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 4);
}

template <typename T>
void SparseApplyFtrlCPUKernel::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &workspace) const {
  auto var = reinterpret_cast<float *>(inputs[0]->addr);
  auto accum = reinterpret_cast<float *>(inputs[1]->addr);
  auto linear = reinterpret_cast<float *>(inputs[2]->addr);
  auto grad = reinterpret_cast<float *>(inputs[3]->addr);
  auto indices = reinterpret_cast<T *>(inputs[4]->addr);
  auto new_grad = reinterpret_cast<float *>(workspace[0]->addr);
  auto new_indices = reinterpret_cast<T *>(workspace[1]->addr);
  auto workspace_grad = reinterpret_cast<float *>(workspace[2]->addr);
  auto workspace_indices = reinterpret_cast<T *>(workspace[3]->addr);

  SparseGradient<T> unique_sparse_grad({new_grad, new_indices, indices_size_});
  SparseGradient<T> workspace_sparse_grad({workspace_grad, workspace_indices, indices_size_});
  SparseGradient<T> input_sparse_grad({grad, indices, indices_size_});
  ReduceSparseGradientParam<T> param;
  param.input_grad_ = &input_sparse_grad;
  param.workspace_grad_ = &workspace_sparse_grad;
  param.output_grad_ = &unique_sparse_grad;
  param.max_index_ = var_first_dim_size_;
  param.value_stride_ = var_outer_dim_size_;
  BucketReduceSparseGradient(param);

  MultiThreadComputeParams<T> input_params;
  input_params.var_ = var;
  input_params.accum_ = accum;
  input_params.linear_ = linear;
  input_params.lr_ = lr_;
  input_params.l1_ = l1_;
  input_params.l2_ = l2_;
  input_params.lr_power_ = lr_power_;
  input_params.sparse_grad_ = unique_sparse_grad;
  input_params.var_first_dim_size_ = var_first_dim_size_;
  input_params.var_outer_dim_size_ = var_outer_dim_size_;
  MultiThreadCompute<T>(ComputeFtrl<T>, &input_params, unique_sparse_grad.indices_size_);
}

bool SparseApplyFtrlCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &workspace,
                                      const std::vector<kernel::AddressPtr> & /*outputs*/) {
  if (inputs.size() < kSparseApplyFtrlInputSize) {
    MS_LOG(EXCEPTION) << "error input output size!";
  }

  if (indices_data_type_ == kNumberTypeInt32) {
    LaunchKernel<int>(inputs, workspace);
  } else {
    LaunchKernel<int64_t>(inputs, workspace);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
