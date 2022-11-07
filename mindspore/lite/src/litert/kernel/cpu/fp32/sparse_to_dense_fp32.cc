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
#include "src/litert/kernel/cpu/fp32/sparse_to_dense_fp32.h"
#include <vector>
#include <limits>
#include "include/errorcode.h"
#include "nnacl/fp32/sparse_to_dense_fp32.h"
#include "schema/ops_generated.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SparseToDense;

namespace mindspore::kernel {
namespace {
constexpr size_t kSparseIndicesIndex = 0;
constexpr size_t kOutputShapeIndex = 1;
constexpr size_t kSparseValuesIndex = 2;
constexpr size_t kDefaultValuesIndex = 3;
constexpr size_t kSparseToDenseInputSize = 4;
constexpr size_t kSparseToDenseOutputSize = 1;
}  // namespace
int SparseToDenseCPUKernel::Prepare() {
  MS_CHECK_TRUE_RET(in_tensors_.size() == kSparseToDenseInputSize, RET_ERROR);
  MS_CHECK_TRUE_RET(out_tensors_.size() == kSparseToDenseOutputSize, RET_ERROR);
  auto &sparse_indices_input = in_tensors_[kSparseIndicesIndex];
  auto &output_shape_input = in_tensors_[kOutputShapeIndex];
  auto &sparse_values_input = in_tensors_[kSparseValuesIndex];
  auto &default_values_input = in_tensors_[kDefaultValuesIndex];

  CHECK_NULL_RETURN(sparse_indices_input);  // arg: sparse_indices
  CHECK_NULL_RETURN(output_shape_input);    // arg: output_shape
  CHECK_NULL_RETURN(sparse_values_input);   // arg: sparse_values
  CHECK_NULL_RETURN(default_values_input);  // arg: default_value

  auto indices_type = sparse_indices_input->data_type();
  MS_CHECK_TRUE_RET((indices_type == kNumberTypeInt32) || (indices_type == kNumberTypeInt64), RET_ERROR);
  MS_CHECK_TRUE_RET(output_shape_input->data_type() == sparse_indices_input->data_type(), RET_ERROR);
  MS_CHECK_TRUE_RET(output_shape_input->shape().size() == C1NUM, RET_ERROR);
  MS_CHECK_TRUE_RET(sparse_values_input->shape().size() == C1NUM, RET_ERROR);
  MS_CHECK_TRUE_RET(default_values_input->data_type() == sparse_values_input->data_type(), RET_ERROR);

  CHECK_NULL_RETURN(out_tensors_[kOutputIndex]);
  sparse_values_ = sparse_values_input->data();
  if (!sparse_values_) {
    MS_LOG(INFO) << "Sparse values is empty, op" << op_parameter_->name_;
  }
  param_->is_scalar = sparse_values_input->ElementsNum() == C1NUM ? true : false;

  default_value_ = default_values_input->data();
  CHECK_NULL_RETURN(default_value_);
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int SparseToDenseCPUKernel::ReSize() {
  auto &sparse_values_input = in_tensors_[kSparseValuesIndex];
  auto sparse_data_type = sparse_values_input->data_type();
  if (sparse_data_type != kNumberTypeFloat16 && sparse_data_type != kNumberTypeFloat32 &&
      sparse_data_type != kNumberTypeInt32 && sparse_data_type != kNumberTypeInt64) {
    MS_LOG(ERROR) << sparse_values_input->tensor_name() << " data type " << sparse_data_type << " is not support.";
    return RET_ERROR;
  }
  auto output = out_tensors_[kOutputIndex];
  int output_dim = static_cast<int>(output->shape().size());
  MS_CHECK_TRUE_MSG(output_dim <= DIMENSION_4D, RET_ERROR, "output_dim should <= 4");

  int expand_shape[4] = {1, 1, 1, 1};
  for (int i = 0; i < DIMENSION_4D; i++) {
    int pad_dims = DIMENSION_4D - output_dim;
    expand_shape[i] = i >= pad_dims ? output->DimensionSize(i - pad_dims) : 1;
  }
  param_->output_stride[DIMENSION_0D] =
    expand_shape[DIMENSION_1D] * expand_shape[DIMENSION_2D] * expand_shape[DIMENSION_3D];
  param_->output_stride[DIMENSION_1D] = expand_shape[DIMENSION_2D] * expand_shape[DIMENSION_3D];
  param_->output_stride[DIMENSION_2D] = expand_shape[DIMENSION_3D];
  return RET_OK;
}

int SparseToDenseCPUKernel::SetDefaultValue(int task_id) {
  void *output_data = out_tensors_[kOutputIndex]->data();
  CHECK_NULL_RETURN(output_data);
  int ret = 0;
  auto output_data_type = out_tensors_[kOutputIndex]->data_type();
  if (output_data_type == kNumberTypeFloat16) {
    ret = SparseToDenseSetDefault(output_data, default_value_, sizeof(int16_t), param_, task_id);
  } else if (output_data_type == kNumberTypeFloat32 || output_data_type == kNumberTypeInt32) {
    ret = SparseToDenseSetDefault(output_data, default_value_, sizeof(int32_t), param_, task_id);
  } else if (output_data_type == kNumberTypeInt64) {
    ret = SparseToDenseSetDefault(output_data, default_value_, sizeof(int64_t), param_, task_id);
  }
  return ret;
}

int SparseToDenseCPUKernel::DoExcute(int task_id) {
  if (indices_vec_ == nullptr || sparse_values_ == nullptr) {
    return RET_OK;
  }
  void *output_data = out_tensors_[kOutputIndex]->data();
  CHECK_NULL_RETURN(output_data);
  int ret = 0;
  auto output_data_type = out_tensors_[kOutputIndex]->data_type();
  if (output_data_type == kNumberTypeFloat16) {
    ret = SparseToDense(indices_vec_, sparse_values_, output_data, sizeof(int16_t), param_, task_id);
  } else if (output_data_type == kNumberTypeFloat32 || output_data_type == kNumberTypeInt32) {
    ret = SparseToDense(indices_vec_, sparse_values_, output_data, sizeof(int32_t), param_, task_id);
  } else if (output_data_type == kNumberTypeInt64) {
    ret = SparseToDense(indices_vec_, sparse_values_, output_data, sizeof(int64_t), param_, task_id);
  }
  return ret;
}

int SparseToDenseSetDefaultRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto kernel = reinterpret_cast<SparseToDenseCPUKernel *>(cdata);
  auto ret = kernel->SetDefaultValue(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "SparseToDenseRun error task_id[" << task_id << "] error_code[" << ret << "]";
  }
  return ret;
}

int SparseToDenseRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto kernel = reinterpret_cast<SparseToDenseCPUKernel *>(cdata);
  auto ret = kernel->DoExcute(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "SparseToDenseRun error task_id[" << task_id << "] error_code[" << ret << "]";
  }
  return ret;
}

int SparseToDenseCPUKernel::GenerateIndices() {
  auto input0 = in_tensors_[kInputIndex];
  param_->index_num = input0->DimensionSize(DIMENSION_0D);
  param_->output_num = out_tensors_[kOutputIndex]->ElementsNum();
  if (param_->index_num == 0) {
    MS_LOG(INFO) << "Indices dim 0 is zero";
    return RET_OK;
  }

  if (SIZE_MUL_OVERFLOW(static_cast<size_t>(param_->index_num), sizeof(int) * DIMENSION_4D)) {
    MS_LOG(ERROR) << "Input dim is invalid, dim: " << param_->index_num;
    return RET_ERROR;
  }
  indices_vec_ = static_cast<int *>(
    ms_context_->allocator->Malloc(static_cast<size_t>(param_->index_num) * sizeof(int) * DIMENSION_4D));
  if (indices_vec_ == nullptr) {
    MS_LOG(ERROR) << "Malloc failed.";
    return RET_ERROR;
  }
  int *sparse_indices = static_cast<int *>(input0->data());
  CHECK_NULL_RETURN(sparse_indices);

  auto input0_shape = input0->shape();
  size_t index_dim = input0_shape.size();
  switch (index_dim) {
    case 0:
    case 1: {
      for (int i = 0; i < param_->index_num; i++) {
        for (int j = 0; j < DIMENSION_4D; j++) {
          indices_vec_[i * DIMENSION_4D + j] = j >= DIMENSION_3D ? sparse_indices[i] : 0;
        }
      }
      break;
    }
    case 2: {
      int real_dims = input0_shape.at(1);
      MS_CHECK_TRUE_MSG(real_dims <= DIMENSION_4D, RET_ERROR, "shape invalid.");
      for (int i = 0; i < param_->index_num; i++) {
        for (int j = 0; j < DIMENSION_4D; j++) {
          int pad_dims = DIMENSION_4D - real_dims;
          indices_vec_[i * DIMENSION_4D + j] = j >= pad_dims ? sparse_indices[i * real_dims + j - pad_dims] : 0;
        }
      }
      break;
    }
    default: {
      MS_LOG(ERROR) << "Indices dimensions is " << index_dim << ", which must be 0, 1 or 2";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SparseToDenseCPUKernel::Run() {
  auto ret = GenerateIndices();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Generate Indices failed.";
    FreeRunBuff();
    return RET_ERROR;
  }
  // int SparseToDenseSetDefault(float *output, float default_value, SparseToDenseParameter *param, int task_id)
  ret = ParallelLaunch(this->ms_context_, SparseToDenseSetDefaultRun, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "SparseToDenseRun error: error_code[" << ret << "]";
    FreeRunBuff();
    return ret;
  }
  ret = ParallelLaunch(this->ms_context_, SparseToDenseRun, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "SparseToDenseRun error: error_code[" << ret << "]";
  }
  FreeRunBuff();
  return ret;
}

void SparseToDenseCPUKernel::FreeRunBuff() {
  if (indices_vec_ != nullptr) {
    ms_context_->allocator->Free(indices_vec_);
    indices_vec_ = nullptr;
  }
}

REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_SparseToDense, LiteKernelCreator<SparseToDenseCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_SparseToDense, LiteKernelCreator<SparseToDenseCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_SparseToDense, LiteKernelCreator<SparseToDenseCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeInt64, PrimitiveType_SparseToDense, LiteKernelCreator<SparseToDenseCPUKernel>)
}  // namespace mindspore::kernel
