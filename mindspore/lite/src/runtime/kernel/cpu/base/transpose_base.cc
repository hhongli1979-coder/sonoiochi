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
#include "src/runtime/kernel/cpu/base/transpose_base.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
namespace {
const std::vector<int> kPermOpt = {0, 2, 1};
const std::set<std::string> remove_transpose_stride_slice_list = {
  "Concat_104_post", "Add_110_pre1",    // 1
  "Concat_124_post", "Conv_130_pre_0",  // 2
  "Concat_147_post", "Conv_153_pre_0",  // 3
  "Concat_170_post", "Conv_176_pre_0",  // 4
  "Concat_278_post", "Conv_284_pre_0",  // 5
  "Concat_322_post", "Conv_328_pre_0",  // 6
  "Concat_388_post", "Conv_394_pre_0"   // 7
};

const std::set<std::string> remove_transpose_shape_list = {
  "BatchNormalization_45_post",  // 1
  "BatchNormalization_285_post"  // 2
};

const std::set<std::string> remove_transpose_stride_slice_shape_list = {
  "Concat_74_post",  "GlobalAveragePool_86_pre_0",  "GlobalAveragePool_86_post",
  "Concat_193_post", "GlobalAveragePool_205_pre_0", "GlobalAveragePool_205_post",
  "Concat_235_post", "GlobalAveragePool_247_pre_0", "GlobalAveragePool_247_post",
  "Concat_345_post", "GlobalAveragePool_357_pre_0", "GlobalAveragePool_357_post",
  "Concat_411_post", "GlobalAveragePool_423_pre_0", "GlobalAveragePool_423_post",
};

const std::set<std::string> remove_pooling_transpose_list = {
  "GlobalAveragePool_52_post",  // 1
  "GlobalAveragePool_292_post"  // 2
};

// this remove list is forming a ring
const std::set<std::string> remove_transpose_strided_slice_branch_list1 = {
  "Concat_223_post", "Conv_229_pre_0", "Concat_265_post", "Conv_272_pre_0", "Conv_451_pre_0"  // 1
};

// this remove list is forming a ring
const std::set<std::string> remove_transpose_strided_slice_branch_list2 = {
  "Concat_134_post", "BatchNormalization_117_post",
  "Conv_141_pre_0",  "Concat_157_post",
  "Conv_164_pre_0",  "Concat_180_post",
  "Conv_187_pre_0"};

// this remove list is forming a ring
const std::set<std::string> remove_transpose_strided_slice_branch_list3 = {
  "Concat_310_post", "Conv_316_pre_0",  "Concat_332_post", "Conv_339_pre_0",  "Concat_375_post",
  "Conv_382_pre_0",  "Concat_398_post", "Conv_405_pre_0",  "Concat_441_post", "Conv_448_pre_0",
};

const std::set<std::string> remove_transpose_strided_slice_branch_list = {
  // "Mul_65_pre1",
  // "Conv_100_pre_0",
  // "Conv_219_pre_0",
  // "Conv_261_pre_0",
  // "Mul_305_pre1",
  // "Conv_371_pre_0",
  // "Conv_437_pre_0",
  // "Resize_490_post"
};
}  // namespace

int TransposeImpl(void *kernel, int task_id, float lhs_scale, float rhs_scale) {
  auto transpose = reinterpret_cast<TransposeBaseCPUKernel *>(kernel);
  auto ret = transpose->DoTransposeMultiThread(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TransposeImpl Run error task_id[" << task_id << "] error_code[" << ret << "]";
  }
  return ret;
}

int TransposeBaseCPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), C2NUM);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);

  if (remove_transpose_stride_slice_list.find(name_) != remove_transpose_stride_slice_list.end() ||
      remove_transpose_shape_list.find(name_) != remove_transpose_shape_list.end() ||
      remove_pooling_transpose_list.find(name_) != remove_pooling_transpose_list.end() ||
      remove_transpose_strided_slice_branch_list1.find(name_) != remove_transpose_strided_slice_branch_list1.end() ||
      remove_transpose_strided_slice_branch_list2.find(name_) != remove_transpose_strided_slice_branch_list2.end() ||
      remove_transpose_strided_slice_branch_list3.find(name_) != remove_transpose_strided_slice_branch_list3.end() ||
      remove_transpose_stride_slice_shape_list.find(name_) != remove_transpose_stride_slice_shape_list.end()) {
    soft_copy_mode_ = true;
    // std::cerr << "\"" << name_ << "\" : true, shape = " << in_tensors_[FIRST_INPUT]->shape() << std::endl;
  } else {
    soft_copy_mode_ = false;
    // std::cerr << "\"" << name_ << "\" : false, shape = " << in_tensors_[FIRST_INPUT]->shape() << std::endl;
  }

  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int TransposeBaseCPUKernel::ReSize() {
  auto ret = ResetStatus();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Do transpose reset failed.";
    return ret;
  }
  is_valid_ = in_tensors_[FIRST_INPUT]->shape().size() == static_cast<size_t>(param_->num_axes_);
  if (!is_valid_) {
    return RET_OK;
  }
  ret = OptimizeShape();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Do transpose shape-opt failed.";
    return RET_ERROR;
  }
  is_valid_ = perm_.size() > C1NUM;
  if (!is_valid_) {
    return RET_OK;
  }
  opt_run_ = perm_.size() == C2NUM || perm_ == kPermOpt;
  if (opt_run_) {
    SetTransposeOptInfo();
    return RET_OK;
  }
  ret = ComputeOfflineInfo();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Do compute transpose offline info failed.";
    return ret;
  }
  return RET_OK;
}

int TransposeBaseCPUKernel::ResetStatus() {
  param_->num_axes_ = 0;
  if (in_tensors_.size() == C2NUM) {
    param_->num_axes_ = in_tensors_[SECOND_INPUT]->ElementsNum();
  }
  auto in_shape = in_tensors_[FIRST_INPUT]->shape();
  if (in_shape.size() > MAX_TRANSPOSE_DIM_SIZE) {
    MS_LOG(ERROR) << "input shape out of range.";
    return RET_ERROR;
  }
  int trans_nd[MAX_TRANSPOSE_DIM_SIZE] = {0, 2, 1};
  int *perm_data{nullptr};
  if (in_shape.size() != static_cast<size_t>(param_->num_axes_)) {
    perm_data = trans_nd;
    if (in_shape.size() == C3NUM && param_->num_axes_ == C4NUM) {
      param_->num_axes_ = C3NUM;
    }
    if (param_->num_axes_ == 0) {
      for (int i = 0; i < static_cast<int>(in_shape.size()); ++i) {
        trans_nd[i] = static_cast<int>(in_shape.size()) - 1 - i;
      }
      param_->num_axes_ = static_cast<int>(in_shape.size());
    }
  } else {
    MS_ASSERT(in_tensors_.size() == C2NUM);
    auto perm_tensor = in_tensors_.at(SECOND_INPUT);
    if (perm_tensor->data_type() != kNumberTypeInt32) {
      MS_LOG(ERROR) << "Unsupported type id: " << perm_tensor->data_type() << " of perm tensor.";
      return RET_ERROR;
    }
    perm_data = reinterpret_cast<int *>(perm_tensor->data());
    MSLITE_CHECK_PTR(perm_data);
  }
  MS_CHECK_TRUE_MSG(param_->num_axes_ <= MAX_TRANSPOSE_DIM_SIZE, RET_ERROR, "transpose perm is invalid.");
  for (int i = 0; i < param_->num_axes_; ++i) {
    param_->perm_[i] = perm_data[i];
  }
  return RET_OK;
}

int TransposeBaseCPUKernel::OptimizeShape() {
  auto in_shape = in_tensors_[0]->shape();
  for (int i = 0; i < param_->num_axes_; i++) {
    if (param_->perm_[i] < 0 || param_->perm_[i] >= param_->num_axes_) {
      MS_LOG(ERROR) << "Check perm failed.";
      return RET_ERROR;
    }
  }
  // first step, delete dimension where value is 1.
  std::vector<int> in_shape_temp;
  std::vector<int> perm_diff(in_shape.size(), 0);
  for (size_t i = 0; i < in_shape.size(); ++i) {
    if (in_shape[i] != 1) {
      in_shape_temp.push_back(in_shape[i]);
      continue;
    }
    for (size_t j = 0; j < in_shape.size(); ++j) {
      if (param_->perm_[j] < static_cast<int>(i)) {
        continue;
      }
      if (param_->perm_[j] == static_cast<int>(i)) {
        perm_diff[j] = static_cast<int>(i) + 1;
      } else {
        perm_diff[j] += 1;
      }
    }
  }
  std::vector<int> perm_temp;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    int diff = param_->perm_[i] - perm_diff[i];
    if (diff < 0) {
      continue;
    }
    perm_temp.push_back(diff);
  }
  MS_CHECK_TRUE_MSG(in_shape_temp.size() == perm_temp.size(), RET_ERROR, "Do transpose delete dimension failed.");

  // second step, fuse continuous dimension.
  size_t axis_num = in_shape_temp.size();
  std::vector<std::vector<int>> segments;
  for (size_t i = 0; i < axis_num;) {
    std::vector<int> segment{perm_temp[i]};
    ++i;
    for (; i < axis_num; ++i) {
      if (perm_temp[i] - 1 != perm_temp[i - 1]) {
        break;
      }
      segment.push_back(perm_temp[i]);
    }
    segments.push_back(segment);
  }
  in_shape_ = std::vector<int>(segments.size(), 1);
  perm_ = std::vector<int>(segments.size(), 0);
  for (size_t i = 0; i < segments.size(); ++i) {
    for (size_t j = 0; j < segments.size(); ++j) {
      perm_[i] += (segments[j].front() < segments[i].front() ? 1 : 0);
    }
    for (auto index : segments[i]) {
      MS_CHECK_FALSE(INT_MUL_OVERFLOW(in_shape_[perm_[i]], in_shape_temp[index]), RET_ERROR);
      in_shape_[perm_[i]] *= in_shape_temp[index];
    }
  }
  return RET_OK;
}

void TransposeBaseCPUKernel::SetTransposeOptInfo() {
  // now perm is [1, 0] or [0, 2, 1]
  if (perm_.size() == C2NUM) {
    opt_param_[FIRST_INPUT] = 1;
    opt_param_[SECOND_INPUT] = in_shape_.front();
    opt_param_[THIRD_INPUT] = in_shape_.back();
  } else {
    opt_param_[FIRST_INPUT] = in_shape_.front();
    opt_param_[SECOND_INPUT] = in_shape_[SECOND_INPUT];
    opt_param_[THIRD_INPUT] = in_shape_.back();
  }
}

int TransposeBaseCPUKernel::ComputeOfflineInfo() {
  param_->num_axes_ = static_cast<int>(in_shape_.size());
  MS_CHECK_TRUE_MSG(param_->num_axes_ >= C3NUM, RET_ERROR, "The func can run only under axis-num >= 3.");
  for (int i = 0; i < param_->num_axes_; ++i) {
    param_->perm_[i] = perm_[i];
    out_shape_[i] = in_shape_[perm_[i]];
  }
  param_->strides_[param_->num_axes_ - 1] = 1;
  param_->out_strides_[param_->num_axes_ - 1] = 1;
  param_->data_num_ = in_tensors_.front()->ElementsNum();
  for (int i = param_->num_axes_ - 2; i >= 0; i--) {
    param_->strides_[i] = in_shape_[i + 1] * param_->strides_[i + 1];
    param_->out_strides_[i] = out_shape_[i + 1] * param_->out_strides_[i + 1];
  }
  return RET_OK;
}

int TransposeBaseCPUKernel::CopyInputToOutput() {
  auto in_tensor = in_tensors().front();
  CHECK_NULL_RETURN(in_tensor);
  auto out_tensor = out_tensors().front();
  CHECK_NULL_RETURN(out_tensor);
  if (in_tensor->allocator() == nullptr || in_tensor->allocator() != out_tensor->allocator() ||
      in_tensor->allocator() != ms_context_->allocator || op_parameter_->is_train_session_) {
    CHECK_NULL_RETURN(out_tensor->data());
    CHECK_NULL_RETURN(in_tensor->data());
    MS_CHECK_FALSE(in_tensor->Size() == 0, RET_ERROR);
    if (in_tensor->data() != out_tensor->data()) {
      memcpy(out_tensor->data(), in_tensor->data(), in_tensor->Size());
    }
    return RET_OK;
  }

  out_tensor->FreeData();
  out_tensor->ResetRefCount();
  out_tensor->set_data(in_tensor->data());
  out_tensor->set_own_data(in_tensor->own_data());
  return RET_OK;
}

int TransposeBaseCPUKernel::SoftCopyInputToOutput() {
  auto input_tensor = in_tensors().front();
  CHECK_NULL_RETURN(input_tensor);
  auto output_tensor = out_tensors().front();
  CHECK_NULL_RETURN(output_tensor);

  if (input_tensor->allocator() == nullptr || input_tensor->allocator() != output_tensor->allocator() ||
      input_tensor->allocator() != ms_context_->allocator || /* runtime allocator */
      op_parameter_->is_train_session_) {
    CHECK_NULL_RETURN(output_tensor->data());
    CHECK_NULL_RETURN(input_tensor->data());
    MS_CHECK_FALSE(input_tensor->Size() == 0, RET_ERROR);
    auto size = input_tensor->Size();
    thread_num_ = MSMIN(static_cast<size_t>(op_parameter_->thread_num_), UP_DIV(size, 16384));  // PerThreadMin : 16384
    if (thread_num_ < 1) {
      thread_num_ = 1;
    }
    auto block_size = UP_DIV(size, thread_num_);
    thread_num_ = UP_DIV(size, block_size);
    auto input_data = static_cast<const uint8_t *>(input_tensor->data());
    auto output_data = static_cast<uint8_t *>(output_tensor->data());
    auto Copy = [input_data, output_data, size, block_size, this](void *, int task_id, float, float) {
      auto in_start = input_data + task_id * block_size;
      auto out_start = output_data + task_id * block_size;
      auto copy_size = block_size;
      if (task_id == (thread_num_ - 1)) {
        copy_size = size - task_id * block_size;
      }
      memcpy(out_start, in_start, copy_size);
      return RET_OK;
    };
    if (input_data != output_data) {
      if (thread_num_ == 1) {
        memcpy(output_data, input_data, size);
        return RET_OK;
      }
      return lite::ParallelLaunch(this->ms_context_, Copy, nullptr, thread_num_);
    }
    return RET_OK;
  }

  output_tensor->FreeData();
  output_tensor->ResetRefCount();
  output_tensor->set_data(input_tensor->data());
  output_tensor->set_own_data(input_tensor->own_data());
  return RET_OK;
}

int TransposeBaseCPUKernel::Run() {
  MS_ASSERT(in_tensors_.size() == C1NUM || in_tensors_.size() == C2NUM);
  MS_ASSERT(out_tensors_.size() == C1NUM);

  if (soft_copy_mode_) {
    return SoftCopyInputToOutput();
  }

  if (!is_valid_) {
    return CopyInputToOutput();
  }
  auto &in_tensor = in_tensors_.front();
  auto &out_tensor = out_tensors_.front();
  if (in_tensor == nullptr || out_tensor == nullptr) {
    MS_LOG(ERROR) << "Transpose input-tensor exist nullptr.";
    return RET_ERROR;
  }
  in_data_ = in_tensor->data();
  out_data_ = out_tensor->data();
  CHECK_NULL_RETURN(in_data_);
  CHECK_NULL_RETURN(out_data_);
  if (thread_num_ == 1) {
    return DoTransposeSingleThread();
  }
  return ParallelLaunch(this->ms_context_, TransposeImpl, this, thread_num_);
}
}  // namespace mindspore::kernel
