/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "frontend/parallel/ops_info/embedding_info.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/dynamic_creator.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "include/common/utils/parallel_context.h"
#if defined(__linux__) && defined(WITH_BACKEND)
#include "include/backend/distributed/embedding_cache/embedding_cache_utils.h"
#include "include/backend/distributed/ps/ps_cache/ps_data_prefetch.h"
#include "include/backend/distributed/ps/ps_context.h"
#endif

namespace mindspore {
namespace parallel {
constexpr char kNamePadding_idx[] = "padding_idx";
constexpr char kNameMax_norm[] = "max_norm";
constexpr char kNameNorm_type[] = "norm_type";
constexpr char kNameScale_grad_by_freq[] = "scale_grad_by_freq";
constexpr int64_t kPadding_idx_Index = 2;
constexpr int64_t kMax_norm_Index = 3;
constexpr int64_t kNorm_type_Index = 4;
constexpr int64_t kScale_grad_by_freq_Index = 5;
constexpr float kNorm_type = 2.0;

Status EmbeddingInfoEm::GetAttrs() {
MS_LOG(WARNING) << "Embedding: Last dim of param slice shape is not 32Byte aligned.";
auto padding_idx_input_ptr = input_value_[kPadding_idx_Index];
  if (!padding_idx_input_ptr->isa<None>()) {
    auto padding_idx = GetScalarValueFromInputsWithCheck<int64_t>(input_value_, name_, kNamePadding_idx);
    MS_LOG(ERROR) << "padding_idx must be none, but get " << padding_idx.value() << std::endl;
    return FAILED;
  }

  auto max_norm_input_ptr = input_value_[kMax_norm_Index];
  if (!max_norm_input_ptr->isa<None>()) {
    auto max_norm = GetScalarValueFromInputsWithCheck<float>(input_value_, name_, kNameMax_norm);
    MS_LOG(ERROR) << "max_norm must be none, but get " << max_norm.value() << std::endl;
    return FAILED;
  }

  auto norm_type_input_ptr = input_value_[kNorm_type_Index];
  if (!norm_type_input_ptr->isa<None>()) {
    auto norm_type = GetScalarValueFromInputsWithCheck<float>(input_value_, name_, kNameNorm_type);
    if (norm_type.value() != kNorm_type) {
      MS_LOG(ERROR) << "norm_type must be 2.0, but get " << norm_type.value() << std::endl;
      return FAILED;
    }
  }

  auto scale_grad_by_freq_input_ptr = input_value_[kScale_grad_by_freq_Index];
  if (!scale_grad_by_freq_input_ptr->isa<None>()) {
    auto scale_grad_by_freq = GetScalarValueFromInputsWithCheck<bool>(input_value_, name_, kNameScale_grad_by_freq);
    if (scale_grad_by_freq.value()) {
      MS_LOG(ERROR) << "scale_grad_by_freq must be False, but got " << (scale_grad_by_freq.value() ? "true" : "false")
                    << std::endl;
      return FAILED;
    }
  }
  if (attrs_.find(TARGET) != attrs_.end()) {
    target_ = GetStringAttr(TARGET);
  }
  if (name_.find(EMBEDDING_LOOKUP) != std::string::npos && target_ != CPU) {
    MS_LOG(ERROR) << name_ << ": must be set the cpu target";
    return FAILED;
  }
  size_t axis_index = 2;
  if (name_.find(INDEX_SELECT) != std::string::npos) {
    axis_index = 1;
  }
  MS_EXCEPTION_IF_NULL(input_value_[axis_index]);
  if (GetManualSplitAttr() != SUCCESS) {
    return FAILED;
  }
  if (std::find(inputs_shape_[1].begin(), inputs_shape_[1].end(), -1) != inputs_shape_[1].end()) {
    dynamic_shape_indices_ = true;
  }
#if defined(__linux__) && defined(WITH_BACKEND)
  if (ps::PsDataPrefetch::GetInstance().cache_enable()) {
    dynamic_shape_indices_ = true;
  }
#endif
  return SUCCESS;
}

Status ShardBatchAndAxisImplEm::InferBias() {
MS_LOG(WARNING) << "Embedding: Last dim of param slice shape is not 32Byte aligned.";
  CheckGlobalDeviceManager();
  int64_t rank = g_device_manager->rank_index_in_stage();
  auto input_shape = inputs_shape_.at(0);
  MS_EXCEPTION_IF_ZERO("param_strategy_[0]", param_strategy_[0]);
  slice_size_ = input_shape[0] / param_strategy_[0];
  bias_ = rank % param_strategy_[0] * slice_size_;
  MS_LOG(INFO) << name_ << ": Sharding batch and axis, the rank is " << rank << ", slice size is " << slice_size_
               << ", bias is " << bias_;
  return SUCCESS;
}


Status ShardAxisImplEm::InferBias() {
MS_LOG(WARNING) << "Embedding: Last dim of param slice shape is not 32Byte aligned.";
  CheckGlobalDeviceManager();
  int64_t rank = g_device_manager->rank_index_in_stage();
  auto input_shape = inputs_shape_.at(0);
  // params_size=1, axis=0
  if (input_shape.size() == 1) {
    MS_EXCEPTION_IF_ZERO("param_strategy_.at(0)", param_strategy_.at(0));
    slice_size_ = input_shape.at(0) / param_strategy_.at(0);
    // if repeated calculation, because the repeated num in the right of dev-matrix, so rank need to div repeated num
    if (repeated_calculation_num_ > 1) {
      if (repeated_num_in_dev_matrix_right_) {
        rank = rank / repeated_calculation_num_;
      } else {
        rank = rank % param_strategy_[0];
      }
    }
    bias_ = rank * slice_size_;
    return SUCCESS;
  }
  // params_size=2, axis=0
  if (input_shape.size() == 2) {
    MS_EXCEPTION_IF_ZERO("param_strategy_.at(0)", param_strategy_.at(0));
    MS_EXCEPTION_IF_ZERO("param_strategy_.at(1)", param_strategy_.at(1));
    slice_size_ = input_shape.at(0) / param_strategy_.at(0);
    // if repeated calculation, because the repeated num in the right of dev-matrix, so rank need to div repeated num
    if (repeated_calculation_num_ > 1) {
      if (repeated_num_in_dev_matrix_right_) {
        rank = rank / repeated_calculation_num_;
      } else {
        rank = rank % (param_strategy_[0] * param_strategy_[1]);
      }
    }
#if defined(__linux__) && defined(WITH_BACKEND)
    if (ps::PsDataPrefetch::GetInstance().cache_enable()) {
      if (ps::PSContext::instance()->enable_distributed_mindrt()) {
        bias_ = static_cast<int64_t>(embedding_cache_table_manager.cache_indices_lower_bound());
      }
      return SUCCESS;
    }
#endif
    bias_ = rank / param_strategy_.at(1) * slice_size_;
    return SUCCESS;
  }
  MS_LOG(ERROR) << name_ << ": Don't support params_size:" << input_shape.size() << " axis:" << axis_;
  return FAILED;
}


Status EmbeddingInfoEm::CheckStrategy(const StrategyPtr &strategy) {
MS_LOG(WARNING) << "Embedding: Last dim of param slice shape is not 32Byte aligned.";
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS) {
    return FAILED;
  }
  gather_util_ = nullptr;
  gather_mode_ = INVALID;

  // param slice shape preferably 32Byte aligned
  auto param_shape = inputs_shape_[1];
  auto input_dim = strategy->GetInputDim();
  auto param_strategy = input_dim[1];
  auto indices_strategy = input_dim[0];
  MS_LOG(INFO) << name_ << ": the indices shape is " << inputs_shape_[1] << ", the strategy is " << input_dim[1];
  MS_EXCEPTION_IF_ZERO("param_strategy.at(param_strategy.size() - 1)", param_strategy.at(param_strategy.size() - 1));
  auto slice_shape = param_shape.at(param_shape.size() - 1) / param_strategy.at(param_strategy.size() - 1);
  if ((target_ != CPU) && (slice_shape % 8 != 0) && (slice_shape != 1)) {
    MS_LOG(WARNING) << "Embedding: Last dim of param slice shape is not 32Byte aligned.";
  }

  // get the embedding mode, and choose the the corresponding implementation
  gather_mode_ = GetGatherMode(param_strategy, indices_strategy);
  switch (gather_mode_) {
    case BATCH: {
      gather_util_ = std::make_shared<BatchImplEm>(name_, inputs_shape_clone_, outputs_shape_clone_);
      auto batch_util = std::dynamic_pointer_cast<BatchImplEm>(gather_util_);
      batch_util->set_batch_dims(batch_dims_);
      break;
    }
    case NORMAL:
      gather_util_ = std::make_shared<NormalImplEm>(name_, inputs_shape_clone_, outputs_shape_clone_);
      break;
    case MANUAL: {
      gather_util_ = MakeManualUtil();
      auto manual_util = std::dynamic_pointer_cast<ManualImplEm>(gather_util_);
      manual_util->set_param_split_shapes(param_split_shapes_);
      manual_util->set_index_offsets(index_offsets_);
      manual_util->set_attrs(attrs_);
      manual_util->set_target(target_);
      manual_util->set_replace_op_name(replace_op_name_);
      break;
    }
    case SHARD_BATCH_AXIS_AND_SP: {
      gather_util_ = std::make_shared<ShardBatchAxisAndSpImplEm>(name_, inputs_shape_clone_, outputs_shape_clone_);
      auto shard_batch_axis_and_sp_util = std::dynamic_pointer_cast<ShardBatchAxisAndSpImplEm>(gather_util_);
      shard_batch_axis_and_sp_util->set_target(target_);
      shard_batch_axis_and_sp_util->set_dynamic_shape_indices(dynamic_shape_indices_);
      shard_batch_axis_and_sp_util->set_attrs(attrs_);
      shard_batch_axis_and_sp_util->set_replace_op_name(replace_op_name_);
      shard_batch_axis_and_sp_util->set_axis_split_forward_allreduce(
        true);  // Sharding batch axis and sp, and the forward use allreduce
      break;
    }
    case SHARD_BATCH_AND_AXIS: {
      gather_util_ = std::make_shared<ShardBatchAndAxisImplEm>(name_, inputs_shape_clone_, outputs_shape_clone_);
      auto shard_batch_and_axis_util = std::dynamic_pointer_cast<ShardBatchAndAxisImplEm>(gather_util_);
      shard_batch_and_axis_util->set_target(target_);
      shard_batch_and_axis_util->set_dynamic_shape_indices(dynamic_shape_indices_);
      shard_batch_and_axis_util->set_attrs(attrs_);
      shard_batch_and_axis_util->set_replace_op_name(replace_op_name_);
      shard_batch_and_axis_util->set_axis_split_forward_allreduce(
        true);  // Sharding batch and axis, and the forward use allreduce
      break;
    }
    case SHARD_AXIS_0_DYNAMIC:
    case SHARD_AXIS_0_STATIC: {
      gather_util_ = std::make_shared<ShardAxisImplEm>(name_, inputs_shape_clone_, outputs_shape_clone_);
      auto shard_axis_util = std::dynamic_pointer_cast<ShardAxisImplEm>(gather_util_);
      shard_axis_util->set_target(target_);
      shard_axis_util->set_dynamic_shape_indices(dynamic_shape_indices_);
      shard_axis_util->set_attrs(attrs_);
      shard_axis_util->set_replace_op_name(replace_op_name_);
      shard_axis_util->set_assigned_parallel(is_assigned_parallel_);
      break;
    }
    default:
      MS_LOG(ERROR) << name_ << ": invalid embedding mode: " << gather_mode_;
      return FAILED;
  }

  gather_util_->set_dynamic_shape_flag(dynamic_shape_flag_);
  gather_util_->set_inputs_divisor(inputs_divisor_);
  gather_util_->set_outputs_divisor(outputs_divisor_);

  gather_util_->DivisorsReplaceShapes();
  if (gather_util_->CheckStrategy(param_strategy, indices_strategy) != SUCCESS) {
    return FAILED;
  }
  gather_util_->ResumeShapes();

  gather_util_->set_param_strategy(param_strategy);
  gather_util_->set_indices_strategy(indices_strategy);
  gather_util_->set_gather_mode(gather_mode_);

  repeated_num_in_dev_matrix_right_ = gather_util_->repeated_num_in_dev_matrix_right();  // set the base class member

  return SUCCESS;
}

REGISTER(EmbeddingInfoEm);
}  // namespace parallel
}  // namespace mindspore