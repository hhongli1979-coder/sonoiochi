/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
Status EmbeddingInfo::GetAttrs() {
  if (attrs_.find(TARGET) != attrs_.end()) {
    target_ = GetStringAttr(TARGET);
  }
  std::optional<float> padding_idx = std::nullopt;
  auto padding_idx_iter = attrs_.find("padding_idx");
  if (padding_idx_iter != attrs_.end()) {
    padding_idx = GetValue<float>(padding_idx_iter->second);
  }

  std::optional<float> max_norm = std::nullopt;
  auto max_norm_iter = attrs_.find("max_norm");
  if (max_norm_iter != attrs_.end()) {
    max_norm = GetValue<float>(max_norm_iter->second);
  }

  float norm_type = 2.0f;
  auto norm_type_iter = attrs_.find("norm_type");
  if (norm_type_iter != attrs_.end()) {
    norm_type = GetValue<float>(norm_type_iter->second);
  }

  bool scale_grad_by_freq = false;
  auto scale_grad_by_freq_iter = attrs_.find("scale_grad_by_freq");
  if (scale_grad_by_freq_iter != attrs_.end()) {
    scale_grad_by_freq = GetValue<bool>(scale_grad_by_freq_iter->second);
  }

  if (padding_idx != -1) {
    MS_LOG(ERROR) << name_ << ": padding_idx must be none";
    return FAILED;
  }
  if (max_norm != -1) {
    MS_LOG(ERROR) << name_ << ": max_norm must be none";
    return FAILED;
  }
  if (norm_type != 2.0f) {
    MS_LOG(ERROR) << name_ << ": norm_type must be 2.0";
    return FAILED;
  }
  if (scale_grad_by_freq) {
    MS_LOG(ERROR) << name_ << ": scale_grad_by_freq must be false";
    return FAILED;
  }
  if (name_.find(EMBEDDING_LOOKUP) != std::string::npos && target_ != CPU) {
    MS_LOG(ERROR) << name_ << ": must be set the cpu target";
    return FAILED;
  }

  axis_ = 0;
  size_t axis_index = 2;
  if (name_.find(INDEX_SELECT) != std::string::npos) {
    axis_index = 1;
  }
  MS_EXCEPTION_IF_NULL(input_value_[axis_index]);
  if (GetManualSplitAttr() != SUCCESS) {
    return FAILED;
  }
  GetBatchDims();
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
REGISTER(EmbeddingInfo);
}  // namespace parallel
}  // namespace mindspore
