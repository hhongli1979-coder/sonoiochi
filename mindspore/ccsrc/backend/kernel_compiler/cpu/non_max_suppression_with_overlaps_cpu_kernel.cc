/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "backend/kernel_compiler/cpu/non_max_suppression_with_overlaps_cpu_kernel.h"
#include <deque>
#include <queue>
#include "Eigen/Core"
#include "backend/kernel_compiler/common_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "unsupported/Eigen/CXX11/Tensor"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kNonMaxSuppressionWithOverlapsInputsNum = 5;
constexpr size_t kNonMaxSuppressionWithOverlapsOutputsNum = 1;
constexpr size_t kOverlapsRank = 2;
}  // namespace

void NonMaxSuppressionWithOverlapsCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  auto overlaps_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  auto scores_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  auto overlaps_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto scores_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  auto max_output_size_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 2);
  auto overlap_threshold_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 3);
  auto score_threshold_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 4);
  if (overlaps_dtype_ != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "The dtype of input[0] overlaps must be float.";
  }
  if (scores_dtype_ != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "The dtype of input[1] scores must be float.";
  }
  if (max_output_size_dtype_ != kNumberTypeInt32) {
    MS_LOG(ERROR) << "The dtype of input[2] max_output_size must be int.";
  }
  if (overlap_threshold_dtype_ != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "The dtype of input[3] overlap_threshold must be float.";
  }
  if (score_threshold_dtype_ != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "The dtype of input[4] score_threshold must be float.";
  }

  if (overlaps_shape[0] != overlaps_shape[1]) {
    MS_LOG(ERROR) << "The input dim size of overlaps must be squared.";
  }
  num_boxes_ = overlaps_shape[0];
  if (scores_shape[0] != overlaps_shape[0]) {
    MS_LOG(ERROR) << "The len of scores must be equal to the number of boxes.";
  }
  node_wpt_ = kernel_node;
}

bool NonMaxSuppressionWithOverlapsCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                    const std::vector<kernel::AddressPtr> &workspace,
                                                    const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kNonMaxSuppressionWithOverlapsInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kNonMaxSuppressionWithOverlapsOutputsNum, kernel_name_);

  Eigen::TensorMap<Eigen::Tensor<float, kOverlapsRank, Eigen::RowMajor>> overlaps_map(
    reinterpret_cast<float *>(inputs[0]->addr), num_boxes_, num_boxes_);
  std::vector<float> scores_data(num_boxes_);
  std::copy_n(reinterpret_cast<float *>(inputs[1]->addr), num_boxes_, scores_data.begin());
  auto max_output_size_ = *reinterpret_cast<int32_t *>(inputs[2]->addr);
  auto overlap_threshold = *reinterpret_cast<float *>(inputs[3]->addr);
  auto score_threshold = *reinterpret_cast<float *>(inputs[4]->addr);
  std::unique_ptr<int32_t[]> indices_data = std::make_unique<int32_t[]>(max_output_size_);
  if (indices_data == nullptr) {
    MS_LOG(ERROR) << "DoNonMaxSuppressionWithOverlapsOp: new indices_data failed";
  }

  struct Candidate {
    uint32_t box_index;
    float score;
  };
  auto cmp = [](const Candidate boxes_i, const Candidate boxes_j) { return boxes_i.score < boxes_j.score; };
  std::priority_queue<Candidate, std::deque<Candidate>, decltype(cmp)> candidate_priority_queue(cmp);
  for (uint32_t i = 0; i < scores_data.size(); ++i) {
    if (scores_data[i] > score_threshold) {
      candidate_priority_queue.emplace(Candidate({i, scores_data[i]}));
    }
  }
  float similarity = static_cast<float>(0.0);
  Candidate next_candidate = {.box_index = 0, .score = static_cast<float>(0.0)};
  int32_t cnt = 0;
  while (cnt < max_output_size_ && !candidate_priority_queue.empty()) {
    next_candidate = candidate_priority_queue.top();
    candidate_priority_queue.pop();
    bool should_suppress = false;
    for (int j = cnt - 1; j >= 0; --j) {
      similarity = overlaps_map(next_candidate.box_index, indices_data[j]);
      if (similarity >= overlap_threshold) {
        should_suppress = true;
        break;
      }
    }
    if (!should_suppress) {
      indices_data[cnt] = next_candidate.box_index;
      cnt += 1;
      candidate_priority_queue.push(next_candidate);
    }
  }
  auto value = reinterpret_cast<int32_t *>(outputs[0]->addr);
  for (int j = 0; j <= max_output_size_; ++j) {
    *(value + j) = indices_data[j];
  }
  if (!node_wpt_.expired()) {
    auto node_ = node_wpt_.lock();
    if (!node_) {
      MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
    }
    std::vector<size_t> out_shape;
    (void)out_shape.emplace_back(cnt);
    std::vector<TypeId> dtypes(1);
    dtypes[0] = AnfAlgo::GetOutputDeviceDataType(node_, 0);
    AnfAlgo::SetOutputInferTypeAndShape(dtypes, {out_shape}, node_.get());
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
