/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_TENSOR_H
#define MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_TENSOR_H

#include <memory>
#include <set>
#include "backend/common/somas/somas_tensor.h"

using SomasTensorPtr = std::shared_ptr<mindspore::somas::SomasTensor>;
namespace mindspore {
namespace auto_recompute {

struct Lifetime {
  size_t start_;
  size_t fw_end_;
  size_t end_;
  explicit Lifetime(size_t start = 0, size_t end = 0) : start_(start), end_(end) {}
};

using lifetime_t = struct Lifetime;

class ARTensor {
 public:
  lifetime_t lifetime_;
  size_t aligned_size_{0};
  std::set<size_t> destination_nodes_;
  explicit ARTensor(size_t source_node_id, size_t real_size)
      : source_node_id_(source_node_id), original_size_(real_size) {
    const size_t alignment = 512;
    const size_t alignment_complement = 31;
    aligned_size_ = (real_size > 0) ? ((real_size + alignment + alignment_complement) / alignment) * alignment : 0;
  }

  explicit ARTensor(SomasTensorPtr &somas_tensor) {
    source_node_id_ = somas_tensor->GetSourceNodeId();
    destination_nodes_ = std::move(somas_tensor->destination_nodes_);
    aligned_size_ = somas_tensor->GetAlignedSize();
    lifetime_.start_ = somas_tensor->lifetime_.start_;
    lifetime_.end_ = somas_tensor->lifetime_.end_;
    lifetime_.fw_end_ = 0;
  }
  ARTensor(const ARTensor &) = delete;
  ARTensor &operator=(const ARTensor &) = delete;
  ~ARTensor() = default;
  bool to_grad_{false};
  size_t GetSourceNodeId() const { return source_node_id_; }
  size_t GetOriginalSize() const { return original_size_; }
  size_t GetAlignedSize() const { return aligned_size_; }

 private:
  size_t source_node_id_{0};
  size_t original_size_{0};
};

using ARTensorPtr = std::shared_ptr<ARTensor>;
}  // namespace auto_recompute
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_TENSOR_H
