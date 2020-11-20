/**
 * Copyright 2020 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_SOLVER_PRE_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_SOLVER_PRE_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stack>
#include <unordered_map>
#include <vector>
#include "backend/session/kernel_graph.h"

using std::unordered_map;
using std::vector;

namespace mindspore {
namespace somas {
enum Status { FAILED, SUCCESS };
enum AlgorithmType { kManyObjects = 0, kSingleObject, kNumAlgorithmTypes };
enum SortingType {
  kGreaterSizeSmallerIndex = 0,
#ifdef SOMAS_DEBUG
  kGreaterSizeGreaterIndex,
  kGreaterSizeSmallerConstraintsSmallerIndex,
  kGreaterSizeSmallerConstraintsGreaterIndex,
  kGreaterSizeGreaterConstraintsSmallerIndex,
  kGreaterSizeGreaterConstraintsGreaterIndex,
#endif
  kNumSortingTypes
};
enum FittingType {
  kBest = 0,
  kSmallest,
#ifdef SOMAS_DEBUG
  kLargest,
  kWorst,
#endif
  kNumFittingTypes
};
enum ReuseType { kNotReuse = 0, kReuse, kContinuous, kNumReuseTypes };

class Array {
 public:
  explicit Array(const size_t &max_id) : max_id_(max_id), entries_(max_id * (max_id + 1) / 2) {
    conflicts_array_ = std::make_unique<ReuseType[]>(max_id * (max_id + 1) / 2);  // default value is kNotReuse
  }

  Array(const Array &array) : max_id_(array.max_id_), entries_(array.entries_) {
    conflicts_array_ = std::make_unique<ReuseType[]>(array.entries_);
    for (uint32_t i = 0; i < array.entries_; i++) {
      conflicts_array_[i] = array.conflicts_array_[i];
    }
  }

  Array &operator=(const Array &array) { return *this; }

  ReuseType &operator()(size_t i, size_t j) {
    if (i == j) {
      MS_LOG(ERROR) << "Searching for constraint of tensor with itself";
    }
    if (i > j) {
      const size_t temp = i;
      i = j;
      j = temp;
    }

    assert(i * (2 * max_id_ - i + 1) / 2 + (j - i - 1) < entries_);
    return conflicts_array_[i * (2 * max_id_ - i + 1) / 2 + (j - i - 1)];
  }

  const size_t &Entries() { return entries_; }
  const size_t &MaxId() { return max_id_; }

 private:
  const size_t max_id_;
  const size_t entries_;
  std::unique_ptr<ReuseType[]> conflicts_array_;
};

struct SomasSolverTensorDesc {
  size_t index_;
  size_t size_;
  size_t offset_;
  bool lifelong_;
  size_t constraints_;
  using SomasSolverTensorDescPtr = std::shared_ptr<SomasSolverTensorDesc>;
  SomasSolverTensorDescPtr right_;
  SomasSolverTensorDescPtr left_;
  bool blocked_;

  SomasSolverTensorDesc() = default;

  SomasSolverTensorDesc(size_t index, size_t size, size_t offset, bool blifelong)
      : index_(index), size_(size), offset_(offset), lifelong_(blifelong) {
    constraints_ = 0;
    right_ = NULL;
    left_ = NULL;
    blocked_ = false;
  }

  void Update(size_t index, size_t size, size_t offset, bool blifelong, size_t constraints) {
    index_ = index;
    size_ = size;
    offset_ = offset;
    lifelong_ = blifelong;
    constraints_ = constraints;
  }

  friend std::ostream &operator<<(std::ostream &out, const SomasSolverTensorDescPtr n) {
    out << n->index_ << " " << n->size_ << " " << n->offset_ << "\n";
    return out;
  }
  friend std::istream &operator>>(std::istream &in, SomasSolverTensorDescPtr n) {
    in >> n->index_ >> n->size_ >> n->offset_;
    return in;
  }
};
using SomasSolverTensorDescPtr = std::shared_ptr<SomasSolverTensorDesc>;

class SomasSolverPre {
 public:
  SomasSolverPre() = default;
  ~SomasSolverPre() = default;

  SomasSolverPre(const SomasSolverPre &) = delete;
  SomasSolverPre &operator=(const SomasSolverPre &) = delete;

  size_t GetMaxOffset() { return max_offset_; }

  Status Solving(const session::KernelGraph *graph, std::unordered_map<size_t, SomasSolverTensorDescPtr> *tensors,
                 std::shared_ptr<Array> pConstraints, const vector<vector<size_t>> &continuous_v,
                 bool bVerifySolution,  // true -> Check continuous and non overlapping constraints solution
                 bool ball = true,      // true -> run full set of heuristics, false -> run single heuristic specified
                 SortingType sorting = kGreaterSizeSmallerIndex, FittingType fitting = kBest,
                 AlgorithmType algorithm = kManyObjects);

  void Log(const session::KernelGraph *graph, const unordered_map<size_t, SomasSolverTensorDescPtr> &tensors,
           const std::shared_ptr<Array> &pConstraints_v, const vector<vector<size_t>> &continuous_v);

 private:
  size_t max_offset_;
};
using SomasSolverPrePtr = std::shared_ptr<SomasSolverPre>;
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_SOLVER_PRE_H_
