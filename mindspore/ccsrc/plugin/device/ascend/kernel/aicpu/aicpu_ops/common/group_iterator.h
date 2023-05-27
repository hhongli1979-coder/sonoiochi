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

#ifndef AICPU_OPS_COMMON_GROUP_ITERATOR_H_
#define AICPU_OPS_COMMON_GROUP_ITERATOR_H_

#include <vector>
#include <cstdint>
#include "types.h"
#include "common/kernel_log.h"

using int64 = int64_t;

namespace aicpu {
class GroupIterable;  // Predeclare GroupIterable for Group.
class Group {
 public:
  Group(GroupIterable *iter, int64 loc, int64 next_loc) : iter_(iter), loc_(loc), next_loc_(next_loc) {}

  std::vector<int64> group() const;
  int64 group_at(size_t index) const;
  TTypes<int64>::UnalignedConstMatrix indices() const;
  template <typename T>
  typename TTypes<T>::UnalignedVec values() const;

 private:
  GroupIterable *iter_;
  int64 loc_;
  int64 next_loc_;
};

// ///////////////
// GroupIterable
// ///////////////
//
// Returned when calling sparse_tensor.group({dim0, dim1, ...}).
//
// Please note: the sparse_tensor should already be ordered according
// to {dim0, dim1, ...}.  Otherwise this iteration will return invalid groups.
//
// Allows grouping and iteration of the SparseTensor according to the
// subset of dimensions provided to the group call.
//
// The actual grouping dimensions are stored in the
// internal vector group_dims_.  Iterators inside the iterable provide
// the three methods:
//
// *  group(): returns a vector with the current group dimension values.
// *  indices(): a map of index, providing the indices in
//    this group.
// *  values(): a map of values, providing the values in
//    this group.
//
// To iterate across GroupIterable, see examples in README.md.
//

// Forward declaration of SparseTensor
class GroupIterable {
 public:
  typedef std::vector<int64_t> VarDimArray;

  GroupIterable(Tensor_t ix, Tensor_t vals, int dims, const VarDimArray &group_dims)
      : ix_(ix),
        ix_matrix_(ix_.matrix<int64>()),
        vals_(vals),
        dims_(dims),
        group_dims_(group_dims.begin(), group_dims.end()) {}

  class IteratorStep;

  IteratorStep begin() { return IteratorStep(this, 0); }
  IteratorStep at(int64 loc) {
    if (!(loc >= 0 && loc <= static_cast<int64_t>(ix_.dim_size(0)))) {
      AICPU_LOGW("loc should in [0, %d], but got: %d", ix_.dim_size(0), loc);
    }
    return IteratorStep(this, loc);
  }
  IteratorStep end() { return IteratorStep(this, ix_.dim_size(0)); }

  template <typename TIX>
  inline bool GroupMatches(const TIX &ix, int64 loc_a, int64 loc_b) const {
    for (int d : group_dims_) {
      if (ix(loc_a, d) != ix(loc_b, d)) {
        return false;
      }
    }
    return true;
  }

  class IteratorStep {
   public:
    IteratorStep(GroupIterable *iter, int64 loc) : iter_(iter), loc_(loc), next_loc_(loc_) { UpdateEndOfGroup(); }

    void UpdateEndOfGroup();
    bool operator!=(const IteratorStep &rhs) const;
    bool operator==(const IteratorStep &rhs) const;
    IteratorStep &operator++();    // prefix ++
    IteratorStep operator++(int);  // postfix ++
    Group operator*() const { return Group(iter_, loc_, next_loc_); }
    int64 loc() const { return loc_; }

   private:
    GroupIterable *iter_;
    int64 loc_;
    int64 next_loc_;
  };

 private:
  friend class Group;
  Tensor_t ix_;
  TTypes<int64>::Matrix ix_matrix_;
  Tensor_t vals_;
  const int dims_;
  const std::vector<int64> group_dims_;
};

inline int64 Group::group_at(size_t index) const {
  const auto &ix_t = iter_->ix_matrix_;
  return ix_t(loc_, index);
}

// Implementation of Group::values<T>()
template <typename T>
typename TTypes<T>::UnalignedVec Group::values() const {
  return typename TTypes<T>::UnalignedVec(&(iter_->vals_.vec<T>()(loc_)), next_loc_ - loc_);
}
}  // namespace aicpu
#endif  // AICPU_OPS_COMMON_GROUP_ITERATOR_H_
