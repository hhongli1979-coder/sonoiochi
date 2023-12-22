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
#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_PI_UTILS_BITMAP_H
#define MINDSPORE_CCSRC_PIPELINE_JIT_PI_UTILS_BITMAP_H

#include <memory>
#include <vector>
#include <numeric>
#include <algorithm>
#include "pipeline/jit/pi/graph_capture/graph.h"

#ifndef BITMAP_ASSERT
#include <cassert>
#define BITMAP_ASSERT(f) assert(f)
#endif

namespace mindspore {
namespace jit {
namespace graph {

constexpr int popcount(unsigned x) {
#ifdef __GNUC__
  return __builtin_popcount(x);
#else
  int c = 0;
  for (int n = x; n > 0; n >>= 1) {
    c += (x & 1);
  }
  return c;
#endif
}

class BitMap {
 public:
  explicit BitMap(int size) : size_(size), bits_(count(), 0) {}
  bool Get(int i) const { return (i >= size_ ? false : bits_[i >> shf] & (1 << (i & mod))); }
  void Set(int i) { (void)(BITMAP_ASSERT(i < size_), bits_[i >> shf] |= (1 << (i & mod))); }
  void Clear(int i) { (void)(BITMAP_ASSERT(i < size_), bits_[i >> shf] &= ~(1 << (i & mod))); }
  void And(const BitMap &o) {
    const int siz = std::min(bits_.size(), o.bits_.size());
    for (int i = 0; i < siz; ++i) {
      bits_[i] &= o.bits_[i];
    }
  }

  void Or(const BitMap &o) {
    const int siz = std::min(bits_.size(), o.bits_.size());
    for (int i = 0; i < siz; ++i) {
      bits_[i] |= o.bits_[i];
    }
  }

  bool OrWithChange(const BitMap &o) {
    const int siz = std::min(bits_.size(), o.bits_.size());
    bool change = false;
    for (int i = 0; i < siz; ++i) {
      auto a = bits_[i];
      auto b = a | o.bits_[i];
      bits_[i] = b;
      change |= a != b;
    }
    return change;
  }

  void Diff(const BitMap &o) {
    const int siz = std::min(bits_.size(), o.bits_.size());
    for (int i = 0; i < siz; ++i) {
      bits_[i] &= ~o.bits_[i];
    }
  }

  int CountBits() const {
    const unsigned *begin = reinterpret_cast<const unsigned *>(bits_.data());
    const unsigned *end = reinterpret_cast<const unsigned *>(bits_.data() + bits_.size());
    return std::accumulate(begin, end, 0, [](int c, unsigned i) { return c + popcount(i); });
  }

  int size() const { return size_; }

 private:
  static constexpr const int shf = 5;
  static constexpr const int mod = (1 << shf) - 1;

  int count() const { return (size_ >> shf) + static_cast<bool>(size_ & mod); }
  int size_;
  std::vector<int> bits_;
};

}  //  namespace graph
}  //  namespace jit
}  //  namespace mindspore

#endif
