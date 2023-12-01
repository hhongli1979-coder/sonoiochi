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
  BitMap(size_t size) : size_(size), bits_(count(), 0) {}
  bool Get(size_t i) const { return (BITMAP_ASSERT(i < size_), bits_[i >> shf] & (1 << (i & mod))); }
  void Set(size_t i) { (void)(BITMAP_ASSERT(i < size_), bits_[i >> shf] |= (1 << (i & mod))); }
  void Clear(size_t i) { (void)(BITMAP_ASSERT(i < size_), bits_[i >> shf] &= ~(1 << (i & mod))); }
  void And(const BitMap &o) {
    const size_t siz = std::min(bits_.size(), o.bits_.size());
    for (size_t i = 0; i < siz; ++i) {
      bits_[i] &= o.bits_[i];
    }
  }

  void Or(const BitMap &o) {
    const size_t siz = std::min(bits_.size(), o.bits_.size());
    for (size_t i = 0; i < siz; ++i) {
      bits_[i] |= o.bits_[i];
    }
  }

  bool OrWithChange(const BitMap &o) {
    const size_t siz = std::min(bits_.size(), o.bits_.size());
    bool change = false;
    for (size_t i = 0; i < siz; ++i) {
      auto a = bits_[i];
      auto b = a | o.bits_[i];
      bits_[i] = b;
      change |= a == b;
    }
    return change;
  }

  void Diff(const BitMap &o) {
    const size_t siz = std::min(bits_.size(), o.bits_.size());
    for (size_t i = 0; i < siz; ++i) {
      bits_[i] &= ~o.bits_[i];
    }
  }

  size_t CountBits() const {
    const unsigned *begin = reinterpret_cast<const unsigned *>(bits_.data());
    const unsigned *end = reinterpret_cast<const unsigned *>(bits_.data() + bits_.size());
    return std::accumulate(begin, end, 0, [](size_t c, unsigned i) { return c + popcount(i); });
  }

  size_t size() const { return size_; }

private:
  static constexpr const int shf = 6;
  static constexpr const int mod = (1 << shf) - 1;
  static_assert((1 << shf) == (sizeof(size_t) * UINT8_WIDTH));

  size_t count() const { return (size_ >> shf) + static_cast<bool>(size_ & mod); }
  size_t size_;
  std::vector<size_t> bits_;
};

} // namespace graph
} // namespace jit
} // namespace mindspore

#endif
