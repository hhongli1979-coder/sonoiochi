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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SAMPLE_DISTORTED_BOUNDING_BOX_V2_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SAMPLE_DISTORTED_BOUNDING_BOX_V2_H_

#include <stdint.h>
#include <algorithm>
#include <vector>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

class MyRectangle {
 public:
  MyRectangle() { Set(0, 0, 0, 0); }
  MyRectangle(int xmin, int ymin, int xmax, int ymax) { Set(xmin, ymin, xmax, ymax); }

  void Set(int xmin, int ymin, int xmax, int ymax) {
    min_x_ = xmin;
    min_y_ = ymin;
    max_x_ = xmax;
    max_y_ = ymax;
  }

  bool IsEmpty() const { return min_x_ > max_x_ || min_y_ > max_y_; }
  float Area() const { return static_cast<float>((max_x_ - min_x_) * (max_y_ - min_y_)); }

  MyRectangle Intersect(const MyRectangle &r) const {
    const int pmin_x = std::max(min_x_, r.min_x_);
    const int pmin_y = std::max(min_y_, r.min_y_);
    const int pmax_x = std::min(max_x_, r.max_x_);
    const int pmax_y = std::min(max_y_, r.max_y_);
    if (pmin_x > pmax_x || pmin_y > pmax_y) {
      return MyRectangle();
    } else {
      return MyRectangle(pmin_x, pmin_y, pmax_x, pmax_y);
    }
  }

  int min_x_;
  int min_y_;
  int max_x_;
  int max_y_;
};

/**
 * A class that represents an inline array.
 * Arguments:
 *   T: the array element type;
 *   ElementCount: the fixed size of the array;
 */
template <typename T, int ElementCount>
class Array {
 public:
  static constexpr int kElementCount = ElementCount;
  Array() {
    for (int i = 0; i < ElementCount; ++i) {
      data_[i] = T(0);
    }
  }

  const T &operator[](int index) const { return data_[index]; }

  T &operator[](int index) { return data_[index]; }

  size_t size() const { return ElementCount; }

 private:
  T data_[ElementCount];
};

class PhiloxRandom {
 public:
  // The number of elements that will be returned.
  static constexpr int kResultElementCount = 4;
  // Cost of generation of a single element (in cycles).
  static constexpr int kElementCost = 10;
  // The Index of Element.
  static constexpr int kIndex0 = 0;
  static constexpr int kIndex1 = 1;
  static constexpr int kIndex2 = 2;
  static constexpr int kIndex3 = 3;
  using ResultType = Array<uint32_t, kResultElementCount>;
  using ResultElementType = uint32_t;
  /*
   * The type for the 64-bit key stored in the form of two 32-bit uint
   * that are used in the diffusion process.
   */
  static constexpr int kKeyCount = 2;
  using Key = Array<uint32_t, kKeyCount>;

  PhiloxRandom() {}

  static constexpr int kBitMoveStep = 32;
  explicit PhiloxRandom(uint64_t seed) {
    key_[kIndex0] = static_cast<uint32_t>(seed);
    key_[kIndex1] = static_cast<uint32_t>(seed >> kBitMoveStep);
  }

  explicit PhiloxRandom(uint64_t seed_lo, uint64_t seed_hi) {
    key_[kIndex0] = static_cast<uint32_t>(seed_lo);
    key_[kIndex1] = static_cast<uint32_t>(seed_lo >> kBitMoveStep);
    counter_[kIndex2] = static_cast<uint32_t>(seed_hi);
    counter_[kIndex3] = static_cast<uint32_t>(seed_hi >> kBitMoveStep);
  }

  PhiloxRandom(ResultType counter, Key key) : counter_(counter), key_(key) {}

  ResultType const &counter() const { return counter_; }

  Key const &key() const { return key_; }

  // Skip the specified number of samples of 128-bits in the current stream.
  void Skip(uint64_t count) {
    const uint32_t count_lo = static_cast<uint32_t>(count);
    uint32_t count_hi = static_cast<uint32_t>(count >> kBitMoveStep);

    counter_[kIndex0] += count_lo;
    if (counter_[kIndex0] < count_lo) {
      ++count_hi;
    }

    counter_[kIndex1] += count_hi;
    if (counter_[kIndex1] < count_hi) {
      if (++counter_[kIndex2] == 0) {
        ++counter_[kIndex3];
      }
    }
  }
  /*
   * Returns a group of four random numbers using the underlying Philox
   * algorithm.
   */
  ResultType operator()() {
    ResultType counter = counter_;
    Key key = key_;
    /*
     * Run the single rounds for ten times. Manually unrolling the loop
     * for better performance.
     */
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleRound(counter, key);
    SkipOne();
    return counter;
  }

 private:
  // We use the same constants as recommended by the original paper.
  static constexpr uint32_t kPhiloxW32A = 0x9E3779B9;
  static constexpr uint32_t kPhiloxW32B = 0xBB67AE85;
  static constexpr uint32_t kPhiloxM4x32A = 0xD2511F53;
  static constexpr uint32_t kPhiloxM4x32B = 0xCD9E8D57;

  // Helper function to skip the next sample of 128-bits in the current stream.
  void SkipOne() {
    if (++counter_[kIndex0] == 0) {
      if (++counter_[kIndex1] == 0) {
        if (++counter_[kIndex2] == 0) {
          ++counter_[kIndex3];
        }
      }
    }
  }
  /*
   * Helper function to return the lower and higher 32-bits from two 32-bit
   * integer multiplications.
   */
  static void MultiplyHighLow(uint32_t a, uint32_t b, uint32_t *result_low, uint32_t *result_high) {
    const uint64_t product = static_cast<uint64_t>(a) * b;
    *result_low = static_cast<uint32_t>(product);
    *result_high = static_cast<uint32_t>(product >> kBitMoveStep);
  }

  // Helper function for a single round of the underlying Philox algorithm.
  static ResultType ComputeSingleRound(const ResultType &counter, const Key &key) {
    uint32_t lo0;
    uint32_t hi0;
    MultiplyHighLow(kPhiloxM4x32A, counter[kIndex0], &lo0, &hi0);

    uint32_t lo1;
    uint32_t hi1;
    MultiplyHighLow(kPhiloxM4x32B, counter[kIndex2], &lo1, &hi1);

    ResultType result;
    result[kIndex0] = hi1 ^ counter[kIndex1] ^ key[kIndex0];
    result[kIndex1] = lo1;
    result[kIndex2] = hi0 ^ counter[kIndex3] ^ key[kIndex1];
    result[kIndex3] = lo0;
    return result;
  }

  void RaiseKey(Key *key) {
    (*key)[kIndex0] += kPhiloxW32A;
    (*key)[kIndex1] += kPhiloxW32B;
  }

 private:
  ResultType counter_;
  Key key_;
};

namespace mindspore {
namespace kernel {
class SampleDistortedBoundingBoxV2CPUKernel : public CPUKernel {
 public:
  SampleDistortedBoundingBoxV2CPUKernel() = default;
  ~SampleDistortedBoundingBoxV2CPUKernel() override = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &workspace,
              const std::vector<kernel::AddressPtr> &outputs) override;

  // The Index of Element.
  static constexpr int kIndex0 = 0;
  static constexpr int kIndex1 = 1;
  static constexpr int kIndex2 = 2;
  static constexpr int kIndex3 = 3;
  static constexpr int kResultElementCount = 4;
  static constexpr int kKeyCount = 2;
  using ResultType = Array<uint32_t, kResultElementCount>;
  using ResultElementType = uint32_t;
  using Key = Array<uint32_t, kKeyCount>;

 private:
  int64_t seed;
  int64_t seed2;
  std::vector<float> aspect_ratio_range;
  std::vector<float> area_range;
  int64_t max_attempts;
  bool use_image_if_no_bounding_boxes;

  PhiloxRandom generator_;

  float RandFloat();
  uint32_t Uniform(uint32_t n);

  uint64_t New64();
  void InitPhiloxRandom(int64_t seed, int64_t seed2);

  ResultType unused_results_;
  int used_result_index_ = PhiloxRandom::kResultElementCount;
  ResultElementType GenerateSingle();

  // Image
  bool SatisfiesOverlapConstraints(const MyRectangle &crop, float minimum_object_covered,
                                   const std::vector<MyRectangle> &bounding_boxes);
  bool GenerateRandomCrop(int original_width, int original_height, float min_relative_crop_area,
                          float max_relative_crop_area, float aspect_ratio, MyRectangle *crop_rect);

  TypeId dtype_{kTypeUnknown};
  template <typename T>
  void LaunchSDBBExt2(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
};

MS_REG_CPU_KERNEL(SampleDistortedBoundingBoxV2,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt8)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeUInt8)
                    .AddOutputAttr(kNumberTypeUInt8)
                    .AddOutputAttr(kNumberTypeFloat32),
                  SampleDistortedBoundingBoxV2CPUKernel);

MS_REG_CPU_KERNEL(SampleDistortedBoundingBoxV2,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt8)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeInt8)
                    .AddOutputAttr(kNumberTypeInt8)
                    .AddOutputAttr(kNumberTypeFloat32),
                  SampleDistortedBoundingBoxV2CPUKernel);

MS_REG_CPU_KERNEL(SampleDistortedBoundingBoxV2,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt16)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeInt16)
                    .AddOutputAttr(kNumberTypeInt16)
                    .AddOutputAttr(kNumberTypeFloat32),
                  SampleDistortedBoundingBoxV2CPUKernel);

MS_REG_CPU_KERNEL(SampleDistortedBoundingBoxV2,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeFloat32),
                  SampleDistortedBoundingBoxV2CPUKernel);

MS_REG_CPU_KERNEL(SampleDistortedBoundingBoxV2,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeFloat32),
                  SampleDistortedBoundingBoxV2CPUKernel);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SAMPLE_DISTORTED_BOUNDING_BOX_V2_H_
