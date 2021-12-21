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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_FIXED_UNIGRAM_CANDIDATE_SAMPLER_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_FIXED_UNIGRAM_CANDIDATE_SAMPLER_H_

#include <string>
#include <vector>
#include <random>
#include <memory>
#include <utility>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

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
class FUCSCPUKernel : public CPUKernel {
 public:
  FUCSCPUKernel() = default;
  ~FUCSCPUKernel() override = default;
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
  int64_t num_true;
  int64_t num_sampled;
  bool unique;
  int64_t range_max;
  std::string vocab_file;
  float distortion;
  int64_t num_reserved_ids;
  int64_t num_shards;
  int64_t shard;
  std::vector<float> unigrams;
  int64_t seed;
  int64_t seed2;

  PhiloxRandom generator_;

  float RandFloat();
  uint32_t Uniform(uint32_t n);

  uint64_t New64();
  void InitPhiloxRandom(uint64_t seed, uint64_t seed2);

  ResultType unused_results_;
  int used_result_index_ = PhiloxRandom::kResultElementCount;
  ResultElementType GenerateSingle();

  int num_;
  std::unique_ptr<std::vector<std::pair<float, int>>> data_;
  std::vector<float> weights_;
  void InitDistSampler(const std::vector<float> &weights);
  int DistSamplerSample();

  int64_t range_;
  float total_weight_;
  int32_t num_shards_;
  int32_t shard_;
  float ExpectedCountHelper(float p, int batch_size, int num_tries);
  float Probability(int64_t value);
  void FillReservedIds(int32_t num_reserved_ids);
  void LoadFromFile(std::string vocab_file, float distortion);
  void LoadFromUnigrams(const std::vector<float> &unigrams, float distortion);

  TypeId dtype_{kTypeUnknown};
  void LaunchFUCS(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
};

MS_REG_CPU_KERNEL(FixedUnigramCandidateSampler,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeFloat32),
                  FUCSCPUKernel);
}  // namespace kernel
}  // namespace mindspore
#endif
