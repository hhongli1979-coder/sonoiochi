/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_KERNEL_CPU_RANDOM_OP_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_RANDOM_OP_CPU_KERNEL_H_
#include<iostream>
#include<array>
#include<vector>
#include<thread>
#include<unistd.h>
#include<math.h>
#include<stdio.h>
#include<unistd.h>
#include<math.h>
#include<sched.h>
#include<iostream>
#include<sched.h>
#include"Eigen/Dense"

namespace mindspore {
namespace kernel {

class PhiloxRandom{
public:
  using Key=std::array<uint32_t, 2>;
  using ResultType = std::array<uint32_t,4>;
  using ResultElementType = uint32_t;
  static constexpr int kResultElementCount = 4;
  PhiloxRandom(){}
  PhiloxRandom(uint64_t seed){
    key_[0] = static_cast<uint32_t>(seed);
    key_[1] = static_cast<uint32_t>(seed>>32);
  }
  PhiloxRandom(uint64_t seed1, uint64_t seed2){
    key_[0] = static_cast<uint32_t>(seed1);
    key_[1] = static_cast<uint32_t>(seed1>>32);
    counter_[2] = static_cast<uint32_t>(seed2);
    counter_[2] = static_cast<uint32_t>(seed2 >> 32);
  }
  void SkipOne(){
    if(++counter_[0] == 0) {
      if(++counter_[1] == 0) {
        if(++counter_[2] == 0) {
          ++counter_[3];
        }
      }
    }
  }

  static void MultiplyHighLow(uint32_t a, uint32_t b, uint32_t*result_low, uint32_t* result_high){
    const uint64_t product = static_cast<uint64_t>(a) * b;
    *result_low = static_cast<uint32_t>(product);
    *result_high = static_cast<uint32_t>(product >> 32);
  }

  static ResultType ComputeSingleROund(const ResultType& counter, const Key& key){
    uint32_t lo0;
    uint32_t hi0;
    MultiplyHighLow(kPhiloxM4xW32A, counter[0], &lo0, &hi0);

    uint32_t lo1;
    uint32_t hi1;
    MultiplyHighLow(kPhiloxM4xW32B, counter[2], &lo1, &hi1);

    ResultType result;
    result[0] = (hi1 ^ counter[1] ^ key[0]);
    result[1] = lo1;
    result[2] = (hi0 ^ counter[3] ^ key[0]);
    result[3] = lo0;
    return result;
  }

  void RaiseKey(Key* key){
    (*key)[0] += kPhiloxW32A;
    (*key)[1] += kPhiloxW32B;
  }

  void skip(uint64_t count) {
  const uint32_t count_min = static_cast<uint32_t>(count);
  uint32_t count_max = static_cast<uint32_t>(count>>32);
  counter_[0] =+ count_min;
  if (counter_[0] < count_min) {
    ++count_max;
  }

  counter_[1] += count_max;
  if (counter_[1] < count_max) {
    if (++counter_[2] == 0) {
      ++counter_[3];
    }
  }
}

  ResultType operator()(){
    ResultType counter = counter_;
    Key key = key_;
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);
    RaiseKey(&key);
    counter = ComputeSingleROund(counter, key);

    SkipOne();
    return counter;
  }
private:
  static constexpr uint32_t kPhiloxW32A = 0x9E3779B9;
  static constexpr uint32_t kPhiloxW32B = 0xBB67AE85;
  static constexpr uint32_t kPhiloxM4xW32A = 0xD2511F53;
  static constexpr uint32_t kPhiloxM4xW32B = 0xCD9E8D57;
private:
  ResultType counter_;
  Key key_;
};

template <class Generator, typename RealType>
class NormalDistribution;
template<class Generator>

class NormalDistribution <Generator, float>{
public:
  const float PI = 3.14;
  static constexpr int kResultElementCount = 4;
  typedef std::array<float, kResultElementCount> ResultType;
  ResultType result;

  float Uint32ToFloat(uint32_t x) {
    const uint32_t man = x & 0x7fffffu;
    const uint32_t exp = static_cast<uint32_t>(127);
    const uint32_t val = (exp << 23) | man;

    float result;
    memcpy(&result, &val, sizeof(val));
    return result -1.0f;
  }

  void BoxMullerfloat(uint32_t x0, uint32_t x1, float* f0, float* f1){
    const float epsilon = 1.0e-7;
    float u1 = Uint32ToFloat(x0);
    if (u1 < epsilon) {
      u1 = epsilon;
    }
    const float v1 = 2.0f * PI * Uint32ToFloat(x1);
    const float u2 = Eigen::numext::sqrt(-2.0f * Eigen::numext::log(u1));
    *f0 = Eigen::numext::sin(v1);
    *f1 = Eigen::numext::cos(v1);
    *f0 *= u2;
    *f1 *= u2;
  }

  ResultType operator() (Generator *gen){
    typename Generator::ResultType sample=(*gen)();
    for(int i = 0; i < kResultElementCount; i+= 2){
      float f[2];
      BoxMullerfloat(sample[i], sample[i+1], &f[0], &f[1]);
      result[i] = float(f[0]);
      result[i+1] = float(f[1]);
    }
     return result;
  }
};

template <class Distribution>
void FillRandoms(PhiloxRandom gen, float *ptr, long long vetSize, uint64_t thread_id){
  const int granularity = Distribution::kResultElementCount;
  gen.skip((vetSize *thread_id + granularity - 1)/granularity);
  Distribution dist;
  for(int i = 0; i < vetSize; i += granularity){
    const auto sample = dist(&gen);
    std::copy(&sample[0], &sample[0]+granularity, &ptr[i]);
  }
}
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_RANDOM_OP_CPU_KERNEL_H_