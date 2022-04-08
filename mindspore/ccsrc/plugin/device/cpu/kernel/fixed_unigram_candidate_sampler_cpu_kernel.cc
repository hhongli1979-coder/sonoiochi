/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/fixed_unigram_candidate_sampler_cpu_kernel.h"
#include <cmath>
#include <unordered_set>
#include <fstream>
#include <sstream>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/mkldnn/mkl_cpu_kernel.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputNum = 1;
constexpr size_t kOutputNum = 3;
constexpr size_t kIndex0 = 0;
constexpr size_t kIndex1 = 1;
constexpr size_t kIndex2 = 2;
constexpr size_t kIndex3 = 3;
constexpr size_t kIndex4 = 4;
constexpr size_t kNumber2 = 2;
}  // namespace

void FixedUnigramCandidateSamplerCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);

  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);

  auto shape_true_classes = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  num_true = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_true");
  num_sampled = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_sampled");
  unique = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "unique");
  range_max = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "range_max");
  vocab_file = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "vocab_file");
  distortion = common::AnfAlgo::GetNodeAttr<float>(kernel_node, "distortion");
  num_reserved_ids = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_reserved_ids");
  num_shards = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_shards");
  shard = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "shard");
  unigrams = common::AnfAlgo::GetNodeAttr<std::vector<float>>(kernel_node, "unigrams");
  seed = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed");
  seed2 = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed2");

  auto dim_true_classes = shape_true_classes.size();
  if (dim_true_classes != kNumber2) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', true_classes must be a matrix.";
  }
  if (shape_true_classes[kIndex1] != LongToSize(num_true)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', true_classes must have num_true columns, expected: ["
                      << num_true << "], was: [" << shape_true_classes[kIndex1] << "].";
  }
  if (unique) {
    if (num_sampled > range_max) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', num_sampled cannot be greater than range_max, but got ["
                        << num_sampled << "] and [" << range_max << "].";
    }
  }
  if (vocab_file.empty() && unigrams.empty()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', either vocab_file or unigrams must be provided.";
  }
  if (!vocab_file.empty() && !unigrams.empty()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', only one of vocab_file and unigrams should be provided.";
  }
}

bool FixedUnigramCandidateSamplerCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                      const std::vector<kernel::AddressPtr> & /* workspace */,
                                                      const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeInt64) {
    LaunchFUCS(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', data type " << TypeIdLabel(dtype_) << " not support.";
  }
  return true;
}

float FixedUnigramCandidateSamplerCpuKernelMod::RandFloat() {
  uint32_t x = GenerateSingle();
  uint32_t man = x & 0x7fffffu;  // 23 bit mantissa
  uint32_t exp = static_cast<uint32_t>(127);
  uint32_t val = (exp << 23) | man;
  float result;
  memcpy(&result, &val, sizeof(val));
  return result - 1.0f;
}

size_t FixedUnigramCandidateSamplerCpuKernelMod::Uniform(size_t n) {
  if (n == 0) {
    return GenerateSingle() * n;
  } else if (0 == (n & (n - 1))) {
    return GenerateSingle() & (n - 1);
  } else {
    uint32_t range = ~static_cast<uint32_t>(0);
    uint32_t rem = (range % n) + 1;
    uint32_t rnd;
    do {
      rnd = GenerateSingle();
    } while (rnd < rem);
    return rnd % n;
  }
}

uint64_t FixedUnigramCandidateSamplerCpuKernelMod::New64() {
  std::random_device device("/dev/urandom");
  std::mt19937_64 rng = std::mt19937_64(device());
  return (rng)();
}

void FixedUnigramCandidateSamplerCpuKernelMod::InitPhiloxRandom(uint64_t seed, uint64_t seed2) {
  if (seed == 0 && seed2 == 0) {
    seed = New64();
    seed2 = New64();
  }
  generator_ = PhiloxRandom(seed, seed2);
}

uint32_t FixedUnigramCandidateSamplerCpuKernelMod::GenerateSingle() {
  if (used_result_index_ == PhiloxRandom::kResultElementCount) {
    unused_results_ = generator_();
    used_result_index_ = 0;
  }
  return unused_results_[used_result_index_++];
}

void FixedUnigramCandidateSamplerCpuKernelMod::InitDistSampler(const std::vector<float> &weights) {
  const size_t n = weights.size();
  num_ = n;
  if (n == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the size of num_true should be at least one.";
  }
  data_ = std::make_unique<std::vector<std::pair<float, int>>>();
  std::unique_ptr<std::vector<double>> pr = std::make_unique<std::vector<double>>();
  for (size_t i = 0; i < n; i++) {
    (*data_).push_back(std::make_pair(0.0, 0));
    (*pr).push_back(0);
  }

  double sum = 0.0;
  for (size_t i = 0; i < n; i++) {
    sum += weights[i];
    (*data_)[i].second = -1;
  }

  if (sum == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the sum of weight provided by unigrams or vocab_file must be non-negaive.";
  }
  std::vector<int> high;
  high.reserve(n);
  std::vector<int> low;
  low.reserve(n);

  for (size_t i = 0; i < n; i++) {
    double p = (weights[i] * n) / sum;
    (*pr)[i] = p;
    if (p < 1.0) {
      low.push_back(i);
    } else {
      high.push_back(i);
    }
  }

  while (!high.empty() && !low.empty()) {
    size_t l = low.back();
    low.pop_back();
    size_t h = high.back();
    high.pop_back();

    (*data_)[l].second = h;
    double remaining = (*pr)[h] - (1.0 - (*pr)[l]);
    (*pr)[h] = remaining;

    if (remaining < 1.0) {
      low.push_back(h);
    } else {
      high.push_back(h);
    }
  }
  for (size_t i = 0; i < n; i++) {
    (*data_)[i].first = (*pr)[i];
  }
  for (size_t i = 0; i < high.size(); i++) {
    size_t idx = high[i];
    (*data_)[idx].first = 1.0;
    (*data_)[idx].second = idx;
  }
  for (size_t i = 0; i < low.size(); i++) {
    size_t idx = low[i];
    (*data_)[idx].first = 1.0;
    (*data_)[idx].second = idx;
  }
}

int64_t FixedUnigramCandidateSamplerCpuKernelMod::DistSamplerSample() {
  float r = RandFloat();
  size_t idx = Uniform(num_);
  if (r < (*data_)[idx].first) return idx;
  return (*data_)[idx].second;
}

float FixedUnigramCandidateSamplerCpuKernelMod::ExpectedCountHelper(float p, int64_t batch_size, int64_t num_tries) {
  if (num_tries == batch_size) {
    return p * batch_size;
  }
  return -std::expm1(num_tries * std::log1p(-p));
}

float FixedUnigramCandidateSamplerCpuKernelMod::Probability(int64_t value) {
  if (value < 0 || static_cast<size_t>(value) >= weights_.size()) {
    return 0.0;
  }
  return weights_.at(value) / total_weight_;
}

void FixedUnigramCandidateSamplerCpuKernelMod::FillReservedIds(int64_t num_reserved_ids) {
  for (int64_t word_id = 0; word_id < num_reserved_ids; ++word_id) {
    if (word_id % num_shards_ == shard_) weights_.push_back(0.0);
  }
}

void FixedUnigramCandidateSamplerCpuKernelMod::LoadFromFile(std::string vocab_file, float distortion) {
  std::ifstream file(vocab_file, std::ios::in);
  if (!file.good()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', fail to open the file [" << vocab_file.c_str() << "].";
  }

  std::string line;
  int64_t word_id = weights_.size();
  while (std::getline(file, line)) {
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string str;
    while (std::getline(ss, str, ',')) {
      cols.push_back(str);
    }
    if (cols.empty()) {
      continue;
    }
    if (word_id % num_shards_ == shard_) {
      float w = 0.0;
      std::istringstream iss(cols.at(cols.size() - 1));
      iss >> w;
      w = std::pow(w, distortion);
      total_weight_ += w;
      weights_.push_back(w);
    }
    ++word_id;
  }
}

void FixedUnigramCandidateSamplerCpuKernelMod::LoadFromUnigrams(const std::vector<float> &unigrams, float distortion) {
  int64_t word_id = SizeToLong(weights_.size());
  for (float w : unigrams) {
    if (word_id % num_shards_ == shard_) {
      w = std::pow(w, distortion);
      total_weight_ += w;
      weights_.push_back(w);
    }
    ++word_id;
  }
}

void FixedUnigramCandidateSamplerCpuKernelMod::LaunchFUCS(const std::vector<AddressPtr> &inputs,
                                                          const std::vector<AddressPtr> &outputs) {
  auto true_classes = reinterpret_cast<int64_t *>(inputs[kIndex0]->addr);
  auto sampled_candidates = reinterpret_cast<int64_t *>(outputs[kIndex0]->addr);
  auto true_expected_count = reinterpret_cast<float *>(outputs[kIndex1]->addr);
  auto sampled_expected_count = reinterpret_cast<float *>(outputs[kIndex2]->addr);
  int64_t size = inputs[kIndex0]->size / sizeof(int64_t);

  used_result_index_ = kIndex4;
  total_weight_ = 0.0;
  num_shards_ = num_shards;
  shard_ = shard;
  InitPhiloxRandom(seed, seed2);
  FillReservedIds(num_reserved_ids);
  if (unigrams.empty()) {
    LoadFromFile(vocab_file, distortion);
  } else {
    LoadFromUnigrams(unigrams, distortion);
  }
  if (range_max != SizeToLong(weights_.size())) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', check failed: range == weights_.size() ([" << range_max
                      << "] vs. [" << weights_.size() << "]).";
  }
  InitDistSampler(weights_);
  int64_t batch_size = num_sampled;
  int64_t num_tries;
  std::vector<int64_t> avoided_values;
  if (unique) {
    std::unordered_set<int64_t> used(batch_size);
    used.insert(avoided_values.begin(), avoided_values.end());
    size_t num_picked = 0;
    num_tries = 0;
    while (num_picked < LongToSize(batch_size)) {
      num_tries++;
      int64_t value = DistSamplerSample();
      if (used.insert(value).second) {
        sampled_candidates[num_picked++] = value;
      }
    }
  } else {
    for (size_t i = 0; i < LongToSize(batch_size); i++) {
      sampled_candidates[i] = DistSamplerSample();
    }
    num_tries = batch_size;
  }

  if (num_sampled > 0) {
    for (size_t i = 0; i < LongToSize(batch_size); i++) {
      sampled_expected_count[i] = ExpectedCountHelper(Probability(sampled_candidates[i]), batch_size, num_tries);
    }
  }
  for (size_t i = 0; i < LongToSize(size); i++) {
    true_expected_count[i] = ExpectedCountHelper(Probability(true_classes[i]), batch_size, num_tries);
  }
}

std::vector<KernelAttr> FixedUnigramCandidateSamplerCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)};

  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, FixedUnigramCandidateSampler, FixedUnigramCandidateSamplerCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
