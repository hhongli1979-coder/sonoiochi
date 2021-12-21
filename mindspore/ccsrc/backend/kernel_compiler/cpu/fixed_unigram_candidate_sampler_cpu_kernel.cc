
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

#include "backend/kernel_compiler/cpu/fixed_unigram_candidate_sampler_cpu_kernel.h"
#include <cmath>
#include <unordered_set>
#include <fstream>
#include <sstream>
#include "runtime/device/cpu/cpu_device_address.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_kernel_engine.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
const uint32_t kOutputNum = 3;
const uint32_t kInputNum = 1;
static constexpr int kIndex0 = 0;
static constexpr int kIndex1 = 1;
static constexpr int kIndex2 = 2;
static constexpr int kIndex3 = 3;
static constexpr int kNumber1 = 1;
static constexpr int kNumber2 = 2;
static constexpr int kNumber3 = 3;
static constexpr int kNumber4 = 4;
}  // namespace

void FUCSCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);

  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);

  auto shape_true_classes = AnfAlgo::GetInputDeviceShape(kernel_node, 0);

  num_true = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_true");
  num_sampled = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_sampled");
  unique = AnfAlgo::GetNodeAttr<bool>(kernel_node, "unique");
  range_max = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "range_max");
  vocab_file = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "vocab_file");
  distortion = AnfAlgo::GetNodeAttr<float>(kernel_node, "distortion");
  num_reserved_ids = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_reserved_ids");
  num_shards = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_shards");
  shard = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "shard");
  unigrams = AnfAlgo::GetNodeAttr<std::vector<float>>(kernel_node, "unigrams");
  seed = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed");
  seed2 = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed2");

  auto dim_true_classes = shape_true_classes.size();
  if (dim_true_classes != kNumber2) {
    MS_LOG(EXCEPTION) << "True_classes must be a matrix.";
  }
  if (shape_true_classes[1] != (unsigned)num_true) {
    MS_LOG(EXCEPTION) << "True_classes must have num_true columns, expected: [" << num_true << "], was: ["
                      << shape_true_classes[1] << "].";
  }
  if (unique) {
    if (num_sampled > range_max) {
      MS_LOG(EXCEPTION) << "Num_sampled cannot be greater than range_max, but got [" << num_sampled << "] and ["
                        << range_max << "].";
    }
  }
  if (vocab_file.empty() && unigrams.empty()) {
    MS_LOG(EXCEPTION) << "Must provide either vocab_file or unigrams.";
  }
  if (!vocab_file.empty() && !unigrams.empty()) {
    MS_LOG(EXCEPTION) << "Must only provide one of vocab_file and unigrams.";
  }
}

bool FUCSCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                           const std::vector<kernel::AddressPtr> & /* workspace */,
                           const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeInt64) {
    LaunchFUCS(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "FixedUnigramCandidateSampler kernel data type " << TypeIdLabel(dtype_) << " not support.";
  }
  return true;
}

float FUCSCPUKernel::RandFloat() {
  uint32_t x = GenerateSingle();
  uint32_t man = x & 0x7fffffu;  // 23 bit mantissa
  uint32_t exp = static_cast<uint32_t>(127);
  uint32_t val = (exp << 23) | man;
  float result;
  memcpy(&result, &val, sizeof(val));
  return result - 1.0f;
}

uint32_t FUCSCPUKernel::Uniform(uint32_t n) {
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

uint64_t FUCSCPUKernel::New64() {
  std::random_device device("/dev/urandom");
  std::mt19937_64 rng = std::mt19937_64(device());
  return (rng)();
}

void FUCSCPUKernel::InitPhiloxRandom(uint64_t seed, uint64_t seed2) {
  if (seed == 0 && seed2 == 0) {
    seed = New64();
    seed2 = New64();
  }
  generator_ = PhiloxRandom(seed, seed2);
}

FUCSCPUKernel::ResultElementType FUCSCPUKernel::GenerateSingle() {
  if (used_result_index_ == PhiloxRandom::kResultElementCount) {
    unused_results_ = generator_();
    used_result_index_ = 0;
  }
  return unused_results_[used_result_index_++];
}

void FUCSCPUKernel::InitDistSampler(const std::vector<float> &weights) {
  const int n = weights.size();
  num_ = n;
  if (n == 0) {
    MS_LOG(EXCEPTION) << "The size of num_true is invalid.";
  }
  data_  = std::make_unique<std::vector<std::pair<float, int>>>();
  std::unique_ptr<std::vector<double>> pr = std::make_unique<std::vector<double>>();
  for (int i = 0; i < n; i++) {
  	(*data_).push_back(std::make_pair(0.0, 0));
    (*pr).push_back(0);
  }

  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    sum += weights[i];
    (*data_)[i].second = -1;
  }

  if (sum == 0) {
    MS_LOG(EXCEPTION) << "Sum of weight provided by unigrams or vocab_file must be non_negaive.";
  }
  std::vector<int> high;
  high.reserve(n);
  std::vector<int> low;
  low.reserve(n);

  for (int i = 0; i < n; i++) {
    double p = (weights[i] * n) / sum;
    (*pr)[i] = p;
    if (p < 1.0) {
      low.push_back(i);
    } else {
      high.push_back(i);
    }
  }

  while (!high.empty() && !low.empty()) {
    int l = low.back();
    low.pop_back();
    int h = high.back();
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
  for (int i = 0; i < n; i++) {
    (*data_)[i].first = (*pr)[i];
  }
  for (size_t i = 0; i < high.size(); i++) {
    int idx = high[i];
    (*data_)[idx].first = 1.0;
    (*data_)[idx].second = idx;
  }
  for (size_t i = 0; i < low.size(); i++) {
    int idx = low[i];
    (*data_)[idx].first = 1.0;
    (*data_)[idx].second = idx;
  }
}

int FUCSCPUKernel::DistSamplerSample() {
  float r = RandFloat();
  int idx = Uniform(num_);
  if (r < (*data_)[idx].first) return idx;
  return (*data_)[idx].second;
}

float FUCSCPUKernel::ExpectedCountHelper(float p, int batch_size, int num_tries) {
  if (num_tries == batch_size) {
    return p * batch_size;
  }
  return -std::expm1(num_tries * std::log1p(-p));
}

float FUCSCPUKernel::Probability(int64_t value) {
  if (value < 0 || static_cast<size_t>(value) >= weights_.size()) {
    return 0.0;
  }
  return weights_.at(value) / total_weight_;
}

void FUCSCPUKernel::FillReservedIds(int32_t num_reserved_ids) {
  for (int32_t word_id = 0; word_id < num_reserved_ids; ++word_id) {
    if (word_id % num_shards_ == shard_) weights_.push_back(0.0);
  }
}

void FUCSCPUKernel::LoadFromFile(std::string vocab_file, float distortion) {
  std::ifstream file(vocab_file, std::ios::in);
  if (!file.good()) {
    MS_LOG(EXCEPTION) << "Fail to open the file [" << vocab_file.c_str() << "].";
  }

  std::string line;
  int32_t word_id = weights_.size();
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

void FUCSCPUKernel::LoadFromUnigrams(const std::vector<float> &unigrams, float distortion) {
  int32_t word_id = weights_.size();
  for (float w : unigrams) {
    if (word_id % num_shards_ == shard_) {
      w = std::pow(w, distortion);
      total_weight_ += w;
      weights_.push_back(w);
    }
    ++word_id;
  }
}

void FUCSCPUKernel::LaunchFUCS(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  auto true_classes = reinterpret_cast<int64_t *>(inputs[kIndex0]->addr);
  auto sampled_candidates = reinterpret_cast<int64_t *>(outputs[kIndex0]->addr);
  auto true_expected_count = reinterpret_cast<float *>(outputs[kIndex1]->addr);
  auto sampled_expected_count = reinterpret_cast<float *>(outputs[kIndex2]->addr);
  int64_t size = inputs[kIndex0]->size / sizeof(int64_t);

  used_result_index_ = kNumber4;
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
  if ((unsigned)range_max != weights_.size()) {
    MS_LOG(EXCEPTION) << "Check failed: range == weights_.size() ([" << range_max << "] vs. [" << weights_.size()
                      << "]).";
  }
  InitDistSampler(weights_);
  int batch_size = num_sampled;
  int num_tries;
  std::vector<int64_t> avoided_values;
  if (unique) {
    std::unordered_set<int64_t> used(batch_size);
    used.insert(avoided_values.begin(), avoided_values.end());
    int num_picked = 0;
    num_tries = 0;
    while (num_picked < batch_size) {
      num_tries++;
      int64_t value = DistSamplerSample();
      if (used.insert(value).second) {
        sampled_candidates[num_picked++] = value;
      }
    }
  } else {
    for (int i = 0; i < batch_size; i++) {
      sampled_candidates[i] = DistSamplerSample();
    }
    num_tries = batch_size;
  }

  if (num_sampled > 0) {
    for (int i = 0; i < batch_size; i++) {
      sampled_expected_count[i] = ExpectedCountHelper(Probability(sampled_candidates[i]), batch_size, num_tries);
    }
  }
  for (size_t i = 0; i < (unsigned)size; i++) {
    true_expected_count[i] = ExpectedCountHelper(Probability(true_classes[i]), batch_size, num_tries);
  }
}
}  // namespace kernel
}  // namespace mindspore
