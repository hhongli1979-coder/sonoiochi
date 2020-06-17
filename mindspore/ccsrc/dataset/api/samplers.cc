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

#include "dataset/include/samplers.h"

namespace mindspore {
namespace dataset {
namespace sampler {

  /// Function to create a Distributed Sampler.
  std::shared_ptr<Sampler> DistributedSampler(int64_t num_shards, int64_t shard_id,
                                              bool shuffle, int64_t num_samples,
                                              uint32_t seed) {
    // Do some input validation.
    if (num_shards <= 0) {
      MS_LOG(ERROR) << "DistributedSampler: invalid num_shards: " << num_shards;
      return nullptr;
    }

    if (shard_id < 0 || shard_id >= num_shards) {
      MS_LOG(ERROR) << "DistributedSampler: invalid input, shard_id: " << shard_id
                    << ", num_shards: " << num_shards;
      return nullptr;
    }

    if (num_samples < 0) {
      MS_LOG(ERROR) << "DistributedSampler: invalid num_samples: " << num_samples;
      return nullptr;
    }

    std::shared_ptr<Sampler> sampler = std::make_shared<dataset::DistributedSampler>(
                                                                          num_samples,
                                                                          num_shards,
                                                                          shard_id,
                                                                          shuffle, seed);
    return sampler;
  }

  /// Function to create a PK Sampler.
  std::shared_ptr<Sampler> PKSampler(int64_t num_val, bool shuffle,
                                     int64_t num_samples) {
    // Do some input validation.
    if (num_val <= 0) {
      MS_LOG(ERROR) << "PKSampler: invalid num_val: " << num_val;
      return nullptr;
    }

    if (num_samples < 0) {
      MS_LOG(ERROR) << "PKSampler: invalid num_samples: " << num_samples;
      return nullptr;
    }

    std::shared_ptr<Sampler> sampler = std::make_shared<dataset::PKSampler>(num_samples,
                                                                            num_val,
                                                                            shuffle);

    return sampler;
  }

  /// Function to create a Random Sampler.
  std::shared_ptr<Sampler> RandomSampler(bool replacement, int64_t num_samples) {
    // Do some input validation.
    if (num_samples < 0) {
      MS_LOG(ERROR) << "RandomSampler: invalid num_samples: " << num_samples;
      return nullptr;
    }

    bool reshuffle_each_epoch = true;
    std::shared_ptr<Sampler> sampler = std::make_shared<dataset::RandomSampler>(
                                                                   num_samples,
                                                                   replacement,
                                                                   reshuffle_each_epoch);

    return sampler;
  }

  /// Function to create a Sequential Sampler.
  std::shared_ptr<Sampler> SequentialSampler(int64_t start_index,
                                             int64_t num_samples) {
    // Do some input validation.
    if (num_samples < 0) {
      MS_LOG(ERROR) << "SequentialSampler: invalid num_samples: " << num_samples;
      return nullptr;
    }

    if (start_index < 0) {
      MS_LOG(ERROR) << "SequentialSampler: invalid start_index: " << start_index;
      return nullptr;
    }

    std::shared_ptr<Sampler> sampler = std::make_shared<dataset::SequentialSampler>(
                                                                            num_samples,
                                                                            start_index);

    return sampler;
  }

  /// Function to create a Subset Random Sampler.
  std::shared_ptr<Sampler> SubsetRandomSampler(const std::vector<int64_t> &indices,
                                               int64_t num_samples) {
    // Do some input validation.
    if (num_samples < 0) {
      MS_LOG(ERROR) << "SubsetRandomSampler: invalid num_samples: " << num_samples;
      return nullptr;
    }

    std::shared_ptr<Sampler> sampler = std::make_shared<dataset::SubsetRandomSampler>(
                                                                             num_samples,
                                                                             indices);

    return sampler;
  }

  /// Function to create a Weighted Random Sampler.
  std::shared_ptr<Sampler> WeightedRandomSampler(const std::vector<double> &weights,
                                                 int64_t num_samples,
                                                 bool replacement) {
    // Do some input validation.
    if (num_samples < 0) {
      MS_LOG(ERROR) << "WeightedRandomSampler: invalid num_samples: " << num_samples;
      return nullptr;
    }

    std::shared_ptr<Sampler> sampler = std::make_shared<dataset::WeightedRandomSampler>(
                                                                            num_samples,
                                                                            weights,
                                                                            replacement);

    return sampler;
  }

}  // namespace sampler
}  // namespace dataset
}  // namespace mindspore
