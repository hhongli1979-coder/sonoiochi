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

#ifndef DATASET_API_SAMPLERS_H_
#define DATASET_API_SAMPLERS_H_

#include <vector>
#include <memory>

#include "dataset/engine/datasetops/source/sampler/sampler.h"
#include "dataset/engine/datasetops/source/sampler/distributed_sampler.h"
#include "dataset/engine/datasetops/source/sampler/random_sampler.h"
#include "dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "dataset/engine/datasetops/source/sampler/subset_random_sampler.h"
#include "dataset/engine/datasetops/source/sampler/weighted_random_sampler.h"
#include "dataset/engine/datasetops/source/sampler/pk_sampler.h"

namespace mindspore {
namespace dataset {
namespace sampler {

  /// Function to create a Distributed Sampler.
  /// @notes A Sampler that access a shard of the dataset.
  /// @param num_shards - Number of shards to divide the dataset into.
  /// @param shard_id - Shard ID of the current shard within num_shards.
  /// @param shuffle - If true, the indices are shuffled.
  /// @param num_samples - The number of samples to draw (default to all elements).
  /// @param seed - The seed in use when shuffle is true.
  /// @return Shared pointer to the current Sampler.
  std::shared_ptr<Sampler> DistributedSampler(int64_t num_shards, int64_t shard_id,
                                              bool shuffle = true,
                                              int64_t num_samples = 0,
                                              uint32_t seed = 1);

  /// Function to create a PK Sampler.
  /// @notes Samples K elements for each P class in the dataset.
  ///        This will sample all classes.
  /// @param num_val - Number of elements to sample for each class.
  /// @param shuffle - If true, the class IDs are shuffled.
  /// @param num_samples - The number of samples to draw (default to all elements).
  /// @return Shared pointer to the current Sampler.
  std::shared_ptr<Sampler> PKSampler(int64_t num_val, bool shuffle = false,
                                     int64_t num_samples = 0);

  /// Function to create a Random Sampler.
  /// @notes Samples the elements randomly.
  /// @param replacement - If True, put the sample ID back for the next draw.
  /// @param num_samples - The number of samples to draw (default to all elements).
  /// @return Shared pointer to the current Sampler.
  std::shared_ptr<Sampler> RandomSampler(bool replacement = false,
                                         int64_t num_samples = 0);

  /// Function to create a Sequential Sampler.
  /// @notes Samples the dataset elements sequentially, same as not having a sampler.
  /// @param start_index - Index to start sampling at (dafault to start at first id).
  /// @param num_samples - The number of samples to draw (default to all elements).
  /// @return Shared pointer to the current Sampler.
  std::shared_ptr<Sampler> SequentialSampler(int64_t start_index = 0,
                                             int64_t num_samples = 0);

  /// Function to create a Subset Random Sampler.
  /// @notes Samples the elements randomly from a sequence of indices.
  /// @param indices - A vector sequence of indices.
  /// @param num_samples - The number of samples to draw (default to all elements).
  /// @return Shared pointer to the current Sampler.
  std::shared_ptr<Sampler> SubsetRandomSampler(const std::vector<int64_t> &indices,
                                               int64_t num_samples = 0);

  /// Function to create a Weighted Random Sampler.
  /// @notes Samples the elements from [0, len(weights) - 1] randomly with the given
  ///        weights (probabilities).
  /// @param weights - A vector sequence of weights, not necessarily summing up to 1.
  /// @param num_samples - The number of samples to draw (default to all elements).
  /// @param replacement - If True, put the sample ID back for the next draw.
  /// @return Shared pointer to the current Sampler.
  std::shared_ptr<Sampler> WeightedRandomSampler(const std::vector<double> &weights,
                                                 int64_t num_samples = 0,
                                                 bool replacement = true);

}  // namespace sampler
}  // namespace dataset
}  // namespace mindspore

#endif // DATASET_API_SAMPLERS_H_
