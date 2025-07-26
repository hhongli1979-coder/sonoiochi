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

#include "kernel/cpu/sparse_cross_cpu_kernel.h"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <vector>
#include <unordered_map>
#include <memory>
#include <functional>
#include "mindspore/ops/op_def/math_ops.h"
#include "plugin/res_manager/cpu/cpu_device_address/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace sparse_cross_cpu {
namespace {
constexpr int64_t kInputsNum = 4;
constexpr int64_t kOutputsNum = 3;
constexpr int64_t kInputIndices = 0;
constexpr int64_t kInputValue = 1;
constexpr int64_t kInputShape = 2;
constexpr int64_t kInputdense = 3;
constexpr int64_t kOutputindecs = 0;
constexpr int64_t kOutputValue = 1;
constexpr int64_t kOutputShape = 2;
constexpr int64_t kSparseTensorRank = 2;
constexpr int64_t kIndexPairSize = 2;
constexpr int64_t kIndexTripleSize = 3;
constexpr uint64_t kHashMultiplier = 0xc6a4a7935bd1e995ULL;
constexpr uint64_t kMaxInt64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

// Global batch number for dense tensor processing
int64_t g_batch_size = 0;
}  // namespace

// Forward declarations
template <typename T>
class FeatureAccessor;

template <typename T>
class CrossProductGenerator;

template <typename T>
class HashBasedCrossProcessor;

// Base class for feature data access
template <typename T>
class FeatureAccessor {
 public:
  virtual ~FeatureAccessor() = default;
  virtual int64_t GetFeatureCount(int64_t batch_idx) const = 0;
  virtual T GetFeatureValue(int64_t batch_idx, int64_t feature_idx) const = 0;
  virtual bool IsValid() const = 0;
};

// Sparse tensor feature accessor implementation
template <typename T>
class SparseFeatureAccessor : public FeatureAccessor<T> {
 public:
  SparseFeatureAccessor(const std::vector<int64_t> &feature_values,
                        std::vector<int64_t> feature_counts,
                        std::vector<int64_t> feature_start_positions)
      : feature_values_(feature_values),
        feature_counts_(std::move(feature_counts)),
        feature_start_positions_(std::move(feature_start_positions)) {
    if (feature_counts_.size() != feature_start_positions_.size()) {
      MS_LOG(EXCEPTION) << "SparseFeatureAccessor: feature counts and start positions size mismatch.";
    }
  }

  int64_t GetFeatureCount(int64_t batch_idx) const override {
    return (batch_idx < static_cast<int64_t>(feature_counts_.size())) ? feature_counts_[batch_idx] : 0;
  }

  T GetFeatureValue(int64_t batch_idx, int64_t feature_idx) const override {
    const int64_t start_pos = feature_start_positions_[batch_idx];
    return static_cast<T>(feature_values_[start_pos + feature_idx]);
  }

  bool IsValid() const override { return !feature_values_.empty() && !feature_counts_.empty(); }

 private:
  const std::vector<int64_t> &feature_values_;
  std::vector<int64_t> feature_counts_;
  std::vector<int64_t> feature_start_positions_;
};

// Dense tensor feature accessor implementation
template <typename T>
class DenseFeatureAccessor : public FeatureAccessor<T> {
 public:
  explicit DenseFeatureAccessor(const std::vector<T> &tensor_data) : tensor_data_(tensor_data) {}

  int64_t GetFeatureCount(int64_t batch_idx) const override {
    return static_cast<int64_t>(tensor_data_.size()) / g_batch_size;
  }

  T GetFeatureValue(int64_t batch_idx, int64_t feature_idx) const override {
    const int64_t features_per_batch = static_cast<int64_t>(tensor_data_.size()) / g_batch_size;
    return tensor_data_[batch_idx * features_per_batch + feature_idx];
  }

  bool IsValid() const override { return !tensor_data_.empty() && g_batch_size > 0; }

 private:
  std::vector<T> tensor_data_;
};

// Cross product generator using iterative approach
template <typename T>
class CrossProductGenerator {
 public:
  explicit CrossProductGenerator(const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors,
                                int64_t batch_idx)
      : accessors_(accessors), batch_idx_(batch_idx), current_combination_(accessors.size(), 0) {
    InitializeGenerator();
  }

  bool HasNext() const { return has_next_; }

  std::vector<int64_t> GetNextCombination() {
    std::vector<int64_t> result = current_combination_;
    AdvanceToNextCombination();
    return result;
  }

 private:
  void InitializeGenerator() {
    has_next_ = true;
    for (const auto &accessor : accessors_) {
      if (accessor->GetFeatureCount(batch_idx_) == 0) {
        has_next_ = false;
        break;
      }
    }
  }

  void AdvanceToNextCombination() {
    bool carry = true;
    for (int64_t i = static_cast<int64_t>(current_combination_.size() - 1); i >= 0; --i) {
      if (carry) {
        ++current_combination_[i];
      }
      if (current_combination_[i] >= accessors_[i]->GetFeatureCount(batch_idx_)) {
        current_combination_[i] = 0;
      } else {
        carry = false;
        break;
      }
    }
    has_next_ = !carry;
  }

  const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors_;
  const int64_t batch_idx_;
  std::vector<int64_t> current_combination_;
  bool has_next_;
};

// Hash-based cross processor with improved hashing algorithm
template <typename T>
class HashBasedCrossProcessor {
 public:
  HashBasedCrossProcessor(const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors,
                         int64_t bucket_count, uint64_t hash_seed)
      : accessors_(accessors), bucket_count_(bucket_count), hash_seed_(hash_seed) {}

  int64_t ComputeCrossHash(int64_t batch_idx, const std::vector<int64_t> &combination) const {
    uint64_t hash_result = hash_seed_;

    for (size_t i = 0; i < combination.size(); ++i) {
      const uint64_t feature_value = static_cast<uint64_t>(accessors_[i]->GetFeatureValue(batch_idx, combination[i]));
      hash_result = CombineHashes(hash_result, feature_value);
    }

    if (bucket_count_ > 0) {
      return static_cast<int64_t>(hash_result % static_cast<uint64_t>(bucket_count_));
    } else {
      return static_cast<int64_t>(hash_result % kMaxInt64);
    }
  }

 private:
  uint64_t CombineHashes(uint64_t hash1, uint64_t hash2) const {
    const uint64_t mixed = hash2 * kHashMultiplier;
    const uint64_t shifted = (mixed >> 47) ^ mixed;
    return hash1 ^ (shifted * kHashMultiplier);
  }

  const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors_;
  const int64_t bucket_count_;
  const uint64_t hash_seed_;
};

// Output data manager
class OutputDataManager {
 public:
  OutputDataManager(int64_t total_cross_count, int64_t max_cross_per_batch)
      : indices_data_(total_cross_count, std::vector<int64_t>(kIndexPairSize, 0)),
        values_data_(total_cross_count, 0),
        total_count_(total_cross_count),
        max_cross_per_batch_(max_cross_per_batch) {}

  void SetCrossResult(int64_t batch_idx, int64_t cross_idx, int64_t cross_value) {
    const int64_t global_idx = batch_idx * max_cross_per_batch_ + cross_idx;
    if (global_idx < total_count_) {
      indices_data_[global_idx][0] = batch_idx;
      indices_data_[global_idx][1] = cross_idx;
      values_data_[global_idx] = cross_value;
    }
  }

  const std::vector<std::vector<int64_t>> &GetIndices() const { return indices_data_; }
  const std::vector<int64_t> &GetValues() const { return values_data_; }

 private:
  std::vector<std::vector<int64_t>> indices_data_;
  std::vector<int64_t> values_data_;
  const int64_t total_count_;
  const int64_t max_cross_per_batch_;
};

// Feature data extractor
class FeatureDataExtractor {
 public:
  static void ExtractSparseFeatures(const std::vector<std::vector<int64_t>> &indices_data,
                                   int64_t batch_size,
                                   std::vector<std::vector<int64_t>> *feature_counts,
                                   std::vector<std::vector<int64_t>> *feature_start_positions) {
    std::vector<int64_t> current_positions(indices_data.size(), 0);

    for (int64_t batch = 0; batch < batch_size; ++batch) {
      for (size_t tensor_idx = 0; tensor_idx < indices_data.size(); ++tensor_idx) {
        const auto &tensor_indices = indices_data[tensor_idx];
        const int64_t start_pos = current_positions[tensor_idx];
        int64_t feature_count = 0;

        while (current_positions[tensor_idx] < static_cast<int64_t>(tensor_indices.size() / kIndexPairSize) &&
               tensor_indices[current_positions[tensor_idx] * kIndexPairSize] == batch) {
          ++feature_count;
          ++current_positions[tensor_idx];
        }

        (*feature_counts)[tensor_idx].push_back(feature_count);
        (*feature_start_positions)[tensor_idx].push_back(start_pos);
      }
    }
  }
};

// Cross count calculator
template <typename T>
class CrossCountCalculator {
 public:
  static int64_t CalculateTotalCrossCount(const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors,
                                         int64_t batch_size) {
    int64_t total_count = 0;
    for (int64_t batch = 0; batch < batch_size; ++batch) {
      total_count += CalculateBatchCrossCount(accessors, batch);
    }
    return total_count;
  }

  static int64_t CalculateBatchCrossCount(const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors,
                                         int64_t batch_idx) {
    int64_t cross_count = 1;
    for (const auto &accessor : accessors) {
      const int64_t feature_count = accessor->GetFeatureCount(batch_idx);
      if (feature_count == 0) {
        return 0;
      }
      cross_count *= feature_count;
    }
    return cross_count;
  }

  static int64_t CalculateMaxCrossPerBatch(const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors,
                                          int64_t batch_size) {
    int64_t max_cross = 0;
    for (int64_t batch = 0; batch < batch_size; ++batch) {
      max_cross = std::max(max_cross, CalculateBatchCrossCount(accessors, batch));
    }
    return max_cross;
  }
};

// Main sparse cross processor
template <typename T, typename S>
class SparseCrossProcessor {
 public:
  static bool ProcessCross(const std::vector<std::vector<int64_t>> &indices_data,
                          const std::vector<std::vector<T>> &values_data,
                          const std::vector<std::vector<int64_t>> &shapes_data,
                          const std::vector<std::vector<S>> &dense_data,
                          const std::vector<kernel::KernelTensor *> &outputs,
                          int64_t bucket_count, uint64_t hash_seed) {
    // Determine batch size
    const int64_t batch_size = DetermineBatchSize(shapes_data, dense_data);
    g_batch_size = batch_size;

    // Create feature accessors
    auto accessors = CreateFeatureAccessors(indices_data, values_data, shapes_data, dense_data);

    // Calculate output dimensions
    const int64_t total_cross_count = CrossCountCalculator<T>::CalculateTotalCrossCount(accessors, batch_size);
    const int64_t max_cross_per_batch = CrossCountCalculator<T>::CalculateMaxCrossPerBatch(accessors, batch_size);

    // Create output manager
    OutputDataManager output_manager(total_cross_count, max_cross_per_batch);

    // Create hash processor
    HashBasedCrossProcessor<T> hash_processor(accessors, bucket_count, hash_seed);

    // Note: This is a static method, so we can't use this->parallel_search_info_
    // For now, we'll process sequentially. In a real implementation, you'd need
    // to pass the parallel search info from the kernel instance.
    for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
      ProcessBatch(batch_idx, accessors, hash_processor, output_manager);
    }

    // Copy results to output tensors
    return CopyResultsToOutputs(output_manager, outputs, batch_size, max_cross_per_batch);
  }

 private:
  static int64_t DetermineBatchSize(const std::vector<std::vector<int64_t>> &shapes_data,
                                   const std::vector<std::vector<S>> &dense_data) {
    if (!shapes_data.empty()) {
      return shapes_data[0][0];
    } else if (!dense_data.empty()) {
      return static_cast<int64_t>(dense_data[0].size());
    }
    return 0;
  }

  static std::vector<std::unique_ptr<FeatureAccessor<T>>> CreateFeatureAccessors(
      const std::vector<std::vector<int64_t>> &indices_data,
      const std::vector<std::vector<T>> &values_data,
      const std::vector<std::vector<int64_t>> &shapes_data,
      const std::vector<std::vector<S>> &dense_data) {
    std::vector<std::unique_ptr<FeatureAccessor<T>>> accessors;

    // Create sparse accessors
    const int64_t sparse_count = static_cast<int64_t>(shapes_data.size());
    std::vector<std::vector<int64_t>> feature_counts(sparse_count);
    std::vector<std::vector<int64_t>> feature_start_positions(sparse_count);

    FeatureDataExtractor::ExtractSparseFeatures(indices_data, g_batch_size, &feature_counts, &feature_start_positions);

    for (int64_t i = 0; i < sparse_count; ++i) {
      accessors.emplace_back(std::make_unique<SparseFeatureAccessor<T>>(
          values_data[i], std::move(feature_counts[i]), std::move(feature_start_positions[i])));
    }

    // Create dense accessors
    for (const auto &dense_tensor : dense_data) {
      accessors.emplace_back(std::make_unique<DenseFeatureAccessor<T>>(dense_tensor));
    }

    return accessors;
  }

  static void ProcessBatch(int64_t batch_idx,
                          const std::vector<std::unique_ptr<FeatureAccessor<T>>> &accessors,
                          const HashBasedCrossProcessor<T> &hash_processor,
                          OutputDataManager &output_manager) {
    CrossProductGenerator<T> generator(accessors, batch_idx);
    int64_t cross_idx = 0;

    while (generator.HasNext()) {
      const auto combination = generator.GetNextCombination();
      const int64_t cross_value = hash_processor.ComputeCrossHash(batch_idx, combination);
      output_manager.SetCrossResult(batch_idx, cross_idx, cross_value);
      ++cross_idx;
    }
  }

  static bool CopyResultsToOutputs(const OutputDataManager &output_manager,
                                  const std::vector<kernel::KernelTensor *> &outputs,
                                  int64_t batch_size, int64_t max_cross_per_batch) {
    auto indices_out = GetDeviceAddress<int64_t>(outputs, kOutputindecs);
    auto values_out = GetDeviceAddress<int64_t>(outputs, kOutputValue);
    auto shape_out = GetDeviceAddress<int64_t>(outputs, kOutputShape);

    const auto &indices_data = output_manager.GetIndices();
    const auto &values_data = output_manager.GetValues();

    // Copy indices data
    for (size_t i = 0; i < indices_data.size(); ++i) {
      indices_out[i * kIndexPairSize] = indices_data[i][0];
      indices_out[i * kIndexPairSize + 1] = indices_data[i][1];
    }

    // Copy values data
    for (size_t i = 0; i < values_data.size(); ++i) {
      values_out[i] = values_data[i];
    }

    // Set output shape
    shape_out[0] = batch_size;
    shape_out[1] = max_cross_per_batch;

    return true;
  }
};

// Calculate total output size for indices
int64_t CalculateOutputIndicesCount(const std::vector<std::vector<int64_t>> &indices_data,
                                   const std::vector<std::vector<int64_t>> &shapes_data,
                                   const std::vector<std::vector<int64_t>> &dense_data,
                                   const std::vector<kernel::KernelTensor *> &inputs,
                                   uint32_t sparse_tensor_count) {
  const int64_t batch_size = shapes_data[0][0];
  std::vector<std::vector<int64_t>> row_counts(sparse_tensor_count, std::vector<int64_t>(batch_size, 0));

  // Count features per batch for each sparse tensor
  for (uint32_t tensor_idx = 0; tensor_idx < sparse_tensor_count; ++tensor_idx) {
    for (size_t idx = 0; idx < indices_data[tensor_idx].size(); idx += kIndexPairSize) {
      const int64_t row = indices_data[tensor_idx][idx];
      if (row < batch_size) {
        ++row_counts[tensor_idx][row];
      }
    }
  }

  // Calculate dense tensor feature counts
  const uint32_t dense_count = static_cast<uint32_t>(inputs.size() - sparse_tensor_count * kIndexTripleSize);
  std::vector<int64_t> dense_features_per_batch(dense_count);
  for (uint32_t dense_idx = 0; dense_idx < dense_count; ++dense_idx) {
    dense_features_per_batch[dense_idx] = static_cast<int64_t>(dense_data[dense_idx].size()) / batch_size;
  }

  // Calculate total cross count
  int64_t total_indices = 0;
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    int64_t batch_cross_count = 1;

    // Multiply sparse tensor features
    for (uint32_t tensor_idx = 0; tensor_idx < sparse_tensor_count; ++tensor_idx) {
      batch_cross_count *= row_counts[tensor_idx][batch];
    }

    // Multiply dense tensor features
    for (uint32_t dense_idx = 0; dense_idx < dense_count; ++dense_idx) {
      batch_cross_count *= dense_features_per_batch[dense_idx];
    }

    total_indices += batch_cross_count;
  }

  return total_indices;
}

bool SparseCrossCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  hash_key_ = static_cast<uint64_t>(GetValue<int64_t>(primitive_->GetAttr("hash_key")));
  hash_out_ = GetValue<bool>(primitive_->GetAttr("hashed_output"));
  num_buckets_ = GetValue<int64_t>(primitive_->GetAttr("num_buckets"));
  return true;
}

int SparseCrossCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
  auto ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK && ret != KRET_UNKNOWN_OUT_SHAPE) {
    return ret;
  }

  N_ = GetValue<int64_t>(primitive_->GetAttr("N"));
  return KRET_OK;
}

void SparseCrossCpuKernelMod::UpdateOutputShapeAndSize(const std::vector<KernelTensor *> &inputs,
                                                       const std::vector<KernelTensor *> &outputs) {
  outputs[kIndex0]->SetShapeVector(ShapeVector({indices_row_, kSparseTensorRank}));
  outputs[kIndex1]->SetShapeVector(ShapeVector({indices_row_}));
  outputs[kIndex2]->SetShapeVector(ShapeVector({kSparseTensorRank}));
  outputs[kIndex0]->set_size(LongToSize(indices_row_ * kSparseTensorRank) *
                             UnitSizeInBytes(outputs[kIndex0]->dtype_id()));
  outputs[kIndex1]->set_size(LongToSize(indices_row_) * UnitSizeInBytes(outputs[kIndex1]->dtype_id()));
  outputs[kIndex2]->set_size(LongToSize(kSparseTensorRank) * UnitSizeInBytes(outputs[kIndex2]->dtype_id()));
}

template <typename T, typename S>
bool SparseCrossCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                           const std::vector<kernel::KernelTensor *> &,
                                           const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputsNum, kernel_name_);

  const uint32_t sparse_tensor_count = static_cast<uint32_t>(N_);

  // Validate input shapes
  const size_t expected_shape_size = inputs[kInputShape * sparse_tensor_count]->size() / sizeof(int64_t);
  for (uint32_t i = 0; i < sparse_tensor_count; ++i) {
    const size_t actual_shape_size = inputs[kInputShape * sparse_tensor_count + i]->size() / sizeof(int64_t);
    if (actual_shape_size != expected_shape_size) {
      MS_LOG(EXCEPTION) << "For op " << kernel_name_ << ", sparse tensor " << i
                        << " shape dims is " << actual_shape_size
                        << ", not equal to first tensor dims: " << expected_shape_size;
    }
  }

  // Extract input data
  std::vector<std::vector<int64_t>> indices_data(sparse_tensor_count);
  std::vector<std::vector<int64_t>> values_data(sparse_tensor_count);
  std::vector<std::vector<int64_t>> shapes_data(sparse_tensor_count);

  for (uint32_t i = 0; i < sparse_tensor_count; ++i) {
    // Extract indices
    auto indices_ptr = static_cast<int64_t *>(inputs[kInputIndices + i]->device_ptr());
    const uint32_t indices_size = inputs[kInputIndices + i]->size() / sizeof(int64_t);
    indices_data[i].assign(indices_ptr, indices_ptr + indices_size);

    // Extract values
    auto values_ptr = static_cast<int64_t *>(inputs[kInputValue * sparse_tensor_count + i]->device_ptr());
    const uint32_t values_size = inputs[kInputValue * sparse_tensor_count + i]->size() / sizeof(int64_t);
    values_data[i].assign(values_ptr, values_ptr + values_size);

    // Extract shapes
    auto shapes_ptr = static_cast<int64_t *>(inputs[kInputShape * sparse_tensor_count + i]->device_ptr());
    const uint32_t shapes_size = inputs[kInputShape * sparse_tensor_count + i]->size() / sizeof(int64_t);
    shapes_data[i].assign(shapes_ptr, shapes_ptr + shapes_size);
  }

  // Extract dense data
  const uint32_t dense_count = inputs.size() - sparse_tensor_count * kIndexTripleSize;
  std::vector<std::vector<int64_t>> dense_data(dense_count);

  for (uint32_t i = 0; i < dense_count; ++i) {
    auto dense_ptr = static_cast<int64_t *>(inputs[kInputdense * sparse_tensor_count + i]->device_ptr());
    const uint32_t dense_size = inputs[kInputdense * sparse_tensor_count + i]->size() / sizeof(int64_t);
    dense_data[i].assign(dense_ptr, dense_ptr + dense_size);
  }

  // Calculate output indices count
  indices_row_ = CalculateOutputIndicesCount(indices_data, shapes_data, dense_data, inputs, sparse_tensor_count);

  // Validate hash output requirement
  if (!hash_out_) {
    MS_EXCEPTION(TypeError) << "For Op " << kernel_name_
                            << ", only int64 is supported, so hashed_output must be true";
    return false;
  }

  // Process sparse cross
  return SparseCrossProcessor<int64_t, int64_t>::ProcessCross(
      indices_data, values_data, shapes_data, dense_data, outputs, num_buckets_, hash_key_);
}

const std::vector<std::pair<KernelAttr, SparseCrossCpuKernelMod::KernelRunFunc>> &SparseCrossCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, SparseCrossCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddSkipCheckAttr(true), &SparseCrossCpuKernelMod::LaunchKernel<int64_t, int64_t>},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseCross, SparseCrossCpuKernelMod);
}  // namespace sparse_cross_cpu
}  // namespace kernel
}  // namespace mindspore
