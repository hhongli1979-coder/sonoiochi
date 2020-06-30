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
#ifndef DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_DATA_ADAPTER_H_
#define DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_DATA_ADAPTER_H_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dataset/core/tensor.h"
#include "dataset/engine/data_buffer.h"
#include "dataset/engine/data_schema.h"
#include "dataset/engine/execution_tree.h"
#include "dataset/util/status.h"

namespace mindspore {
namespace dataset {

class DataAdapter {
 public:
  // Constructor
  DataAdapter()
      : num_rows_(0),
        data_schema_({}),
        num_workers_(1),
        worker_id_(0),
        do_shuffle_(false),
        do_shard_(false),
        do_sample_(false),
        tree_(nullptr),
        columns_to_load_({}) {}

  // Default destructor
  virtual ~DataAdapter() = default;

  /// Open data adapter
  /// @param data_adapter_args data adapter arguments
  /// @param num_workers number of workers
  /// @param worker_id worker id
  /// @return Status - The error code return
  virtual Status Open(const nlohmann::json &dataset_args, int32_t num_workers, int32_t worker_id) = 0;

  virtual Status PreScan(ExecutionTree *tree, const int32_t &queue_size) { return Status::OK(); }

  /// Get configuration parameter
  /// @param conf data adapter configuration, json format
  /// @return Status - The error code return
  virtual Status GetConfiguration(std::shared_ptr<std::string> *conf) = 0;

  /// Close data adapter
  /// @return Status - The error code return
  virtual Status Close() { return Status::OK(); }

  /// Reset in-between epoch
  /// @return Status - The error code return
  virtual Status Reset() { return Status::OK(); }

  /// Get next row by ID
  /// @param row_id row id
  /// @param tensor_row  row data with tensor format
  /// @param worker_id worker id
  /// @return Status - The error code return
  virtual Status GetNextById(const int64_t &row_id, TensorRow *tensor_row, int32_t worker_id) { return Status::OK(); }

  /// Open data adapter
  /// @param tensor_row  row data with tensor format
  /// @param worker_id worker id
  /// @return Status - The error code return
  virtual Status GetNext(TensorRow *tensor_row, int32_t worker_id) { return Status::OK(); }

  /// Count total rows
  /// @param data_adapter_args data adapter arguments
  /// @param count count of rows
  /// @return Status - The error code return
  virtual Status CountTotalRows(const nlohmann::json &dataset_args, int64_t *count) { return Status::OK(); }

  /// Getter method
  Status GetNumRows(int64_t *count) const {
    *count = num_rows_;
    return Status::OK();
  }

  /// Getter method
  Status GetSchema(std::shared_ptr<DataSchema> *data_schema) {
    *data_schema = std::make_shared<DataSchema>(data_schema_);
    return Status::OK();
  }

  /// Getter method
  Status GetColumnsToLoad(std::shared_ptr<std::vector<std::string>> *columns_to_load) {
    *columns_to_load = std::make_shared<std::vector<std::string>>(columns_to_load_);
    return Status::OK();
  }

  /// Setter method
  Status SetColumnsToLoad(const std::vector<std::string> &columns_to_load) {
    columns_to_load_ = columns_to_load;
    return Status::OK();
  }

  /// Setter method
  Status SetDoShuffle(bool do_shuffle) {
    do_shuffle_ = do_shuffle;
    return Status::OK();
  }

  /// Setter method
  Status SetDoShard(bool do_shard) {
    do_shard_ = do_shard;
    return Status::OK();
  }

  /// Setter method
  Status SetDoSample(bool do_sample) {
    do_sample_ = do_sample;
    return Status::OK();
  }

  /// Setter method
  Status SetTree(ExecutionTree *tree) {
    tree_ = tree;
    return Status::OK();
  }

 protected:
  int64_t num_rows_;                          // Number of rows in data set
  DataSchema data_schema_;                    // Schema of data set
  int32_t num_workers_;                       // Number of workers
  int32_t worker_id_;                         // Worker ID
  bool do_shuffle_;                           // If supporting shuffle
  bool do_shard_;                             // If supporting  sharding
  bool do_sample_;                            // If supporting sample
  ExecutionTree *tree_;                       // Execution tree
  std::vector<std::string> columns_to_load_;  // Columns to load from data set
};
}  // namespace dataset
}  // namespace mindspore

#endif  // DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_DATA_ADAPTER_H_
