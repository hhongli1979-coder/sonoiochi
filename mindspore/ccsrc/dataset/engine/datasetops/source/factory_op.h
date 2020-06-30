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
#ifndef DATASET_ENGINE_DATASETOPS_SOURCE_FACTORY_OP_H_
#define DATASET_ENGINE_DATASETOPS_SOURCE_FACTORY_OP_H_
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dataset/engine/data_schema.h"
#include "dataset/engine/datasetops/parallel_op.h"
#include "dataset/engine/datasetops/source/io_block.h"
#include "dataset/engine/datasetops/source/sampler/sampler.h"
#include "dataset/util/queue.h"
#include "dataset/util/status.h"
#include "dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {
// Forward declares
template <typename T>
class Queue;
class DataBuffer;
class DataAdapter;

class FactoryOp : public ParallelOp, public RandomAccessOp {
 public:
  // The number of data adpaters can be:
  //   1. One adapter, if data adapter is thread sofe
  //   2. The nubmer of workers, if data adapter is not thread sofe
  // In case 2, the first adapter is kicked off when initialization,
  //   while the others are invoked when launching threads.
  //   2-phase is named as 'kPrimaryDataAdapter' and 'kSecondaryDataAdapter'
  enum DataAdapterType { kPrimaryDataAdapter, kSecondaryDataAdapter };

  // The nested builder class inside of the FactoryOp is used to help manage all of the arguments
  // for constructing it.  Use the builder by setting each argument with the provided set methods,
  // and then finally call the build method to execute the actual construction.
  class Builder {
   public:
    /// Constructor for Builder class of ImageFolderOp
    Builder();

    /// Destructor
    ~Builder() = default;

    /// Constructor for Builder class of ImageFolderOp
    /// @param op_ptr Operator pointer
    /// @return - The error code return
    Status Build(std::shared_ptr<FactoryOp> *op_ptr);

    /// Setter method
    Builder &SetDataAdapterName(const std::string &build_data_adapter_name) {
      build_data_adapter_name_ = build_data_adapter_name;
      return *this;
    }

    /// Setter method
    Builder &SetDataAdapterArgs(const py::handle &build_data_adapter_args) {
      build_data_adapter_args_ = ToJson(build_data_adapter_args);
      return *this;
    }

    /// Setter method
    Builder &SetDataAdapterArgsByJson(const nlohmann::json &build_data_adapter_args) {
      build_data_adapter_args_ = build_data_adapter_args;
      return *this;
    }

    /// Setter method
    Builder &SetRowsPerBuffer(int32_t rows_per_buffer) {
      build_rows_per_buffer_ = rows_per_buffer;
      return *this;
    }

    /// Setter method
    Builder &SetOpConnectorQueueSize(int32_t queue_size) {
      build_op_connector_queue_size_ = queue_size;
      return *this;
    }

    /// Setter method
    Builder &SetNumWorkers(int32_t num_workers) {
      build_num_workers_ = num_workers;
      return *this;
    }

    /// Setter method
    Builder &SetSampler(std::shared_ptr<Sampler> sampler) {
      build_sampler_ = std::move(sampler);
      return *this;
    }

    /// Setter method
    Builder &SetColumnsToLoad(const std::vector<std::string> &columns) {
      build_columns_to_load_ = columns;
      return *this;
    }

    /// Check validity of input args
    /// @return - The error code return
    Status SanityCheck() const;

   private:
    std::string build_data_adapter_name_;
    nlohmann::json build_data_adapter_args_;
    int32_t build_num_workers_;
    int32_t build_rows_per_buffer_;
    int32_t build_op_connector_queue_size_;
    std::shared_ptr<Sampler> build_sampler_;
    std::vector<std::string> build_columns_to_load_;
  };

  /// Constructor of the FactoryOp.
  /// @note The builder class should be used to call it
  /// @param data_adapter_name data adapter name
  /// @param data_adapter_args data adapter arguments
  /// @param num_workers number of workers
  /// @param rows_per_buffer The requested number of rows per buffer
  /// @param op_connector_queue_size The output connector queue size
  /// @param columns_to_load The list of columns to use (column name)
  /// @param sampler sampler pointer
  FactoryOp(const std::string &data_adapter_name, const nlohmann::json &data_adapter_args, int32_t num_workers,
            int32_t rows_per_buffer, int32_t op_connector_queue_size, const std::vector<std::string> &columns_to_load,
            std::shared_ptr<Sampler> sampler);

  /// Destructor
  ~FactoryOp() override = default;

  /// A print method typically used for debugging
  /// @param out - The output stream to write output to
  /// @param show_all - A bool to control if you want to show all info or just a summary
  void Print(std::ostream &out, bool show_all) const override;

  /// << Stream output operator overload
  /// @notes This allows you to write the debug print info using stream operators
  /// @param out - reference to the output stream being overloaded
  /// @param op - reference to the FactoryOp to display
  /// @return - the output stream must be returned
  friend std::ostream &operator<<(std::ostream &out, const FactoryOp &op) {
    op.Print(out, false);
    return out;
  }

  /// Worker thread pulls a number of IOBlock from IOBlock Queue, make a buffer and push it to Connector
  /// @param int32_t workerId - id of each worker
  /// @return Status - The error code return
  Status WorkerEntry(int32_t worker_id) override;

  /// Class functor operator () override.
  /// All Data set Ops operate by launching a thread (see ExecutionTree). This class functor will
  /// provide the master loop that drives the logic for performing the work.
  /// @return Status - The error code return
  Status operator()() override;

  /// Called first when function is called
  /// @return
  Status LaunchThreadAndInitOp();

  // Overrides base class reset method.  When an operator does a reset, it cleans up any state
  // info from it's previous execution and then initializes itself so that it can be executed
  // again.

  /// Reset in-between epoch
  /// @return Status - The error code return
  Status Reset() override;

  /// Count total rows
  /// @param data_adapter_name data adapter name
  /// @param data_adapter_args data adapter arguments, pybind handle type
  /// @param count count of rows
  /// @return Status - The error code return
  static Status CountTotalRows(const std::string &data_adapter_name, const py::handle &data_adapter_args,
                               int64_t *count);

  /// Count total rows
  /// @param data_adapter_name data adapter name
  /// @param data_adapter_args data adapter arguments, json type
  /// @param count count of rows
  /// @return Status - The error code return
  static Status CountTotalRowsByJson(const std::string &data_adapter_name,
                                     const nlohmann::json &build_data_adapter_args, int64_t *count);

  /// Getter method
  int32_t rows_per_buffer() const { return rows_per_buffer_; }

  /// Getter method
  std::vector<std::string> columns_to_load() const { return columns_to_load_; }

  /// Initialization
  /// @return Status - The error code return
  Status Init();

  /// Base-class override for NodePass visitor acceptor.
  /// @param p - Pointer to the NodePass to be accepted.
  /// @param modified - Whether this node visit modified the pipeline.
  /// @return - Status of the node visit.
  Status Accept(NodePass *p, bool *modified) override;

  /// Op name getter
  /// @return Name of the current Op
  std::string Name() const override { return "FactoryOp"; }

  /// Convert from python dict to json
  /// @param obj python dict object
  /// @return json data
  static nlohmann::json ToJson(const py::handle &obj);

 private:
  /// Initialize Sampler, calls sampler->Init() within
  /// @return Status - The error code return
  Status InitSampler();

  /// Fill buffer from reader
  /// @param keys row id
  /// @param fetched_buffer pointer of tensor buffer
  /// @param worker_id worker id
  /// @param buffer_id buffer id
  /// @return Status - The error code return
  Status FillBufferFromAdapter(const std::vector<int64_t> &keys, std::unique_ptr<DataBuffer> *fetched_buffer,
                               int32_t worker_id, const int64_t &buffer_id);

  /// Import data adapter configuration
  /// @return Status - The error code return
  Status ImportDataAdapterConf();

  /// Make data adapter pointer
  /// @return Status - The error code return
  static Status MakeDataAdapter(const std::string &data_adapter_name, std::shared_ptr<DataAdapter> *data_adapter);

  /// Initialize data adapter
  /// @param num_workers number of workers
  /// @param data_adapter_type data adapter type
  /// @return Status - The error code return
  Status InitDataAdapter(int32_t num_workers, DataAdapterType data_adapter_type);

  std::string data_adapter_name_;             // Data adapter name
  nlohmann::json data_adapter_args_;          // Data adapter arguments
  int32_t rows_per_buffer_;                   // The number of requested rows per buffer.
  std::shared_ptr<Sampler> sampler_;          // Sampler info
  std::vector<std::string> columns_to_load_;  // Columns to load from data set
  int64_t row_cnt_;                           // Total rows count
  int64_t buf_cnt_;                           // Buffer counter
  int64_t sampler_ind_;                       // Sample Indicator
  int32_t queue_size_;                        // Queue size
  std::shared_ptr<DataSchema> data_schema_;   // Data schema for column typing

  bool data_adapter_mappable_;
  bool data_adapter_thread_safe_;
  bool data_adapter_multi_workers_;
  bool data_adapter_do_shuffle_;
  bool data_adapter_do_shard_;
  bool data_adapter_do_sample_;

  std::vector<std::shared_ptr<DataAdapter>> data_adapters_;  // data adapter pointer

  WaitPost data_adapter_wait_post_;                    // Sync signal in-between threads
  QueueList<std::unique_ptr<IOBlock>> io_blk_queues_;  // message queue

  std::atomic<int32_t> ended_worker_;  // Counter of ended worker
};
}  // namespace dataset
}  // namespace mindspore
#endif  // DATASET_ENGINE_DATASETOPS_SOURCE_FACTORY_OP_H_
