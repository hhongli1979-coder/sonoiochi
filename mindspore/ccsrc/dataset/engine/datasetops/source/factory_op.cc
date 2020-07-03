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

#include "dataset/engine/datasetops/source/factory_op.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <utility>
#include "common/utils.h"
#include "dataset/core/config_manager.h"
#include "dataset/core/constants.h"
#include "dataset/core/global_context.h"
#include "dataset/engine/data_buffer.h"
#include "dataset/engine/datasetops/dataset_op.h"
#include "dataset/engine/db_connector.h"
#include "dataset/engine/datasetops/source/plugin/data_adapter_registry.h"
#include "dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "dataset/engine/execution_tree.h"
#include "dataset/engine/opt/pass.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace dataset {
// Builder constructor.  Creates the builder object.
FactoryOp::Builder::Builder() : build_sampler_(nullptr) {
  // Some arguments to the FactoryOp constructor have a default argument that is taken
  // from the client config.
  // The user may choose to change these values for the construction of the StorageOp by
  // using the various builder set methods.

  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  build_data_adapter_name_ = "";
  build_data_adapter_args_ = {};
  build_num_workers_ = cfg->num_parallel_workers();
  build_rows_per_buffer_ = cfg->rows_per_buffer();
  build_op_connector_queue_size_ = cfg->op_connector_size();
}

// The builder "build" method creates the final object.
Status FactoryOp::Builder::Build(std::shared_ptr<FactoryOp> *ptr) {
  std::shared_ptr<FactoryOp> factory_op;

  if (build_data_adapter_args_.empty()) {
    RETURN_STATUS_UNEXPECTED("Building a FactoryOp that has not provided arguments.");
  }

  RETURN_IF_NOT_OK(SanityCheck());
  if (build_sampler_ == nullptr) {
    const int64_t num_samples = 0;  // default num samples of 0 means to sample entire set of data
    const int64_t start_index = 0;
    build_sampler_ = std::make_shared<SequentialSampler>(start_index, num_samples);
  }

  factory_op = std::make_shared<FactoryOp>(build_data_adapter_name_, build_data_adapter_args_, build_num_workers_,
                                           build_rows_per_buffer_, build_op_connector_queue_size_,
                                           build_columns_to_load_, build_sampler_);

  RETURN_IF_NOT_OK(factory_op->Init());
  *ptr = std::move(factory_op);
  return Status::OK();
}

Status FactoryOp::Builder::SanityCheck() const { return Status::OK(); }

nlohmann::json FactoryOp::ToJson(const py::handle &obj) {
  if (obj.is_none()) {
    return nullptr;
  }

  if (py::isinstance<py::bool_>(obj)) {
    return obj.cast<bool>();
  }
  if (py::isinstance<py::int_>(obj)) {
    return obj.cast<int64_t>();
  }
  if (py::isinstance<py::float_>(obj)) {
    return obj.cast<double>();
  }
  if (py::isinstance<py::str>(obj)) {
    return obj.cast<std::string>();
  }

  if (py::isinstance<py::list>(obj)) {
    auto out = nlohmann::json::array();
    std::transform(obj.begin(), obj.end(), std::back_inserter(out),
                   [](py::handle el) -> nlohmann::json { return ToJson(el); });
    return out;
  }
  if (py::isinstance<py::dict>(obj)) {
    auto out = nlohmann::json::object();
    for (const py::handle key : obj) {
      out[py::str(key).cast<std::string>()] = ToJson(obj[key]);
    }
    return out;
  }
  MS_LOG(ERROR) << "Python object convert to json failed";
  return nlohmann::json();
}

// Constructor of the FactoryOp.
FactoryOp::FactoryOp(const std::string &data_adapter_name, const nlohmann::json &data_adapter_args, int32_t num_workers,
                     int32_t rows_per_buffer, int32_t op_connector_queue_size,
                     const std::vector<std::string> &columns_to_load, std::shared_ptr<Sampler> sampler)
    : ParallelOp(num_workers, op_connector_queue_size),
      data_adapter_name_(std::move(data_adapter_name)),
      data_adapter_args_(data_adapter_args),
      rows_per_buffer_(rows_per_buffer),
      sampler_(std::move(sampler)),
      columns_to_load_(std::move(columns_to_load)),
      data_adapter_mappable_(false),
      data_adapter_thread_safe_(false),
      data_adapter_multi_workers_(false),
      data_adapter_do_shuffle_(false),
      data_adapter_do_shard_(false),
      data_adapter_do_sample_(false),
      row_cnt_(0),
      buf_cnt_(0),
      sampler_ind_(0),
      queue_size_(op_connector_queue_size),
      ended_worker_(0) {
  io_blk_queues_.Init(num_workers_, op_connector_queue_size);
}

Status FactoryOp::ImportDataAdapterConf() {
  if (data_adapters_.empty()) {
    RETURN_STATUS_UNEXPECTED("Data Adapter not exists, failed to get conf.");
  }
  std::shared_ptr<std::string> conf;
  RETURN_IF_NOT_OK(data_adapters_.front()->GetConfiguration(&conf));
  nlohmann::json row = nlohmann::json::parse(*conf);

  data_adapter_mappable_ = row["mappable"].get<bool>();
  data_adapter_do_shuffle_ = row["hasShuffle"].get<bool>();
  data_adapter_do_shard_ = row["hasShard"].get<bool>();
  data_adapter_do_sample_ = row["hasSample"].get<bool>();
  data_adapter_thread_safe_ = (row.find("threadSafe") != row.end() ? row["threadSafe"].get<bool>() : false);
  data_adapter_multi_workers_ = (row.find("multiWorkers") != row.end() ? row["multiWorkers"].get<bool>() : false);

  return Status::OK();
}

Status FactoryOp::MakeDataAdapter(const std::string &data_adapter_name, std::shared_ptr<DataAdapter> *data_adapter) {
  *data_adapter = std::shared_ptr<DataAdapter>(DataAdapterRegistry<DataAdapter>::create(data_adapter_name));
  if (*data_adapter == nullptr) {
    RETURN_STATUS_UNEXPECTED("Unexpected plugin name");
  }
  return Status::OK();
}

Status FactoryOp::InitDataAdapter(int32_t num_workers, DataAdapterType data_adapter_type) {
  uint32_t i_start = data_adapter_type == kPrimaryDataAdapter ? 0 : 1;
  uint32_t i_end = data_adapter_type == kPrimaryDataAdapter ? 1 : num_workers;
  for (uint32_t i = i_start; i < i_end; i++) {
    std::shared_ptr<DataAdapter> data_adapter;
    RETURN_IF_NOT_OK(MakeDataAdapter(data_adapter_name_, &data_adapter));
    data_adapters_.push_back(data_adapter);
    RETURN_IF_NOT_OK(data_adapters_.back()->Open(data_adapter_args_, num_workers_, i));
  }

  return Status::OK();
}

Status FactoryOp::Init() {
  RETURN_IF_NOT_OK(InitDataAdapter(num_workers_, kPrimaryDataAdapter));
  RETURN_IF_NOT_OK(ImportDataAdapterConf());
  RETURN_IF_NOT_OK(data_adapters_.front()->GetNumRows(&num_rows_));
  RETURN_IF_NOT_OK(data_adapters_.front()->GetSchema(&data_schema_));

  MS_LOG(DEBUG) << "num_rows in init: " << num_rows_;
  MS_LOG(DEBUG) << "data schema, # of columns: " << data_schema_->NumColumns();
  for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
    column_name_id_map_[data_schema_->column(i).name()] = i;
  }
  return Status::OK();
}

// A print method typically used for debugging
void FactoryOp::Print(std::ostream &out, bool show_all) const {
  // Always show the id and name as first line regardless if this summary or detailed print
  out << "(" << std::setw(2) << operator_id_ << ") <FactoryOp>:";
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows : " << num_rows_ << "\nRows per buffer : " << rows_per_buffer_ << "\n\n";
  }
}

Status FactoryOp::WorkerEntry(int32_t worker_id) {
  TaskManager::FindMe()->Post();
  int64_t buffer_id = worker_id;
  std::unique_ptr<IOBlock> io_block;
  RETURN_IF_NOT_OK(io_blk_queues_[worker_id]->PopFront(&io_block));
  while (io_block != nullptr) {
    if (io_block->eoe()) {
      RETURN_IF_NOT_OK(
        out_connector_->Add(worker_id, std::move(std::make_unique<DataBuffer>(0, DataBuffer::kDeBFlagEOE))));
      RETURN_IF_NOT_OK(io_blk_queues_[worker_id]->PopFront(&io_block));
      buffer_id = worker_id;
      continue;
    }
    if (io_block->eof()) {
      RETURN_IF_NOT_OK(
        out_connector_->Add(worker_id, std::move(std::make_unique<DataBuffer>(0, DataBuffer::kDeBFlagEOF))));
      RETURN_IF_NOT_OK(io_blk_queues_[worker_id]->PopFront(&io_block));
      continue;
    }

    // get keys
    std::vector<int64_t> keys;
    RETURN_IF_NOT_OK(io_block->GetKeys(&keys));

    // Wrap up tasks
    if (keys.empty()) {
      int32_t ended_worker_in_point = ++ended_worker_;
      if (ended_worker_in_point >= num_workers_) {
        for (const auto &adapter : data_adapters_) {
          RETURN_IF_NOT_OK(adapter->Close());
        }
      }
      return Status::OK();  // empty key is a quit signal for workers
    }

    // Get the next buffer. Push it up to the output connector.
    std::unique_ptr<DataBuffer> fetched_buffer;
    RETURN_IF_NOT_OK(FillBufferFromAdapter(keys, &fetched_buffer, worker_id, buffer_id));
    RETURN_IF_NOT_OK(out_connector_->Add(worker_id, std::move(fetched_buffer)));
    RETURN_IF_NOT_OK(io_blk_queues_[worker_id]->PopFront(&io_block));

    buffer_id += num_workers_;
  }
  RETURN_STATUS_UNEXPECTED("Unexpected nullptr received in worker");
}

Status FactoryOp::FillBufferFromAdapter(const std::vector<int64_t> &keys, std::unique_ptr<DataBuffer> *fetched_buffer,
                                        int32_t worker_id, const int64_t &buffer_id) {
  *fetched_buffer = std::make_unique<DataBuffer>(buffer_id, DataBuffer::kDeBFlagNone);
  std::unique_ptr<TensorQTable> tensor_table = std::make_unique<TensorQTable>();
  auto &adapter = data_adapter_thread_safe_ ? data_adapters_.front() : data_adapters_[worker_id];
  if (data_adapter_mappable_) {
    // Mappable dataset
    for (const int64_t &row_id : keys) {
      TensorRow tensor_row;
      RETURN_IF_NOT_OK(adapter->GetNextById(row_id, &tensor_row, worker_id));
      if (tensor_row.empty()) break;
      tensor_table->push_back(std::move(tensor_row));
    }
  } else if (data_adapter_multi_workers_) {
    // Non-appable dataset, and data adpater can figure out worker
    for (const int64_t &row_id : keys) {
      TensorRow tensor_row;
      RETURN_IF_NOT_OK(adapter->GetNext(&tensor_row, worker_id));
      if (tensor_row.empty()) break;
      tensor_table->push_back(std::move(tensor_row));
    }
  } else {
    // Non-appable dataset, and data adpater can NOT figure out worker
    for (const int64_t &row_id : keys) {
      TensorRow tensor_row;
      for (uint32_t i = 0; i < num_workers_; i++) {
        TensorRow tensor_row_tmp;
        RETURN_IF_NOT_OK(adapter->GetNext(&tensor_row_tmp, worker_id));
        if (tensor_row_tmp.empty()) break;
        if (i == worker_id) {
          tensor_row = std::move(tensor_row_tmp);
        }
      }
      if (tensor_row.empty()) break;
      tensor_table->push_back(std::move(tensor_row));
    }
  }

  // Replace the TensorTable in DataBuffer with the new one.
  (*fetched_buffer)->set_tensor_table(std::move(tensor_table));
  return Status::OK();
}

// Class functor operator () override.
// All dataset ops operate by launching a thread (see ExecutionTree). This class functor will
// provide the master loop that drives the logic for performing the work
// Main logic, Register Queue with TaskGroup, launch all threads and do the functor's work
Status FactoryOp::operator()() {
  RETURN_IF_NOT_OK(LaunchThreadAndInitOp());
  // Compute how many buffers we would need to accomplish rowsPerBuffer

  RETURN_IF_NOT_OK(data_adapters_.front()->GetNumRows(&num_rows_));

  std::unique_ptr<DataBuffer> sampler_buffer;
  RETURN_IF_NOT_OK(sampler_->GetNextSample(&sampler_buffer));
  while (true) {  // each iterator is 1 epoch
    std::vector<int64_t> keys;
    keys.reserve(rows_per_buffer_);
    while (!sampler_buffer->eoe()) {
      TensorRow sample_row;
      RETURN_IF_NOT_OK(sampler_buffer->PopRow(&sample_row));
      std::shared_ptr<Tensor> sample_ids = sample_row[0];
      for (auto itr = sample_ids->begin<int64_t>(); itr != sample_ids->end<int64_t>(); ++itr) {
        if ((*itr) >= num_rows_) continue;  // index out of bound, skipping
        keys.push_back(*itr);
        row_cnt_++;
        if (row_cnt_ % rows_per_buffer_ == 0) {
          RETURN_IF_NOT_OK(
            io_blk_queues_[buf_cnt_++ % num_workers_]->Add(std::make_unique<IOBlock>(keys, IOBlock::kDeIoBlockNone)));
          keys.clear();
        }
      }
      RETURN_IF_NOT_OK(sampler_->GetNextSample(&sampler_buffer));
    }
    if (!keys.empty()) {
      RETURN_IF_NOT_OK(
        io_blk_queues_[(buf_cnt_++) % num_workers_]->Add(std::make_unique<IOBlock>(keys, IOBlock::kDeIoBlockNone)));
    }
    if (!BitTest(op_ctrl_flags_, kDeOpRepeated) || BitTest(op_ctrl_flags_, kDeOpLastRepeat)) {
      RETURN_IF_NOT_OK(
        io_blk_queues_[(buf_cnt_++) % num_workers_]->Add(std::make_unique<IOBlock>(IOBlock::kDeIoBlockFlagEoe)));
      RETURN_IF_NOT_OK(
        io_blk_queues_[(buf_cnt_++) % num_workers_]->Add(std::make_unique<IOBlock>(IOBlock::kDeIoBlockFlagEof)));
      for (int32_t i = 0; i < num_workers_; i++) {
        RETURN_IF_NOT_OK(io_blk_queues_[i]->Add(
          std::move(std::make_unique<IOBlock>(std::vector<int64_t>(), IOBlock::kDeIoBlockNone))));
      }
      return Status::OK();
    } else {  // not the last repeat. Acquire lock, sleeps master thread, wait for the wake-up from reset
      RETURN_IF_NOT_OK(
        io_blk_queues_[(buf_cnt_++) % num_workers_]->Add(std::make_unique<IOBlock>(IOBlock::kDeIoBlockFlagEoe)));

      // reset our buffer count and go to loop again.
      RETURN_IF_NOT_OK(data_adapter_wait_post_.Wait());
      data_adapter_wait_post_.Clear();
      RETURN_IF_NOT_OK(sampler_->GetNextSample(&sampler_buffer));
    }
  }
}

// Overrides base class reset method.  When an operator does a reset, it cleans up any state
// info from it's previous execution and then initializes itself so that it can be executed
// again.
Status FactoryOp::Reset() {
  RETURN_IF_NOT_OK(sampler_->ResetSampler());
  row_cnt_ = 0;
  for (const auto &adapter : data_adapters_) {
    RETURN_IF_NOT_OK(adapter->Reset());
  }
  data_adapter_wait_post_.Set();
  return Status::OK();
}

// hand shake with Sampler, allow Sampler to call RandomAccessOp's functions to get NumRows
Status FactoryOp::InitSampler() {
  RETURN_IF_NOT_OK(sampler_->HandshakeRandomAccessOp(this));
  return Status::OK();
}

Status FactoryOp::LaunchThreadAndInitOp() {
  if (tree_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("tree_ not set");
  }
  RETURN_IF_NOT_OK(data_adapters_.front()->PreScan(tree_, queue_size_));
  RETURN_IF_NOT_OK(data_adapters_.front()->GetNumRows(&num_rows_));
  MS_LOG(DEBUG) << "num_rows after pre-scan: " << num_rows_;
  if (!data_adapter_thread_safe_) {
    RETURN_IF_NOT_OK(InitDataAdapter(num_workers_, kSecondaryDataAdapter));
  }

  RETURN_IF_NOT_OK(io_blk_queues_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(data_adapter_wait_post_.Register(tree_->AllTasks()));
  // Launch main workers that load DataBuffers by reading all images
  RETURN_IF_NOT_OK(tree_->LaunchWorkers(num_workers_, std::bind(&FactoryOp::WorkerEntry, this, std::placeholders::_1)));
  TaskManager::FindMe()->Post();
  RETURN_IF_NOT_OK(this->InitSampler());
  return Status::OK();
}

Status FactoryOp::CountTotalRows(const std::string &data_adapter_name, const py::handle &data_adapter_args,
                                 int64_t *count) {
  auto data_adapter_args_json = ToJson(data_adapter_args);
  RETURN_IF_NOT_OK(CountTotalRowsByJson(data_adapter_name, data_adapter_args_json, count));
  return Status::OK();
}

Status FactoryOp::CountTotalRowsByJson(const std::string &data_adapter_name,
                                       const nlohmann::json &data_adapter_args_json, int64_t *count) {
  std::shared_ptr<DataAdapter> data_adapter;
  RETURN_IF_NOT_OK(MakeDataAdapter(data_adapter_name, &data_adapter));
  RETURN_IF_NOT_OK(data_adapter->CountTotalRows(data_adapter_args_json, count));
  return Status::OK();
}

// Visitor accept method for NodePass
Status FactoryOp::Accept(NodePass *p, bool *modified) {
  // Downcast shared pointer then call visitor
  return p->RunOnNode(std::static_pointer_cast<FactoryOp>(shared_from_this()), modified);
}
}  // namespace dataset
}  // namespace mindspore
