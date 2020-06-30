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
#ifndef DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_CLUE_ADAPTER_H_
#define DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_CLUE_ADAPTER_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "dataset/engine/datasetops/source/plugin/data_adapter.h"
#include "dataset/engine/datasetops/source/plugin/data_adapter_registry.h"

namespace mindspore {
namespace dataset {

class ClueAdapter final : public DataAdapter {
  enum ScanFileOption { kCreateIndex, kSkipIndex };

 public:
  // Constructor
  ClueAdapter() : DataAdapter() {}

  // default destructor
  ~ClueAdapter() final = default;

  Status Open(const nlohmann::json &dataset_args, int32_t num_workers, int32_t worker_id) override;

  Status Close() override;

  Status GetNextById(const int64_t &row_id, TensorRow *tensor_row, int32_t worker_id) override;

  Status CountTotalRows(const nlohmann::json &dataset_args, int64_t *count) override;

  static DataAdapter *create() { return new ClueAdapter(); }

  Status GetConfiguration(std::shared_ptr<std::string> *conf) override {
    // Data adapter configurable parameters,
    //     mappable:     if data adapter is mappable. mappable data can be
    //                   selected by row_id
    //     hasShuffle:   if data adapter support shuffle internally.
    //     hasShard:     if data adapter can sharding internally
    //     hasSample:    if data adapter support sample internally.
    //     threadSafe:   if data adapter is thread-safe. If not, factory_op will
    //                   involve multiple instances.
    //     multiWorkers: if data adapter can retrieve data by worker. For
    //                   non-mappable data only.
    std::string confString =
      R"({ "mappable":true, "hasShuffle":false, "hasShard":false,"hasSample":false,
                       "threadSafe": true})";
    *conf = std::make_shared<std::string>(confString);
    return Status::OK();
  }

 private:
  Status ParseArgs(const nlohmann::json &args);
  Status InitFileStream();
  Status InitSchema();

  // Split string based on a character delimiter
  // @return - the a string vector
  static std::vector<std::string> split(const std::string &s, char delimiter);

  // @return Status - the error code returned.
  static Status GetValue(const nlohmann::json &js, std::vector<std::string> key_chain, std::shared_ptr<Tensor> *t);

  Status ScanFile(ScanFileOption scan_file_option);

  std::vector<std::string> file_paths_;
  std::map<std::string, std::vector<std::string>> cols_to_keyword_;
  std::vector<std::vector<std::shared_ptr<std::fstream>>> file_streams_random_;
  std::vector<std::vector<uint64_t>> address_idx_;
};
REGISTER_DATA_ADAPTER(ClueAdapter, ClueAdapter::create);

}  // namespace dataset
}  // namespace mindspore
#endif  // DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_CLUE_ADAPTER_H_
