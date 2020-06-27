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
#ifndef DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_IAMGE_FOLDER_ADAPTER_H_
#define DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_IAMGE_FOLDER_ADAPTER_H_

#include "dataset/engine/datasetops/source/plugin/data_adapter.h"
#include <map>
#include <memory>
#include <string>
#include <queue>
#include <vector>
#include "dataset/engine/datasetops/source/plugin/data_adapter_registry.h"
#include "dataset/util/path.h"

namespace mindspore {
namespace dataset {
template <typename T>
class Queue;

using ImageLabelPair = std::shared_ptr<std::pair<std::string, int32_t>>;
using FolderImagesPair = std::shared_ptr<std::pair<std::string, std::queue<ImageLabelPair>>>;

class ImageFolderAdapter final : public DataAdapter {
 public:
  // TODO initiliaze
  ImageFolderAdapter() = default;

  // default destructor
  ~ImageFolderAdapter() final = default;

  Status Open(const nlohmann::json &dataset_args, int32_t num_workers, int32_t worker_id) override;

  Status PreScan(ExecutionTree *tree, const int32_t &queue_size) override;

  // Status Close() override;

  Status GetNextById(const int64_t &row_id, TensorRow *tensor_row, int32_t worker_id) override;

  Status LoadTensorRow(row_id_type row_id, ImageLabelPair pair, TensorRow *row);

  // Status CountTotalRows(const nlohmann::json &dataset_args, int64_t *count) override;

  static DataAdapter *create() { return new ImageFolderAdapter(); }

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

  // Initialize ImageFOlderOp related var, calls the function to walk all files
  // @param - std::string dir file directory to  ImageNetFolder
  // @return - The error code return
  Status PrescanMasterEntry(const std::string &dir);

  // Worker thread pulls a number of IOBlock from IOBlock Queue, make a buffer and push it to Connector
  // @param int32_t workerId - id of each worker
  // @return Status - The error code return
  Status PrescanWorkerEntry(int32_t worker_id);

  // Method derived from RandomAccess Op, enable Sampler to get all ids for each class
  // @param (std::map<int64_t, std::vector<int64_t >> * map - key label, val all ids for this class
  // @return Status - The error code return
  Status GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const;

  // This function is a hack! It is to return the num_class and num_rows. The result
  // returned by this function may not be consistent with what image_folder_op is going to return
  // user this at your own risk!
  static Status CountRowsAndClasses(const std::string &path, const std::set<std::string> &exts, int64_t *num_rows,
                                    int64_t *num_classes, int64_t dev_id = 0, int64_t num_dev = 1);

 private:
  // @param std::string & dir - dir to walk all images
  // @param int64_t * cnt - number of non folder files under the current dir
  // @return
  Status RecursiveWalkFolder(Path *dir);

  // start walking of all dirs
  // @return
  Status startAsyncWalk();

  // Private function for computing the assignment of the column name map.
  // @return - Status
  // TODO Status ComputeColMap() override;

  std::string folder_path_;  // directory of image folder
  bool recursive_;
  bool decode_;
  std::set<std::string> extensions_;  // extensions allowed
  std::map<std::string, int32_t> class_index_;
  int64_t dirname_offset_;
  std::vector<ImageLabelPair> image_label_pairs_;
  std::unique_ptr<Queue<std::string>> folder_name_queue_;
  std::unique_ptr<Queue<FolderImagesPair>> image_name_queue_;
};
REGISTER_DATA_ADAPTER(ImageFolderAdapter, ImageFolderAdapter::create);

}  // namespace dataset
}  // namespace mindspore
#endif  // DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_IAMGE_FOLDER_ADAPTER_H_
