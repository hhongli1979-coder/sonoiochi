/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifndef DATASET_ENGINE_DATASETOPS_SOURCE_ALBUM_OP_H_
#define DATASET_ENGINE_DATASETOPS_SOURCE_ALBUM_OP_H_

#include <deque>
#include <memory>
#include <queue>
#include <string>
#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include "dataset/core/tensor.h"
#include "dataset/engine/data_buffer.h"
#include "dataset/engine/data_schema.h"
#include "dataset/engine/datasetops/parallel_op.h"
#include "dataset/engine/datasetops/source/io_block.h"
#include "dataset/engine/datasetops/source/sampler/sampler.h"
#include "dataset/kernels/image/image_utils.h"
#include "dataset/util/path.h"
#include "dataset/util/queue.h"
#include "dataset/util/services.h"
#include "dataset/util/status.h"
#include "dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {
// Forward declares
template <typename T>
class Queue;

// Define row information as a list of file objects to read 
using FolderImages = std::shared_ptr<std::pair<std::string, std::queue<std::string>>>;

class AlbumOp : public ParallelOp, public RandomAccessOp {
 public:
  class Builder {
   public:
    // Constructor for Builder class of AlbumOp
    // @param  int32_t numWrks - number of parallel workers
    // @param dir - directory folder got ImageNetFolder
    Builder();

    // Destructor.
    ~Builder() = default;

    // Setter method
    // @param int32_t rows_per_buffer
    // @return Builder setter method returns reference to the builder.
    Builder &SetRowsPerBuffer(int32_t rows_per_buffer) {
      builder_rows_per_buffer_ = rows_per_buffer;
      return *this;
    }

    // Setter method
    // @param int32_t size
    // @return Builder setter method returns reference to the builder.
    Builder &SetOpConnectorSize(int32_t size) {
      builder_op_connector_size_ = size;
      return *this;
    }

    // Setter method
    // @param std::set<std::string> & exts, file extensions to be read
    // @return Builder setter method returns reference to the builder.
    Builder &SetExtensions(const std::set<std::string> &exts) {
      builder_extensions_ = exts;
      return *this;
    }

    // Setter method
    // @param bool do_decode
    // @return Builder setter method returns reference to the builder.
    Builder &SetDecode(bool do_decode) {
      builder_decode_ = do_decode;
      return *this;
    }

    // Setter method
    // @param int32_t num_workers
    // @return Builder setter method returns reference to the builder.
    Builder &SetNumWorkers(int32_t num_workers) {
      builder_num_workers_ = num_workers;
      return *this;
    }

    // Setter method
    // @param int64_t num_samples
    // @return Builder setter method returns reference to the builder.
    Builder &SetNumSamples(int64_t num_samples) {
      builder_num_samples_ = num_samples;
      return *this;
    }

    // Setter method
    // @param std::shared_ptr<Sampler> sampler
    // @return Builder setter method returns reference to the builder.
    Builder &SetSampler(std::shared_ptr<Sampler> sampler) {
      builder_sampler_ = std::move(sampler);
      return *this;
    }

    // Setter method
    // @param const std::string &dir
    // @return
    Builder &SetAlbumDir(const std::string &dir) {
      builder_dir_ = dir;
      return *this;
    }

    // Setter method
    // @param const std::string &file
    // @return
    Builder &SetSchemaFile(const std::string &file) {
      builder_schema_file_ = file;
      return *this;
    }

    // Setter method.
    // @return Builder setter method returns reference to the builder.
    Builder &SetColumnsToLoad(const std::vector<std::string> &columns) {
      builder_columns_to_load_ = columns;
      return *this;
    }

    // Check validity of input args
    // @return - The error code return
    Status SanityCheck();

    // The builder "build" method creates the final object.
    // @param std::shared_ptr<AlbumOp> *op - DatasetOp
    // @return - The error code return
    Status Build(std::shared_ptr<AlbumOp> *op);

   private:
    bool builder_decode_;
    std::vector<std::string> builder_columns_to_load_;
    std::string builder_dir_;
    std::string builder_schema_file_;
    int32_t builder_num_workers_;
    int64_t builder_num_samples_;
    int32_t builder_rows_per_buffer_;
    int32_t builder_op_connector_size_;
    std::set<std::string> builder_extensions_;
    std::shared_ptr<Sampler> builder_sampler_;
    std::unique_ptr<DataSchema> builder_schema_;
  };

  // Constructor
  // @param int32_t num_wkrs - Num of workers reading images in parallel
  // @param int32_t - rows_per_buffer Number of images (rows) in each buffer
  // @param std::string - dir directory of ImageNetFolder
  // @param int32_t queue_size - connector queue size
  // @param std::set<std::string> exts - set of file extensions to read, if empty, read everything under the dir
  // @param td::unique_ptr<Sampler> sampler - sampler tells AlbumOp what to read
  AlbumOp(int32_t num_wkrs, int32_t rows_per_buffer, std::string file_dir, int32_t queue_size,
                int64_t num_samples, bool do_decode, const std::set<std::string> &exts,
                std::unique_ptr<DataSchema>, std::shared_ptr<Sampler> sampler);

  // Destructor.
  ~AlbumOp() = default;

  // Initialize AlbumOp related var, calls the function to walk all files
  // @return - The error code return
  Status PrescanMasterEntry();

  // Worker thread pulls a number of IOBlock from IOBlock Queue, make a buffer and push it to Connector
  // @param int32_t workerId - id of each worker
  // @return Status - The error code return
  Status WorkerEntry(int32_t worker_id) override;

  // Main Loop of AlbumOp
  // Master thread: Fill IOBlockQueue, then goes to sleep
  // Worker thread: pulls IOBlock from IOBlockQueue, work on it then put buffer to mOutConnector
  // @return Status - The error code return
  Status operator()() override;

  // Method derived from RandomAccess Op, enable Sampler to get numRows
  // @param int64_t num - to return numRows
  // @return Status - The error code return
  Status GetNumSamples(int64_t *num) const override;

  // Method derived from RandomAccess Op, enable Sampler to get total numRows in dataset
  // @param int64_t num - to return numRows
  // @return Status - The error code return
  Status GetNumRowsInDataset(int64_t *num) const override;

  // A print method typically used for debugging
  // @param out
  // @param show_all
  void Print(std::ostream &out, bool show_all) const override;

  // Check if image ia valid.Only support JPEG/PNG/GIF/BMP
  // This function could be optimized to return the tensor to reduce open/closing files
  // @return Status - The error code return
  Status CheckImageType(const std::string &file_name, bool *valid);

 private:
  // Initialize Sampler, calls sampler->Init() within
  // @return Status - The error code return
  Status InitSampler();

  // Load image to tensor row
  // @return Status - The error code return
  Status LoadImageTensor(const std::string &image_file, uint32_t col_num, TensorRow *row);

  // Load multi-dimensional label to tensor row
  // @param json_obj- json object containing multi-dimensional label
  // @return Status - The error code return
  Status LoadLabelTensor(const nlohmann::json &json_obj, uint32_t col_num, TensorRow *row);

  // Load float value to tensor row
  // @param json_obj - json object containing float 
  // @return Status - The error code return
  Status LoadFloatTensor(const nlohmann::json &json_obj, uint32_t col_num, TensorRow *row);

  // Load id from file name to tensor row
  // @return Status - The error code return
  Status LoadIDTensor(const std::string &file, uint32_t, TensorRow *row);

  // Load a tensor row according to a json file
  // @param ImageColumns file - json file location
  // @param TensorRow row - json content stored into a tensor row
  // @return Status - The error code return
  Status LoadTensorRow(const std::string &file, TensorRow *row);

  // @param const std::vector<int64_t> &keys - keys in ioblock
  // @param std::unique_ptr<DataBuffer> db
  // @return Status - The error code return
  Status LoadBuffer(const std::vector<int64_t> &keys, std::unique_ptr<DataBuffer> *db);

  // Called first when function is called
  // @return
  Status LaunchThreadsAndInitOp();

  // reset Op
  // @return Status - The error code return
  Status Reset() override;

  int32_t rows_per_buffer_;
  std::string folder_path_;  // directory of image folder
  int64_t num_samples_;
  bool decode_;
  std::set<std::string> extensions_;  // extensions allowed
  std::unordered_map<std::string, int32_t> col_name_map_;
  std::unique_ptr<DataSchema> data_schema_;
  std::shared_ptr<Sampler> sampler_;
  int64_t num_rows_;  // total number of images in Album
  int64_t row_cnt_;
  int64_t buf_cnt_;
  int64_t sampler_ind_;
  int64_t dirname_offset_;
  WaitPost wp_;
  std::vector<std::string> image_rows_;
  QueueList<std::unique_ptr<IOBlock>> io_block_queues_;  // queues of IOBlocks
};
}  // namespace dataset
}  // namespace mindspore
#endif  // DATASET_ENGINE_DATASETOPS_SOURCE_ALBUM_OP_H_
