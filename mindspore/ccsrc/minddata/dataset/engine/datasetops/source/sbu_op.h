/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SBU_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SBU_OP_H_

#include <memory>
#include <string>
#include <algorithm>
#include <map>
#include <vector>
#include <utility>

#include "minddata/dataset/core/tensor.h"

#include "minddata/dataset/engine/data_schema.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/engine/datasetops/source/mappable_leaf_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/util/path.h"
#include "minddata/dataset/util/queue.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {

using SBUPathCaptionPair = std::pair<Path, std::string>;

class SBUOp : public MappableLeafOp {
 public:
  class Builder {
   public:
    // Constructor for Builder class of SBUOp
    // @return Builder - setter method returns reference to the builder.
    Builder();

    // Destructor.
    ~Builder() = default;

    // Setter method
    // @param const std::string &dir -
    // @return Builder - setter method returns reference to the builder.
    Builder &SetDir(const std::string &dir) {
      dir_ = dir;
      return *this;
    }

    // Setter method.
    // @param bool decode -
    // @return Builder setter method returns reference to the builder.
    Builder &SetDecode(const bool &decode) {
      decode_ = decode;
      return *this;
    }

    // Setter method
    // @param std::shared_ptr<Sampler> sampler -
    // @return Builder - setter method returns reference to the builder.
    Builder &SetSampler(std::shared_ptr<SamplerRT> sampler) {
      sampler_ = std::move(sampler);
      return *this;
    }

    // Setter method
    // @param int32_t op_connector_size -
    // @return Builder - setter method returns reference to the builder.
    Builder &SetOpConnectorSize(int32_t op_connector_size) {
      op_connector_size_ = op_connector_size;
      return *this;
    }

    // Setter method
    // @param int32_t num_workers -
    // @return Builder - setter method returns reference to the builder.
    Builder &SetNumWorkers(int32_t num_workers) {
      num_workers_ = num_workers;
      return *this;
    }

    // Check validity of input args
    // @return Status - The status code returned
    Status SanityCheck();

    // The builder "Build" method creates the final object.
    // @param std::shared_ptr<SBUOp> *op - DatasetOp
    // @return Status - The status code returned
    Status Build(std::shared_ptr<SBUOp> *op);

   private:
    std::string dir_;
    bool decode_;
    int32_t num_workers_;
    int32_t op_connector_size_;
    std::shared_ptr<SamplerRT> sampler_;
    std::unique_ptr<DataSchema> schema_;
  };

  // Constructor
  // @param const std::string folder_path - dir directory of SBU data file
  // @param const bool &decode - whether to decode images
  // @param std::unique_ptr<DataSchema> data_schema - the schema of the SBU dataset
  // @param td::unique_ptr<Sampler> sampler - sampler tells SBUOp what to read
  // @param int32_t num_workers - number of workers reading images in parallel
  // @param int32_t queue_size - connector queue size
  SBUOp(const std::string folder_path, const bool &decode, std::unique_ptr<DataSchema> data_schema,
        std::shared_ptr<SamplerRT> sampler, int32_t num_workers, int32_t queue_size);

  // Destructor.
  ~SBUOp() = default;

  // Op name getter
  // @return std::string - Name of the current Op
  std::string Name() const override { return "SBUOp"; }

  // A print method typically used for debugging
  // @param std::ostream &out -
  // @param bool show_all -
  void Print(std::ostream &out, bool show_all) const override;

  // Function to count the number of samples in the SBU dataset
  // @param const std::string &dir - path to the SBU directory
  // @param int64_t *count - output arg that will hold the minimum of the actual dataset size and numSamples
  // @return Status -
  static Status CountTotalRows(const std::string &dir, int64_t *count);

 private:
  // Load a tensor row according to a pair
  // @param row_id_type row_id - id for this tensor row
  // @param TensorRow row - image & label read into this tensor row
  // @return Status - The status code returned
  Status LoadTensorRow(row_id_type row_id, TensorRow *row) override;

  // Private function for computing the assignment of the column name map.
  // @return Status -
  Status ComputeColMap() override;

  // Called first when function is called
  // @return Status - The status code returned
  Status LaunchThreadsAndInitOp() override;

  // @param const std::string &path - path to the image file
  // @param std::shared_ptr<Tensor> tensor - return
  // @return Status The status code returned
  Status ReadImageToTensor(const std::string &path, std::shared_ptr<Tensor> *tensor);

  // Parse SBU data file
  // @param int64_t *count - dataset size
  // @return Status - The status code returned
  Status ParseSBUData(int64_t *count);


  // Get available image-caption pairs
  // @param std::ifstream &url_file_reader - url file reader
  // @param std::ifstream &caption_file_reader - caption file reader
  // @param int64_t *count - dataset size
  // @return Status - The status code returned
  Status GetAvailablePairs(std::ifstream &url_file_reader, std::ifstream &caption_file_reader, int64_t *count);

  // Parse path-caption pair
  // @param const std::string &url - image url
  // @param const std::string &caption - caption
  // @return Status - The status code returned
  Status ParsePair(const std::string &url, const std::string &caption);

  // a util for string replace
  // @param std::string *str - string to be replaces
  // @param const std::string &from - string from
  // @param const std::string &to - string to
  // @return Status - The status code returned
  Status ReplaceAll(std::string *str, const std::string &from, const std::string &to);

  std::string folder_path_;  // directory of data files
  const bool decode_;
  std::unique_ptr<DataSchema> data_schema_;

  Path url_path;
  Path caption_path;
  Path image_folder;
  std::vector<SBUPathCaptionPair> path_caption_pairs;
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SBU_OP_H_
