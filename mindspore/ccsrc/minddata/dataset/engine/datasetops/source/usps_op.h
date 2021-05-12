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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_USPS_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_USPS_OP_H_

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

using USPSImageLabelPair = std::pair<std::shared_ptr<Tensor>, uint32_t>;

class USPSOp : public MappableLeafOp {
 public:
  class Builder {
   public:
    // Constructor for Builder class of USPSOp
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

    // Setter method
    // @param const std::string &usage -
    // @return Builder - setter method returns reference to the builder.
    Builder &SetUsage(const std::string &usage) {
      usage_ = usage;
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
    // @param std::shared_ptr<USPSOp> *op - DatasetOp
    // @return Status - The status code returned
    Status Build(std::shared_ptr<USPSOp> *op);

   private:
    std::string dir_;
    std::string usage_;
    int32_t num_workers_;
    int32_t op_connector_size_;
    std::shared_ptr<SamplerRT> sampler_;
    std::unique_ptr<DataSchema> schema_;
  };

  // Constructor
  // @param const std::string folder_path - dir directory of USPS data file
  // @param const std::string &usage - Usage of this dataset, can be 'train', 'test' or 'all'
  // @param std::unique_ptr<DataSchema> data_schema - the schema of the USPS dataset
  // @param td::unique_ptr<Sampler> sampler - sampler tells USPSOp what to read
  // @param int32_t num_workers - number of workers reading images in parallel
  // @param int32_t queue_size - connector queue size
  USPSOp(const std::string folder_path, const std::string &usage, std::unique_ptr<DataSchema> data_schema,
         std::shared_ptr<SamplerRT> sampler,int32_t num_workers, int32_t queue_size);

  // Destructor.
  ~USPSOp() = default;

  // Op name getter
  // @return std::string - Name of the current Op
  std::string Name() const override { return "USPSOp"; }

  // A print method typically used for debugging
  // @param std::ostream &out -
  // @param bool show_all -
  void Print(std::ostream &out, bool show_all) const override;

  // Method derived from RandomAccess Op, enable Sampler to get all ids for each class
  // @param (std::map<uint64_t, std::vector<uint64_t >> *class2indices - all data indices for some class
  // @return Status The status code returned
  Status GetClassIds(std::map<int32_t, std::vector<int64_t>> *class2indices) const override;

//  // Method derived from RandomAccess Op, enable Sampler to get all ids for each class
//  // @param (std::map<uint64_t, std::vector<uint64_t >> * map - key label, val all ids for this class
//  // @return Status The status code returned
//  Status GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const override;

  // Function to count the number of samples in the USPS dataset
  // @param const std::string &dir - path to the USPS directory
  // @param const std::string &usage - Usage of this dataset, can be 'train', 'test' or 'all'
  // @param int64_t *count - output arg that will hold the minimum of the actual dataset size and numSamples
  // @return Status -
  static Status CountTotalRows(const std::string &dir, const std::string &usage, int64_t *count);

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

  // Get all files in the folder_path_
  // @return Status - The status code returned
  Status GetFiles();

  // Count lines in the file
  // @param int64_t *count - output arg
  // @return Status -
  Status CountLines(int64_t *count);


  // Check data file stream.
  // @param const Path &file_path -
  // @param std::ifstream &file_reader -
  // @param int64_t count - returns the number of lines
  // @param const int64_t expected_file_len -
  // @param const int64_t expected_line_num -
  // @return Status - The status code returned
  Status CheckAndCount(const Path &file_path, std::ifstream &file_reader, int64_t *count,
                           const int64_t expected_file_len, const int64_t expected_line_num);

  // Parse USPS data file
  // @return Status - The status code returned
  Status ParseUSPSData();


  Status ParseFile(std::ifstream &file_reader,
                           std::unique_ptr<char[]> &images_buffer,
                           std::unique_ptr<char[]> &labels_buffer,
                           int64_t *current_index);

  Status ParseLine(std::string &line,
                           std::unique_ptr<char[]> &images_buffer,
                           std::unique_ptr<char[]> &labels_buffer,
                           int64_t *current_index);


  const std::string usage_;  // can be "train" or "test"
  std::string folder_path_;  // directory of data files
  std::unique_ptr<DataSchema> data_schema_;

  bool use_train_;
  bool use_test_;
  Path train_path_;
  Path test_path_;
  std::vector<USPSImageLabelPair> image_label_pairs_;

};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_USPS_OP_H_
