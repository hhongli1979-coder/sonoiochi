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

#include "dataset/include/datasets.h"
#include "dataset/api/data_pipeline.h"
#include "dataset/engine/dataset_iterator.h"
#include "dataset/engine/datasetops/source/image_folder_op.h"
#include "dataset/engine/datasetops/source/album_op.h"
#include "dataset/engine/datasetops/source/mnist_op.h"
#include "dataset/engine/datasetops/batch_op.h"
#include "dataset/engine/datasetops/repeat_op.h"
#include "dataset/engine/datasetops/map_op.h"

#include "dataset/engine/datasetops/source/sampler/sampler.h"
#include "dataset/engine/datasetops/source/sampler/random_sampler.h"

namespace mindspore {
namespace dataset {

// Function to create the iterator, which will build and launch the execution tree.
std::shared_ptr<Iterator> Dataset::CreateIterator() {
  Status rc;
  std::shared_ptr<Iterator> iter;

  try {
    iter = std::make_shared<Iterator>();
  } catch (const std::exception &err) {
    MS_LOG(ERROR) << "CreateIterator: Iterator exception caught: " << err.what();
    return nullptr;
  }

  rc = iter->BuildAndLaunchTree(this->GetDatasets());
  if (rc.IsError()) {
    MS_LOG(ERROR) << "CreateIterator failed.";
    return nullptr;
  }

  return iter;
}

// Function to Create the default sampler.
std::shared_ptr<Sampler> CreateSampler(int64_t num_samples) {
  bool replacement = false;
  bool shuffle = true;

  if (num_samples != 0) {
    replacement = true;
  }

  // Create a Random sampler as the default.
  return (std::make_shared<RandomSampler>(num_samples, replacement, shuffle));
}

// Function to create a ImageFolderDataset.
std::shared_ptr<Dataset> Dataset::ImageFolderDataset(std::string dataset_dir,
                                                     int64_t num_samples,
                                                     int32_t num_parallel_workers,
                                                     std::shared_ptr<Sampler> sampler,
                                                     const std::set<std::string> &extensions,
                                                     const std::map<std::string, int32_t> & class_indexing,
                                                     bool decode) {
  // Do some validation on input
  if (dataset_dir.empty()) {
    MS_LOG(ERROR) << "No dataset path is specified.";
    return nullptr;
  }

  // If user didn't pass in a sampler, then we create the default sampler.
  if (sampler == nullptr) {
    sampler = CreateSampler(num_samples);
  }

  // Create the builder.
  std::shared_ptr<ImageFolderOp::Builder> builder = std::make_shared<ImageFolderOp::Builder>();
  (void)builder->SetImageFolderDir(dataset_dir);

  // Check for any of the optional arguments is set.
  if (num_parallel_workers != 0) {
    (void)builder->SetNumWorkers(num_parallel_workers);
  }

  if (decode != false) {
    (void)builder->SetDecode(decode);
  }

  if (!class_indexing.empty()) {
    (void)builder->SetClassIndex(class_indexing);
  }

  if (!extensions.empty()) {
    (void)builder->SetExtensions(extensions);
  }

  if (sampler != nullptr) {
    (void)builder->SetSampler(std::move(sampler));
  }

  std::shared_ptr<ImageFolderOp> op;
  Status rc = builder->Build(&op);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Failed to construct ImageFolderDataset.";
    return nullptr;
  }

  // Add myself to the list of Dataset.
  std::shared_ptr<Dataset> dataset = std::make_shared<Dataset>();
  dataset->AddNode(op);

  return dataset;
}

// Function to create a MnistDataset.
std::shared_ptr<Dataset> Dataset::MnistDataset(std::string dataset_dir,
                                               int64_t num_samples,
                                               int32_t num_parallel_workers,
                                               std::shared_ptr<Sampler> sampler) {
  Status rc;

  // Do some validation on input
  if (dataset_dir.empty()) {
    MS_LOG(ERROR) << "No dataset path is specified.";
    return nullptr;
  }

  // If user didn't pass in a sampler, then we create the default sampler.
  if (sampler == nullptr) {
    sampler = CreateSampler(num_samples);
  }

  // Create the builder.
  std::shared_ptr<MnistOp::Builder> builder = std::make_shared<MnistOp::Builder>();
  (void) builder->SetDir(dataset_dir);

  // Check for any of the optional arguments is set.
  if (num_parallel_workers != 0) {
    (void) builder->SetNumWorkers(num_parallel_workers);
  }

  if (sampler != nullptr) {
    (void) builder->SetSampler(std::move(sampler));
  }

  std::shared_ptr<MnistOp> op;
  rc = builder->Build(&op);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Failed to construct MnistDataset.";
    return nullptr;
  }

  // Add myself to the list of Dataset.
  std::shared_ptr<Dataset> dataset = std::make_shared<Dataset>();
  dataset->AddNode(op);

  return dataset;
}

// Function to create a AlbumDataset.
std::shared_ptr<Dataset> Dataset::AlbumDataset(const std::string &dataset_dir,
		                                           const std::string &data_schema,
                                               const std::vector<std::string> &column_names,
					                                     bool decode,
                                               int64_t num_samples,
                                               int32_t num_parallel_workers,
                                               std::shared_ptr<Sampler> sampler) {
  // Do some validation on input
  if (dataset_dir.empty()) {
    MS_LOG(ERROR) << "No dataset path is specified.";
    return nullptr;
  }

  if (data_schema.empty()) {
    MS_LOG(ERROR) << "No dataset schema is specified.";
    return nullptr;
  }

  // If user didn't pass in a sampler, then we create the default sampler.
  if (sampler == nullptr) {
    sampler = CreateSampler(num_samples);
  }

  // Create the builder.
  std::shared_ptr<AlbumOp::Builder> builder = std::make_shared<AlbumOp::Builder>();
  (void)builder->SetAlbumDir(dataset_dir);
  (void)builder->SetSchemaFile(data_schema);
  // By default we read in Json files
  (void)builder->SetExtensions({".json"});


  if (!column_names.empty()) {
    builder->SetColumnsToLoad(column_names);
  }

  (void)builder->SetDecode(decode);

  // Check for any of the optional arguments is set.

  if (num_parallel_workers != 0) {
    (void)builder->SetNumWorkers(num_parallel_workers);
  }

  if (sampler != nullptr) {
    (void)builder->SetSampler(std::move(sampler));
  }

  std::shared_ptr<AlbumOp> op;
  Status rc = builder->Build(&op);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Failed to construct MnistDataset.";
    return nullptr;
  }

  // Add myself to the list of Dataset.
  std::shared_ptr<Dataset> dataset = std::make_shared<Dataset>();
  dataset->AddNode(op);

  return dataset;
}

// Function to create a BatchOp
std::shared_ptr<Dataset> Dataset::Batch(int32_t batch_size, bool drop_remainder,
                                        int32_t num_parallel_workers) {
  // Create the builder.
  std::shared_ptr<BatchOp::Builder> builder = std::make_shared<BatchOp::Builder>(batch_size);
  (void)builder->SetDrop(drop_remainder);

  // Check for optional parameters.
  if (num_parallel_workers != 0) {
    (void)builder->SetNumWorkers(num_parallel_workers);
  }

  std::shared_ptr<BatchOp> op;
  Status rc = builder->Build(&op);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Failed to construct BatchOp.";
    return nullptr;
  }

  // Add myself to the list of Dataset.
  this->AddNode(op);
  return shared_from_this();
}

// Function to create RepeatOp.
std::shared_ptr<Dataset> Dataset::Repeat(int32_t count) {
  // Do some validation on input
  if (count <= 0 && count != 1) {
    MS_LOG(ERROR) << "Repeat: invalid input, count: " << count;
    return nullptr;
  }

  // If count is 1, we cannot add a RepeatOp since there is no repeating.
  if (count != 1) {
    std::shared_ptr<RepeatOp> op;
    Status rc = RepeatOp::Builder(count).Build(&op);

    if (rc.IsError()) {
      MS_LOG(ERROR) << "Failed to construct RepeatOp.";
      return nullptr;
    }

    // Add myself to the list of Dataset.
    this->AddNode(op);
  }

  return shared_from_this();
}

// Function to create a MapOp.
std::shared_ptr<Dataset> Dataset::Map(std::vector<std::shared_ptr<TensorOp>> operations,
                                      std::vector<std::string> input_columns,
                                      std::vector<std::string> output_columns,
                                      int32_t num_parallel_workers) {
  // Do some input validation.
  if (operations.empty()) {
    MS_LOG(ERROR) << "MapOp: tensor operations specified is empty.";
    return nullptr;
  }

  // Create the builder.
  std::shared_ptr<MapOp::Builder> builder = std::make_shared<MapOp::Builder>();
  (void)builder->SetTensorFuncs(std::move(operations));

  // Check for optional arguments.
  if (!input_columns.empty()) {
    (void) builder->SetInColNames(input_columns);
  }

  if (!output_columns.empty()) {
    (void) builder->SetOutColNames(output_columns);
  }

  if (num_parallel_workers != 0) {
    (void)builder->SetNumWorkers(num_parallel_workers);
  }

  std::shared_ptr<MapOp> op;
  Status rc = builder->Build(&op);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Failed to construct MapOp.";
    return nullptr;
  }

  // Add myself to the list of DatasetOp.
  this->AddNode(op);
  return shared_from_this();
}

// Function to retrieve list of dataset ops.
std::vector<std::shared_ptr<DatasetOp>> Dataset::GetDatasets() {return datasets_;}

// Function to add a node to the execution tree.
void Dataset::AddNode(std::shared_ptr<DatasetOp> op) {datasets_.push_back(op);}

}  // namespace dataset
}  // namespace mindspore
