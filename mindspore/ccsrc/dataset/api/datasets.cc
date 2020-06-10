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
#include "dataset/kernels/image/normalize_op.h"
#include "dataset/kernels/image/decode_op.h"
#include "dataset/kernels/image/resize_op.h"
#include "dataset/kernels/image/random_crop_op.h"
#include "dataset/kernels/image/center_crop_op.h"
#include "dataset/kernels/image/uniform_aug_op.h"

#include "dataset/engine/datasetops/source/sampler/sampler.h"

namespace mindspore {
namespace dataset {

// Constructor
Iterator::Iterator() : pipeline_(nullptr) {}

// Get the next row from the data pipeline.
void Iterator::GetNextRow(TensorMap *row) {
  Status rc = pipeline_->GetNextAsMap(row);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "GetNextRow: Failed to get next row.";
    row->clear();
  }

  return;
}

// Shut down the data pipeline.
void Iterator::Stop() {
  pipeline_.reset();
}

// Function to build and launch the execution tree.
Status Iterator::BuildAndLaunchTree(std::vector<std::shared_ptr<DatasetOp>> ops) {
  Status rc;

  try {
    pipeline_ = std::make_shared<DataPipeline>();

  } catch (const std::exception &err) {
    std::string err_msg = "BuildAndLaunchTree: Iterator exception caught on create: ";
    err_msg += err.what();
    RETURN_STATUS_UNEXPECTED(err_msg);
  }


  // Go through the list of DatasetOp and add it to the execution tree.
  for (int i = 0; i < ops.size(); i++) {
    // Add a node to the execution tree.
    RETURN_IF_NOT_OK(pipeline_->AddNodeToTree(ops[i]));

    // Link the child to parent relationship.
    if (i > 0) {
      RETURN_IF_NOT_OK(pipeline_->AddChildToParentNode(ops[i - 1], ops[i]));
    }

    // This is the root node.
    if (i == ops.size() - 1) {
      RETURN_IF_NOT_OK(pipeline_->AssignRootNode(ops[i]));
    }
  }

  // Launch the execution tree.
  RETURN_IF_NOT_OK(pipeline_->LaunchTreeExec());

  return Status::OK();
}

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

// Function to create a ImageFolderDataset.
std::shared_ptr<Dataset> Dataset::ImageFolderDataset(std::string dataset_dir,
                                               int64_t num_samples,
                                               int32_t num_parallel_workers,
                                               int32_t shuffle,
                                               std::shared_ptr<Sampler> sampler,
                                               const std::set<std::string> &extensions,
                                               const std::map<std::string, int32_t> & class_indexing,
                                               bool decode,
                                               int32_t num_shards,
                                               int32_t shard_id) {
  // Do some validation on input
  if (dataset_dir.empty()) {
    MS_LOG(ERROR) << "No dataset path is specified.";
    return nullptr;
  }

  // Create the builder.
  std::shared_ptr<ImageFolderOp::Builder> builder = std::make_shared<ImageFolderOp::Builder>();
  (void)builder->SetImageFolderDir(dataset_dir);

  // Check for any of the optional arguments is set.
  if (num_samples != 0) {
    (void)builder->SetNumSamples(num_samples);
  }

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

  (void)builder->SetSampler(SelectSampler(num_samples, sampler, shuffle, num_shards, shard_id));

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

  // Create the builder.
  std::shared_ptr<MnistOp::Builder> builder = std::make_shared<MnistOp::Builder>();
  (void) builder->SetDir(dataset_dir);

  // Check for any of the optional arguments is set.
  if (num_samples != 0) {
    (void) builder->SetNumSamples(num_samples);
  }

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
  if (num_samples != 0) {
    (void)builder->SetNumSamples(num_samples);
  }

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


// Transform operations for computer vision.
namespace vision
{
  // Function to create NormalizeOp.
  std::shared_ptr<TensorOp> Normalize(std::vector<float> mean, std::vector<float> std) {
    // Do some input validation.
    if (mean.size() != 3) {
      MS_LOG(ERROR) << "Normalize: mean vector has incorrect size: " << mean.size();
      return nullptr;
    }

    if (std.size() != 3) {
      MS_LOG(ERROR) << "Normalize: std vector has incorrect size: " << std.size();
      return nullptr;
    }

    std::shared_ptr<NormalizeOp> tensor_op = std::make_shared<NormalizeOp>(mean[0], mean[1], mean[2],
                                                                           std[0], std[1], std[2]);
    return tensor_op;
  }

  // Function to create DecodeOp.
  std::shared_ptr<TensorOp> Decode(bool rgb) {
    std::shared_ptr<DecodeOp> tensor_op = std::make_shared<DecodeOp>(rgb);
    return tensor_op;
  }

  // Function to create ResizeOp.
  std::shared_ptr<TensorOp> Resize(std::vector<int32_t> size) {
    // Do some input validation.
    if (size.empty() || size.size() > 2) {
      MS_LOG(ERROR) << "Resize: size vector has incorrect size: " << size.size();
      return nullptr;
    }

    int32_t height = size[0];
    int32_t width = 0;

    // User specified the width value.
    if (size.size() == 2) {
      width = size[1];
    }

    std::shared_ptr<ResizeOp> tensor_op = std::make_shared<ResizeOp>(height, width);
    return tensor_op;
  }

  // Function to create RandomCropOp.
  std::shared_ptr<TensorOp> RandomCrop(std::vector<int32_t> size,
                                       std::vector<int32_t> padding,
                                       bool pad_if_needed,
                                       std::vector<uint8_t> fill_value) {
    // Do some input validation.
    if (size.empty() || size.size() > 2) {
      MS_LOG(ERROR) << "RandomCrop: size vector has incorrect size: " << size.size();
      return nullptr;
    }

    if (padding.empty() || padding.size() != 4) {
      MS_LOG(ERROR) << "RandomCrop: padding vector has incorrect size: padding.size()";
      return nullptr;
    }

    if (fill_value.empty() || fill_value.size() != 3) {
      MS_LOG(ERROR) << "RandomCrop: fill_value vector has incorrect size: fill_value.size()";
      return nullptr;
    }

    int32_t crop_height = size[0];
    int32_t crop_width = 0;

    int32_t pad_top = padding[0];
    int32_t pad_bottom = padding[1];
    int32_t pad_left = padding[2];
    int32_t pad_right = padding[3];

    uint8_t fill_r = fill_value[0];
    uint8_t fill_g = fill_value[1];
    uint8_t fill_b = fill_value[2];

    // User has specified the crop_width value.
    if (size.size() == 2) {
      crop_width = size[1];
    }

    std::shared_ptr<RandomCropOp> tensor_op = std::make_shared<RandomCropOp>(crop_height, crop_width,
                                                                             pad_top, pad_bottom, pad_left, pad_right,
                                                                             BorderType::kConstant, pad_if_needed,
                                                                             fill_r, fill_g, fill_b);
    return tensor_op;
  }

  // Function to create CenterCropOp.
  std::shared_ptr<TensorOp> CenterCrop(std::vector<int32_t> size) {
    // Do some input validation.
    if (size.empty() || size.size() > 2) {
      MS_LOG(ERROR) << "CenterCrop: size vector has incorrect size.";
      return nullptr;
    }

    int32_t crop_height = size[0];
    int32_t crop_width = 0;

    // User has specified crop_width.
    if (size.size() == 2) {
      crop_width = size[1];
    }

    std::shared_ptr<CenterCropOp> tensor_op = std::make_shared<CenterCropOp>(crop_height, crop_width);
    return tensor_op;
  }

  // Function to create UniformAugOp.
  std::shared_ptr<TensorOp> UniformAug(std::vector<std::shared_ptr<TensorOp>> op_list, int32_t num_ops) {
    std::shared_ptr<UniformAugOp> tensor_op = std::make_shared<UniformAugOp>(op_list, num_ops);
    return tensor_op;
  }

}  // namespace vision
}  // namespace dataset
}  // namespace mindspore
