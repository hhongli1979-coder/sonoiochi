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
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include "common/common.h"
#include "common/utils.h"
#include "dataset/core/client.h"
#include "dataset/core/global_context.h"
#include "dataset/engine/datasetops/source/album_op.h"
#include "dataset/engine/datasetops/source/sampler/distributed_sampler.h"
#include "dataset/engine/datasetops/source/sampler/pk_sampler.h"
#include "dataset/engine/datasetops/source/sampler/random_sampler.h"
#include "dataset/engine/datasetops/source/sampler/sampler.h"
#include "dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "dataset/engine/datasetops/source/sampler/subset_random_sampler.h"
#include "dataset/engine/datasetops/source/sampler/weighted_random_sampler.h"
#include "dataset/util/de_error.h"
#include "dataset/util/path.h"
#include "dataset/util/status.h"
#include "gtest/gtest.h"
#include "utils/log_adapter.h"
#include "securec.h"
#include "dataset/include/datasets.h"
#include "dataset/include/transforms.h"

using namespace mindspore::dataset;
using mindspore::MsLogLevel::ERROR;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::LogStream;

std::shared_ptr<BatchOp> Batch(int batch_size = 1, bool drop = false, int rows_per_buf = 2);

std::shared_ptr<RepeatOp> Repeat(int repeat_cnt);

std::shared_ptr<ExecutionTree> Build(std::vector<std::shared_ptr<DatasetOp>> ops);

std::shared_ptr<AlbumOp> Album(int64_t num_works, int64_t rows, int64_t conns, std::string path,
                                           bool shuf = false, std::unique_ptr<Sampler> sampler = nullptr,
                                           int64_t num_samples = 0,
                                           bool decode = false) {
  std::shared_ptr<AlbumOp> so;
  AlbumOp::Builder builder;
  Status rc = builder.SetNumWorkers(num_works)
                     .SetAlbumDir(path)
                     .SetRowsPerBuffer(rows)
                     .SetOpConnectorSize(conns)
                     .SetExtensions({".json"})
                     .SetSampler(std::move(sampler))
                     .SetDecode(decode)
                     .SetNumSamples(num_samples)
                     .Build(&so);
  return so;
}

std::shared_ptr<AlbumOp> AlbumSchema(int64_t num_works, int64_t rows, int64_t conns, std::string path,
                                       std::string schema_file, std::vector<std::string> column_names = {},
                                       bool shuf = false, std::unique_ptr<Sampler> sampler = nullptr,
                                       int64_t num_samples = 0,
                                       bool decode = false) {
  std::shared_ptr<AlbumOp> so;
  AlbumOp::Builder builder;
  Status rc = builder.SetNumWorkers(num_works)
    .SetSchemaFile(schema_file)
    .SetColumnsToLoad(column_names)
    .SetAlbumDir(path)
    .SetRowsPerBuffer(rows)
    .SetOpConnectorSize(conns)
    .SetExtensions({".json"})
    .SetSampler(std::move(sampler))
    .SetDecode(decode)
    .SetNumSamples(num_samples)
    .Build(&so);
  return so;
}

class MindDataTestAlbum : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestAlbum, TestSequentialAlbumWithSchema) {
  std::string folder_path = datasets_root_path_ + "/test_gen/images";
  std::string schema_file = datasets_root_path_ + "/test_gen/datasetSchema.json";
  std::vector<std::string> column_names = {"image", "label", "id"};
  auto tree = Build({AlbumSchema(16, 2, 32, folder_path, schema_file, column_names, false), Repeat(2)});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " <<  ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "label shape"
                    << tensor_map["label"] << "\n";
      i++;
      di.GetNextAsMap(&tensor_map);
    }
    MS_LOG(INFO) << "got rows" << i << "\n";
    EXPECT_TRUE(i == 14);
  }
}

TEST_F(MindDataTestAlbum, TestSequentialAlbumWithSchemaNoOrder) {
  std::string folder_path = datasets_root_path_ + "/test_gen/images";
  std::string schema_file = datasets_root_path_ + "/test_gen/datasetSchema.json";
  auto tree = Build({AlbumSchema(16, 2, 32, folder_path, schema_file), Repeat(2)});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "label shape"
                    << tensor_map["label"] << "\n";
      i++;
      di.GetNextAsMap(&tensor_map);
    }
    MS_LOG(INFO) << "got rows" << i << "\n";
    EXPECT_TRUE(i == 14);
  }
}

TEST_F(MindDataTestAlbum, TestSequentialAlbumWithSchemaFloat) {
  std::string folder_path = datasets_root_path_ + "/test_gen/images";
  // add the priority column
  std::string schema_file = datasets_root_path_ + "/test_gen/floatSchema.json";
  auto tree = Build({AlbumSchema(16, 2, 32, folder_path, schema_file), Repeat(2)});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    double priority = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      tensor_map["_priority"]->GetItemAt<double>(&priority, {});
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "label shape"
                    << tensor_map["label"]  << "priority: " << priority << "\n";
      i++;
      di.GetNextAsMap(&tensor_map);
    }
    MS_LOG(INFO) << "got rows" << i << "\n";
    EXPECT_TRUE(i == 14);
  }
}

TEST_F(MindDataTestAlbum, TestSequentialAlbumWithFullSchema) {
  std::string folder_path = datasets_root_path_ + "/test_gen/images";
  // add the priority column
  std::string schema_file = datasets_root_path_ + "/test_gen/fullSchema.json";
  auto tree = Build({AlbumSchema(16, 2, 32, folder_path, schema_file), Repeat(2)});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    double priority = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      tensor_map["_priority"]->GetItemAt<double>(&priority, {});
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "label shape"
                    << tensor_map["label"]  << "priority: " << priority << " embedding : " <<
		    tensor_map["_embedding"]->shape() << "\n";
      i++;
      di.GetNextAsMap(&tensor_map);
    }
    MS_LOG(INFO) << "got rows" << i << "\n";
    EXPECT_TRUE(i == 14);
  }
}

TEST_F(MindDataTestAlbum, TestAlbumDatasetExample) {
  // Create a Album Dataset
  std::string folder_path = datasets_root_path_ + "/test_gen/images";
  std::string schema_file = datasets_root_path_ + "/test_gen/fullSchema.json";
  std::vector<std::string> column_names =
      {"image", "label", "id", "_priority", "_embedding", "_segmented_image", "_processed_image"};
  std::shared_ptr<Dataset> ds = Dataset::AlbumDataset(folder_path, schema_file, column_names, true);
  if (ds == nullptr) { EXPECT_TRUE(false); }

  // Create a Repeat operation on ds
  int32_t repeat_num = 2;
  ds = ds->Repeat(repeat_num);
  if (ds == nullptr) { EXPECT_TRUE(false); }

  // Create objects for the tensor ops
  std::shared_ptr<TensorOp> resize_op = vision::Resize({32, 32});
  if (resize_op == nullptr) { EXPECT_TRUE(false); }

  std::shared_ptr<TensorOp> center_crop_op = vision::CenterCrop({16, 16});
  if (center_crop_op == nullptr) { EXPECT_TRUE(false); }

  // Create a Map operation on ds
  ds = ds->Map({resize_op, center_crop_op});
  if (ds == nullptr) { EXPECT_TRUE(false); }

  // Create a Batch operation on ds
  int32_t batch_size = 1;
  ds = ds->Batch(batch_size);
  if (ds == nullptr) { EXPECT_TRUE(false); }

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  if (iter == nullptr) { EXPECT_TRUE(false); }

  // Iterate the dataset and get the each row
  std::unordered_map<std::string, std::shared_ptr<Tensor>> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row["image"];
    MS_LOG(INFO) << "Tensor image shape: " << image->shape();
    iter->GetNextRow(&row);
  }

  EXPECT_TRUE(i == 14);

  // Manually terminate the pipeline
  iter->Stop();
}
