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
#include "minddata/dataset/engine/datasetops/source/imdb_op.h"

#include <iostream>
#include <memory>
#include <string>

#include "common/common.h"
#include "gtest/gtest.h"
#include "minddata/dataset/core/client.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/engine/datasetops/source/sampler/distributed_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/pk_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/random_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/subset_random_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/weighted_random_sampler.h"
#include "minddata/dataset/util/status.h"
#include "securec.h"
#include "utils/log_adapter.h"
#include "utils/ms_utils.h"

namespace common = mindspore::common;

using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::ERROR;

// std::shared_ptr<BatchOp> Batch(int batch_size = 1, bool drop = false);

// std::shared_ptr<RepeatOp> Repeat(int repeat_cnt);

// std::shared_ptr<ExecutionTree> Build(std::vector<std::shared_ptr<DatasetOp>>
// ops);

std::shared_ptr<ImdbOp> Imdb(int64_t num_works, int64_t rows, int64_t conns,
                             std::string path, std::string usage,
                             bool shuf = false,
                             std::shared_ptr<SamplerRT> sampler = nullptr,
                             std::map<std::string, int32_t> map = {}) {
  std::unique_ptr<DataSchema> schema = std::make_unique<DataSchema>();
  TensorShape scalar = TensorShape::CreateScalar();
  (void)schema->AddColumn(ColDescriptor("text", DataType(DataType::DE_UINT8),
                                        TensorImpl::kFlexible, 1));
  (void)schema->AddColumn(ColDescriptor("label", DataType(DataType::DE_INT32),
                                        TensorImpl::kFlexible, 0, &scalar));
  std::set<std::string> ext = {
      ".txt",
  };
  if (sampler == nullptr) {
    int64_t num_samples =
        0;  // default num samples of 0 means to sample entire set of data
    int64_t start_index = 0;
    sampler = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
  }
  std::shared_ptr<ImdbOp> so =
      std::make_shared<ImdbOp>(num_works, path, usage, conns, false, ext, map,
                               std::move(schema), sampler);
  return so;
}

Status Create1DTensorImdb(std::shared_ptr<Tensor> *sample_ids,
                          int64_t num_elements, unsigned char *data = nullptr,
                          DataType::Type data_type = DataType::DE_UINT32) {
  TensorShape shape(std::vector<int64_t>(1, num_elements));
  RETURN_IF_NOT_OK(
      Tensor::CreateFromMemory(shape, DataType(data_type), data, sample_ids));

  return Status::OK();
}

class MindDataTestImdbSampler : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestImdbSampler, TestSequentialImdbWithRepeat) {
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  auto op1 = Imdb(16, 2, 32, folder_path, "test", false);
  auto op2 = Repeat(2);
  op1->set_total_repeats(2);
  op1->set_num_repeats_per_epoch(2);
  auto tree = Build({op1, op2});
  tree->Prepare();
  int32_t res[] = {0, 1};
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_TRUE(res[(i % 22) / 11] == label);
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["text"]->shape()
                    << "label:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 44);
  }
}

TEST_F(MindDataTestImdbSampler, TestRandomImdb) {
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  auto tree = Build({Imdb(16, 2, 32, folder_path, "test", true, nullptr)});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["text"]->shape()
                    << "label:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 22);
  }
}

TEST_F(MindDataTestImdbSampler, TestRandomSamplerImdb) {
  int32_t original_seed = GlobalContext::config_manager()->seed();
  GlobalContext::config_manager()->set_seed(0);
  int64_t num_samples = 12;
  std::shared_ptr<SamplerRT> sampler =
      std::make_unique<RandomSamplerRT>(true, num_samples, true);
  int32_t res[] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0};  // ground truth label
  // label
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  auto tree =
      Build({Imdb(16, 2, 32, folder_path, "test", false, std::move(sampler))});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_TRUE(res[i] == label);
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["text"]->shape()
                    << "label:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 12);
  }
  GlobalContext::config_manager()->set_seed(original_seed);
}

TEST_F(MindDataTestImdbSampler, TestSequentialImdbWithRepeatBatch) {
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  auto op1 = Imdb(16, 2, 32, folder_path, "test", false);
  auto op2 = Repeat(2);
  auto op3 = Batch(11);
  op1->set_total_repeats(2);
  op1->set_num_repeats_per_epoch(2);
  auto tree = Build({op1, op2, op3});
  tree->Prepare();
  int32_t res[2][11] = {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    while (tensor_map.size() != 0) {
      std::shared_ptr<Tensor> label;
      Create1DTensorImdb(&label, 11,
                         reinterpret_cast<unsigned char *>(res[i % 2]),
                         DataType::DE_INT32);
      EXPECT_TRUE((*label) == (*tensor_map["label"]));
      MS_LOG(DEBUG) << "row: " << i << " " << tensor_map["text"]->shape()
                    << " (*label):" << (*label)
                    << " *tensor_map[label]: " << *tensor_map["label"]
                    << std::endl;
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 4);
  }
}

TEST_F(MindDataTestImdbSampler, TestSubsetRandomSamplerImdb) {
  // id range 0 - 10 is label 0, and id range 11 - 21 is label 1
  std::vector<int64_t> indices({0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 11});
  int64_t num_samples = 0;
  std::shared_ptr<SamplerRT> sampler =
      std::make_shared<SubsetRandomSamplerRT>(indices, num_samples);
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  // Expect 6 samples for label 0 and 1
  int res[2] = {6, 6};
  auto tree =
      Build({Imdb(16, 2, 32, folder_path, "test", false, std::move(sampler))});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      res[label]--;
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_EQ(res[0], 0);
    EXPECT_EQ(res[1], 0);
    EXPECT_TRUE(i == 12);
  }
}

TEST_F(MindDataTestImdbSampler, TestWeightedRandomSamplerImdb) {
  // num samples to draw.
  int64_t num_samples = 12;
  int64_t total_samples = 22;
  int64_t samples_per_tensor = 10;
  std::vector<double> weights(total_samples, std::rand() % 100);

  // create sampler with replacement = replacement
  std::shared_ptr<SamplerRT> sampler =
      std::make_shared<WeightedRandomSamplerRT>(weights, num_samples, true,
                                                samples_per_tensor);

  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  auto tree =
      Build({Imdb(16, 2, 32, folder_path, "test", false, std::move(sampler))});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 12);
  }
}

TEST_F(MindDataTestImdbSampler, TestImdbClassIndex) {
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  std::map<std::string, int32_t> map;
  map["pos"] = 333;
  map["neg"] = 111;
  map["wrong folder name"] = 1234;  // this is skipped
  auto tree =
      Build({Imdb(16, 2, 32, folder_path, "test", false, nullptr, map)});
  int64_t res[2] = {111, 333};
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_TRUE(label == res[i / 11]);
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["text"]->shape()
                    << "label:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 22);
  }
}

TEST_F(MindDataTestImdbSampler, TestDistributedSampler) {
  int64_t num_samples = 0;
  std::shared_ptr<SamplerRT> sampler =
      std::make_shared<DistributedSamplerRT>(11, 10, false, num_samples);
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  auto op1 = Imdb(16, 2, 32, folder_path, "test", false, std::move(sampler));
  auto op2 = Repeat(4);
  op1->set_total_repeats(4);
  op1->set_num_repeats_per_epoch(4);
  auto tree = Build({op1, op2});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_EQ(i % 2, label);
      MS_LOG(DEBUG) << "row:" << i << "\tlabel:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 8);
  }
}

TEST_F(MindDataTestImdbSampler, TestPKSamplerImdb) {
  int64_t num_samples = 0;
  std::shared_ptr<SamplerRT> sampler =
      std::make_shared<PKSamplerRT>(3, false, num_samples, 2);
  int32_t res[] = {0, 0, 0, 1, 1, 1};  // ground truth label
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  auto tree =
      Build({Imdb(16, 2, 32, folder_path, "test", false, std::move(sampler))});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_TRUE(res[i] == label);
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["text"]->shape()
                    << "label:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }

    EXPECT_TRUE(i == 6);
  }
}

TEST_F(MindDataTestImdbSampler, TestRandomImdbAll) {
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  int i = 0;
  auto tree = Build({Imdb(16, 2, 32, folder_path, "all", true, nullptr)});
  tree->Prepare();
  Status rc = tree->Launch();

  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    MS_LOG(ERROR) << sizeof(di) << sizeof(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());

    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["text"]->shape()
                    << "label:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 44);
  }
}

TEST_F(MindDataTestImdbSampler, TestImdbSharding1) {
  int64_t num_samples = 5;
  std::shared_ptr<SamplerRT> sampler =
      std::make_shared<DistributedSamplerRT>(4, 0, false, num_samples);
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  // numWrks, rows, conns, path, shuffle, sampler, map, numSamples
  auto tree = Build(
      {Imdb(16, 2, 32, folder_path, "test", false, std::move(sampler), {})});
  tree->Prepare();
  Status rc = tree->Launch();
  int32_t labels[5] = {0, 0, 0, 1, 1};
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    MS_LOG(ERROR) << sizeof(di) << sizeof(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_EQ(labels[i], label);
      MS_LOG(DEBUG) << "row:" << i << "\tlabel:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 5);
  }
}

TEST_F(MindDataTestImdbSampler, TestImdbSharding2) {
  int64_t num_samples = 12;
  std::shared_ptr<SamplerRT> sampler =
      std::make_shared<DistributedSamplerRT>(2, 1, false, num_samples);
  std::string folder_path = datasets_root_path_ + "/testImdbData/data";
  // numWrks, rows, conns, path, shuffle, sampler, map, numSamples
  auto tree = Build(
      {Imdb(16, 16, 32, folder_path, "test", false, std::move(sampler), {})});
  tree->Prepare();
  Status rc = tree->Launch();
  uint32_t labels[11] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: "
                  << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_EQ(labels[i], label);
      MS_LOG(DEBUG) << "row:" << i << "\tlabel:" << label << "\n";
      i++;
      ASSERT_OK(di.GetNextAsMap(&tensor_map));
    }
    EXPECT_TRUE(i == 11);
  }
}
