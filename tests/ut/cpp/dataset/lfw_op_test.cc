/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include <iostream>
#include <memory>
#include <string>
#include "common/common.h"
#include "utils/ms_utils.h"
#include "minddata/dataset/core/client.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/engine/datasetops/source/lfw_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/distributed_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/pk_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/random_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/subset_random_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/weighted_random_sampler.h"
#include "minddata/dataset/util/status.h"
#include "gtest/gtest.h"
#include "utils/log_adapter.h"
#include "securec.h"

namespace common = mindspore::common;
using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::ERROR;

std::shared_ptr<BatchOp> Batch(int batch_size = 1, bool drop = false);

std::shared_ptr<RepeatOp> Repeat(int repeat_cnt);

std::shared_ptr<ExecutionTree> Build(std::vector<std::shared_ptr<DatasetOp>> ops);

std::shared_ptr<LFWOp> LFW(int64_t num_works, int64_t rows, int64_t conns, std::string path, bool shuf = false,
                           std::shared_ptr<SamplerRT> sampler = nullptr, bool decode = false) {
  std::shared_ptr<LFWOp> so;
  LFWOp::Builder builder;
  Status rc = builder.SetNumWorkers(num_works)
                .SetLFWDir(path)
                .SetOpConnectorSize(conns)
                .SetSampler(std::move(sampler))
                .SetDecode(decode)
                .Build(&so);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Fail to build LFWOp: " << rc.ToString() << "\n";
  }
  return so;
}

Status Create1DTensor(std::shared_ptr<Tensor> *sample_ids, int64_t num_elements, unsigned char *data = nullptr,
                      DataType::Type data_type = DataType::DE_UINT32) {
  TensorShape shape(std::vector<int64_t>(1, num_elements));
  RETURN_IF_NOT_OK(Tensor::CreateFromMemory(shape, DataType(data_type), data, sample_ids));

  return Status::OK();
}

class MindDataTestLFWSampler : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestLFWSampler, TestSequentialLFWWithRepeat) {
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  auto op1 = LFW(16, 2, 32, folder_path, false);
  auto op2 = Repeat(2);
  op1->set_total_repeats(2);
  op1->set_num_repeats_per_epoch(2);
  auto tree = Build({op1, op2});
  tree->Prepare();
  int32_t res[] = {0, 1, 2, 3};
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 13233);
  }
}

TEST_F(MindDataTestLFWSampler, TestRandomLFW) {
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  auto tree = Build({LFW(16, 2, 32, folder_path, true, nullptr)});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 13233);
  }
}

TEST_F(MindDataTestLFWSampler, TestRandomSamplerLFW) {
  int32_t original_seed = GlobalContext::config_manager()->seed();
  GlobalContext::config_manager()->set_seed(0);
  int64_t num_samples = 12;
  std::shared_ptr<SamplerRT> sampler = std::make_unique<RandomSamplerRT>(num_samples, true, true);
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  auto tree = Build({LFW(16, 2, 32, folder_path, false, std::move(sampler))});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 12);
  }
  GlobalContext::config_manager()->set_seed(original_seed);
}

TEST_F(MindDataTestLFWSampler, TestSequentialLFWWithRepeatBatch) {
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  auto op1 = LFW(16, 2, 32, folder_path, false);
  auto op2 = Repeat(2);
  auto op3 = Batch(11);
  op1->set_total_repeats(2);
  op1->set_num_repeats_per_epoch(2);
  auto tree = Build({op1, op2, op3});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 8);
  }
}

TEST_F(MindDataTestLFWSampler, TestWeightedRandomSamplerLFW) {
  // num samples to draw.
  int64_t num_samples = 12;
  int64_t total_samples = 44;
  int64_t samples_per_tensor = 10;
  std::vector<double> weights(total_samples, std::rand() % 100);

  // create sampler with replacement = replacement
  std::shared_ptr<SamplerRT> sampler =
    std::make_shared<WeightedRandomSamplerRT>(num_samples, weights, true, samples_per_tensor);

  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  auto tree = Build({LFW(16, 2, 32, folder_path, false, std::move(sampler))});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 12);
  }
}

TEST_F(MindDataTestLFWSampler, TestDistributedSampler) {
  int64_t num_samples = 0;
  std::shared_ptr<SamplerRT> sampler = std::make_shared<DistributedSamplerRT>(num_samples, 11, 10, false);
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  auto op1 = LFW(16, 2, 32, folder_path, false, std::move(sampler));
  auto op2 = Repeat(4);
  op1->set_total_repeats(4);
  op1->set_num_repeats_per_epoch(4);
  auto tree = Build({op1, op2});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 16);
  }
}

TEST_F(MindDataTestLFWSampler, TestLFWDecode) {
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  int64_t num_samples = 20;
  int64_t start_index = 0;
  auto seq_sampler = std::make_shared<SequentialSamplerRT>(num_samples, start_index);
  auto tree = Build({LFW(16, 2, 32, folder_path, false, std::move(seq_sampler), true)});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    ASSERT_OK(di.GetNextAsMap(&tensor_map));
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 20);
  }
}

TEST_F(MindDataTestLFWSampler, TestLFWSharding1) {
  int64_t num_samples = 5;
  std::shared_ptr<SamplerRT> sampler = std::make_shared<DistributedSamplerRT>(num_samples, 4, 0, false);
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  // numWrks, rows, conns, path, shuffle, sampler, numSamples, decode
  auto tree = Build({LFW(16, 2, 32, folder_path, false, std::move(sampler), {})});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 5);
  }
}

TEST_F(MindDataTestLFWSampler, TestLFWSharding2) {
  int64_t num_samples = 12;
  std::shared_ptr<SamplerRT> sampler = std::make_shared<DistributedSamplerRT>(num_samples, 4, 3, false);
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  // numWrks, rows, conns, path, shuffle, sampler, numSamples, decode
  auto tree = Build({LFW(16, 16, 32, folder_path, false, std::move(sampler), {})});
  tree->Prepare();
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    rc = di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    EXPECT_TRUE(tensor_map.size() == 11);
  }
}
