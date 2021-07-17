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
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "common/common.h"
#include "utils/ms_utils.h"
#include "minddata/dataset/core/client.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/engine/datasetops/source/stl10_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/random_sampler.h"
#include "minddata/dataset/engine/datasetops/source/sampler/subset_random_sampler.h"
#include "minddata/dataset/util/path.h"
#include "minddata/dataset/util/status.h"
#include "gtest/gtest.h"
#include "utils/log_adapter.h"
#include "securec.h"

namespace common = mindspore::common;

using namespace mindspore::dataset;
using mindspore::MsLogLevel::ERROR;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::LogStream;

std::shared_ptr<ExecutionTree> Build(std::vector<std::shared_ptr<DatasetOp>> ops);

std::shared_ptr<STL10Op> Build_STL10Op(std::string path, std::string usage, uint64_t num_works, uint64_t conns,
                                     std::shared_ptr<SamplerRT> sampler = nullptr) {
  std::shared_ptr<STL10Op> so;
  STL10Op::Builder builder;

  Status rc = builder.SetNumWorkers(num_works)
    .SetDir(path)
    .SetUsage(usage)
    .SetOpConnectorSize(conns)
    .SetSampler(std::move(sampler))
    .Build(&so);
  return so;
}

class MindDataTestSTL10Op : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestSTL10Op, TestSequentialSamplerSTL10TrainDataset) {
    std::string folder_path = datasets_root_path_ + "/testSTL10Dataset/";
    auto tree = Build({Build_STL10Op(folder_path, "train", 16, 32, nullptr)});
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
        uint64_t i = 0;
        int32_t label = 0;
        // Note: only iterating first 100 rows then break out.
        while (tensor_map.size() != 0 && i < 100) {
        tensor_map["label"]->GetItemAt<int32_t>(&label, {});
        MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
        i++;
        ASSERT_OK(di.GetNextAsMap(&tensor_map));
        }
        EXPECT_TRUE(i == 100);
    }
}

TEST_F(MindDataTestSTL10Op, TestSequentialSamplerSTL10TestDataset) {
    std::string folder_path = datasets_root_path_ + "/testSTL10Dataset/";
    auto tree = Build({Build_STL10Op(folder_path, "test", 16, 32, nullptr)});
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
        uint64_t i = 0;
        int32_t label = 0;
        // Note: only iterating first 100 rows then break out.
        while (tensor_map.size() != 0 && i < 100) {
        tensor_map["label"]->GetItemAt<int32_t>(&label, {});
        MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
        i++;
        ASSERT_OK(di.GetNextAsMap(&tensor_map));
        }
        EXPECT_TRUE(i == 100);
    }
}

TEST_F(MindDataTestSTL10Op, TestSequentialSamplerSTL10UnlabeledDataset) {
    std::string folder_path = datasets_root_path_ + "/testSTL10Dataset/";
    auto tree = Build({Build_STL10Op(folder_path, "unlabeled", 16, 32, nullptr)});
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
        uint64_t i = 0;
        int32_t label = 0;
        // Note: only iterating first 100 rows then break out.
        while (tensor_map.size() != 0 && i < 100) {
        tensor_map["label"]->GetItemAt<int32_t>(&label, {});
        MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
        i++;
        ASSERT_OK(di.GetNextAsMap(&tensor_map));
        }
        EXPECT_TRUE(i == 100);
    }
}

TEST_F(MindDataTestSTL10Op, TestRandomSamplerSTL10TrainDataset) {
    uint32_t original_seed = GlobalContext::config_manager()->seed();
    GlobalContext::config_manager()->set_seed(0);
    std::shared_ptr<SamplerRT> sampler = std::make_unique<RandomSamplerRT>(12, true, true);
    std::string folder_path = datasets_root_path_ + "/testSTL10Dataset/";
    auto tree = Build({Build_STL10Op(folder_path, "train", 16, 32, std::move(sampler))});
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
        uint64_t i = 0;
        int32_t label = 0;
        while (tensor_map.size() != 0) {
            tensor_map["label"]->GetItemAt<int32_t>(&label, {});
            MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
            i++;
            ASSERT_OK(di.GetNextAsMap(&tensor_map));
        }
        EXPECT_TRUE(i == 12);
    }
    GlobalContext::config_manager()->set_seed(original_seed);
}


TEST_F(MindDataTestSTL10Op, TestRandomSamplerSTL10TestDataset) {
    uint32_t original_seed = GlobalContext::config_manager()->seed();
    GlobalContext::config_manager()->set_seed(0);
    std::shared_ptr<SamplerRT> sampler = std::make_unique<RandomSamplerRT>(12, true, true);
    std::string folder_path = datasets_root_path_ + "/testSTL10Dataset/";
    auto tree = Build({Build_STL10Op(folder_path, "test", 16, 32, std::move(sampler))});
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
        uint64_t i = 0;
        int32_t label = 0;
        while (tensor_map.size() != 0) {
            tensor_map["label"]->GetItemAt<int32_t>(&label, {});
            MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
            i++;
            ASSERT_OK(di.GetNextAsMap(&tensor_map));
        }
        EXPECT_TRUE(i == 12);
    }
    GlobalContext::config_manager()->set_seed(original_seed);
}

TEST_F(MindDataTestSTL10Op, TestRandomSamplerSTL10UnlabeledDataset) {
    uint32_t original_seed = GlobalContext::config_manager()->seed();
    GlobalContext::config_manager()->set_seed(0);
    std::shared_ptr<SamplerRT> sampler = std::make_unique<RandomSamplerRT>(12, true, true);
    std::string folder_path = datasets_root_path_ + "/testSTL10Dataset/";
    auto tree = Build({Build_STL10Op(folder_path, "unlabeled", 16, 32, std::move(sampler))});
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
        uint64_t i = 0;
        int32_t label = 0;
        while (tensor_map.size() != 0) {
            tensor_map["label"]->GetItemAt<int32_t>(&label, {});
            MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
            i++;
            ASSERT_OK(di.GetNextAsMap(&tensor_map));
        }
        EXPECT_TRUE(i == 12);
    }
    GlobalContext::config_manager()->set_seed(original_seed);
}