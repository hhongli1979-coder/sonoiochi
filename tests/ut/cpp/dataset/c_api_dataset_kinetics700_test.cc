/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "common/common.h"
#include "minddata/dataset/include/dataset/datasets.h"

using namespace mindspore::dataset;
using mindspore::dataset::dsize_t;
using mindspore::dataset::Tensor;
using mindspore::dataset::TensorShape;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

/// Feature: Kinetics700
/// Description: test Kinetics700 default
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700Default) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700Default.";
  // Create a Kinetics700 Dataset
  std::string folder_path = datasets_root_path_ + "/testKinetics700Data";
  std::set<std::string> extensions = {".mp4"};
  std::shared_ptr<Dataset> ds = Kinetics700(folder_path, 3, "all", 2, 0, extensions);
  EXPECT_NE(ds, nullptr);
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);
  // // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  while (row.size() != 0) {
    auto video = row["video"];
    auto audio = row["audio"];
    EXPECT_EQ(video.Shape().size(), 4);
    EXPECT_EQ(audio.Shape().size(), 2);
    ASSERT_OK(iter->GetNextRow(&row));
  }
  // Manually terminate the pipeline
  iter->Stop();
}

/// Feature: Kinetics700
/// Description: test Kinetics700 GetDatasetSize
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700GetDatasetSize) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetDatasetSize.";
  // Create a Kinetics700 Dataset
  std::string folder_path = datasets_root_path_ + "/testKinetics700Data";
  std::set<std::string> extensions = {".mp4"};
  std::shared_ptr<Dataset> ds = Kinetics700(folder_path, 5, "all", 2, 20, extensions);
  EXPECT_NE(ds, nullptr);
  int64_t sizes = ds->GetDatasetSize();
  EXPECT_EQ(sizes, 24);
}

/// Feature: Kinetics700
/// Description: test Kinetics700 TestKinetics700GetDatasetUsageTrain
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700GetDatasetUsageTrain) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700GetDatasetUsageTrain.";
  // Create a Kinetics700 Dataset
  std::string folder_path = datasets_root_path_ + "/testKinetics700Data";
  std::set<std::string> extensions = {".mp4"};
  std::shared_ptr<Dataset> ds = Kinetics700(folder_path, 5, "train", 2, 20, extensions);
  EXPECT_NE(ds, nullptr);
  int64_t sizes = ds->GetDatasetSize();
  EXPECT_EQ(sizes, 12);
}

/// Feature: Kinetics700
/// Description: test Kinetics700 TestKinetics700GetDatasetUsageValid
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700GetDatasetUsageValid) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700GetDatasetUsageValid.";
  // Create a Kinetics700 Dataset
  std::string folder_path = datasets_root_path_ + "/testKinetics700Data";
  std::set<std::string> extensions = {".mp4"};
  std::shared_ptr<Dataset> ds = Kinetics700(folder_path, 5, "valid", 2, 20, extensions);
  EXPECT_NE(ds, nullptr);
  int64_t sizes = ds->GetDatasetSize();
  EXPECT_EQ(sizes, 6);
}

/// Feature: Kinetics700
/// Description: test Kinetics700 TestKinetics700GetDatasetUsageTest
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700GetDatasetUsageTest) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700GetDatasetUsageTest.";
  // Create a Kinetics700 Dataset
  std::string folder_path = datasets_root_path_ + "/testKinetics700Data";
  std::set<std::string> extensions = {".mp4"};
  std::shared_ptr<Dataset> ds = Kinetics700(folder_path, 5, "test", 2, 20, extensions);
  EXPECT_NE(ds, nullptr);
  int64_t sizes = ds->GetDatasetSize();
  EXPECT_EQ(sizes, 6);
}

/// Feature: Kinetics700
/// Description: test Kinetics700 Getter
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700Getters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700Getters.";
  std::string folder_path = datasets_root_path_ + "/testKinetics700Data";
  std::set<std::string> extensions = {".mp4"};
  std::shared_ptr<Dataset> ds = Kinetics700(folder_path, 5, "all", 10, 20, extensions);
  EXPECT_NE(ds, nullptr);
  std::vector<std::string> column_names = {"video", "audio", "label"};
  EXPECT_EQ(ds->GetColumnNames(), column_names);
}

/// Feature: Kinetics700
/// Description: test Kinetics700 Decode
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700Decode) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700Decode.";

  std::string dataset_path = datasets_root_path_ + "/testKinetics700Data";

  // Create a Kinetics700 Dataset
  std::shared_ptr<Dataset> ds = Kinetics700(dataset_path, 3, "all");
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto video = row["video"];
    auto audio = row["audio"];

    EXPECT_EQ(video.Shape().size(), 4);
    EXPECT_EQ(audio.Shape().size(), 2);

    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 88);

  // Manually terminate the pipeline
  iter->Stop();
}

/// Feature: Kinetics700
/// Description: test Kinetics700 with NumSamplers
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700NumSamplers) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700NumSamplers.";

  std::string dataset_path = datasets_root_path_ + "/testKinetics700Data";

  // Create a kinetics700 Dataset
  std::shared_ptr<Dataset> ds =
    Kinetics700(dataset_path, 2, "all", 1, 0, {".mp4"}, std::make_shared<RandomSampler>(false, 3));
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto video = row["video"];
    auto audio = row["audio"];
    EXPECT_EQ(video.Shape().size(), 4);
    EXPECT_EQ(audio.Shape().size(), 2);
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 3);

  // Manually terminate the pipeline
  iter->Stop();
}

/// Feature: Kinetics700
/// Description: test Kinetics700 Sampler Error
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700WithNullSamplerError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700WithNullSamplerError.";

  std::string dataset_path = datasets_root_path_ + "/testKinetics700Data";

  // Create a Kinetics700 Dataset
  std::shared_ptr<Dataset> ds = Kinetics700(dataset_path, 2, "all", 1, 0, {".mp4"}, nullptr);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid Kinetics700 input, sampler cannot be nullptr
  EXPECT_EQ(iter, nullptr);
}

/// Feature: Kinetics700
/// Description: test Kinetics700 Error
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestKinetics700Error) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKinetics700Error.";

  std::string dataset_path = datasets_root_path_ + "/testKinetics700Data";

  // Create a Kinetics700 Dataset with non-existing dataset dir
  std::shared_ptr<Dataset> ds0 = Kinetics700("NotExistDir", 5, "all");
  EXPECT_NE(ds0, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter0 = ds0->CreateIterator();
  // Expect failure: invalid Kinetics700 input
  EXPECT_EQ(iter0, nullptr);

  // Create a Kinetics700 Dataset with err frame_per_clip
  std::shared_ptr<Dataset> ds1 = Kinetics700(dataset_path, -1, "all");
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid Kinetics700 input
  EXPECT_EQ(iter1, nullptr);

  // Create a Kinetics700 Dataset with err frame_rate
  std::shared_ptr<Dataset> ds2 = Kinetics700(dataset_path, 3, "all", 1, -2);
  EXPECT_NE(ds2, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter2 = ds2->CreateIterator();
  // Expect failure: invalid Kinetics700 input
  EXPECT_EQ(iter2, nullptr);

  // Create a Kinetics700 Dataset with err usage
  std::shared_ptr<Dataset> ds3 = Kinetics700(dataset_path, 4, "abc", 1, 0);
  EXPECT_NE(ds3, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter3 = ds3->CreateIterator();
  // Expect failure: invalid Kinetics700 input
  EXPECT_EQ(iter3, nullptr);
}
