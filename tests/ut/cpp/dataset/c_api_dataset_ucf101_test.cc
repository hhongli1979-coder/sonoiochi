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

/// Feature: UCF101
/// Description: test UCF101 default
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestUCF101Default) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUCF101Default.";
  // Create a UCF101 Dataset
  std::string folder_path = datasets_root_path_ + "/testUCF101/data";
  std::string annotation_path = datasets_root_path_ + "/testUCF101/annotations";
  std::shared_ptr<Dataset> ds = UCF101(folder_path, annotation_path, 3, 2, 0, 2, "train");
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

/// Feature: UCF101
/// Description: test UCF101 GetDatasetSize
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestGetDatasetSize) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetDatasetSize.";
  // Create a UCF101 Dataset
  std::string folder_path = datasets_root_path_ + "/testUCF101/data";
  std::string annotation_path = datasets_root_path_ + "/testUCF101/annotations";
  std::shared_ptr<Dataset> ds = UCF101(folder_path, annotation_path, 5, 2, 20, 2, "train");
  EXPECT_NE(ds, nullptr);
  int64_t sizes = ds->GetDatasetSize();
  EXPECT_EQ(sizes, 255);
}

/// Feature: UCF101
/// Description: test UCF101 Getter
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestUCF101Getters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUCF101Getters.";
  std::string folder_path = datasets_root_path_ + "/testUCF101/data";
  std::string annotation_path = datasets_root_path_ + "/testUCF101/annotations";
  std::shared_ptr<Dataset> ds = UCF101(folder_path, annotation_path, 5, 10, 20, 2, "train");
  EXPECT_NE(ds, nullptr);
  std::vector<std::string> column_names = {"video", "audio", "label"};
  EXPECT_EQ(ds->GetColumnNames(), column_names);
}

/// Feature: UCF101
/// Description: test UCF101 Decode
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestUCF101Decode) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUCF101Decode.";

  std::string dataset_path = datasets_root_path_ + "/testUCF101/data";
  std::string annotation_path = datasets_root_path_ + "/testUCF101/annotations";

  // Create a UCF101 Dataset
  std::shared_ptr<Dataset> ds = UCF101(dataset_path, annotation_path, 3, 10, 20, 2, "train");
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
  EXPECT_EQ(i, 53);

  // Manually terminate the pipeline
  iter->Stop();
}

/// Feature: UCF101
/// Description: test UCF101 with NumSamplers
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestUCF101NumSamplers) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUCF101NumSamplers.";

  std::string dataset_path = datasets_root_path_ + "/testUCF101/data";
  std::string annotation_path = datasets_root_path_ + "/testUCF101/annotations";

  // Create a UCF101 Dataset
  std::shared_ptr<Dataset> ds =
    UCF101(dataset_path, annotation_path, 2, 1, 0, 2, "train", std::make_shared<RandomSampler>(false, 3));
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

/// Feature: UCF101
/// Description: test UCF101 Sampler Error
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestUCF101WithNullSamplerError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUCF101WithNullSamplerError.";

  std::string dataset_path = datasets_root_path_ + "/testUCF101/data";
  std::string annotation_path = datasets_root_path_ + "/testUCF101/annotations";

  // Create a UCF101 Dataset
  std::shared_ptr<Dataset> ds = UCF101(dataset_path, annotation_path, 2, 1, 0, 2, "train", nullptr);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid UCF101 input, sampler cannot be nullptr
  EXPECT_EQ(iter, nullptr);
}

/// Feature: UCF101
/// Description: test UCF101 Error
/// Expectation: the returned result is as expected
TEST_F(MindDataTestPipeline, TestUCF101Error) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUCF101Error.";

  std::string dataset_path = datasets_root_path_ + "/testUCF101/data";
  std::string annotation_path = datasets_root_path_ + "/testUCF101/annotations";

  // Create a UCF101 Dataset with non-existing dataset dir
  std::shared_ptr<Dataset> ds0 = UCF101("NotExistDir", annotation_path, 5);
  EXPECT_NE(ds0, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter0 = ds0->CreateIterator();
  // Expect failure: invalid UCF101 input
  EXPECT_EQ(iter0, nullptr);

  // Create a UCF101 Dataset with err frame_per_clip
  std::shared_ptr<Dataset> ds1 = UCF101(dataset_path, annotation_path, -1);
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid UCF101 input
  EXPECT_EQ(iter1, nullptr);

  // Create a UCF101 Dataset with err step_between_clips
  std::shared_ptr<Dataset> ds2 = UCF101(dataset_path, annotation_path, 3, -2);
  EXPECT_NE(ds2, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter2 = ds2->CreateIterator();
  // Expect failure: invalid UCF101 input
  EXPECT_EQ(iter2, nullptr);

  // Create a UCF101 Dataset with err frame_rate
  std::shared_ptr<Dataset> ds3 = UCF101(dataset_path, annotation_path, 4, 1, -1);
  EXPECT_NE(ds3, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter3 = ds3->CreateIterator();
  // Expect failure: invalid UCF101 input
  EXPECT_EQ(iter3, nullptr);
}