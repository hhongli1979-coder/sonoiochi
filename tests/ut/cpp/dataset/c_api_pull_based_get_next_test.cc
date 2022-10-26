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
#include "minddata/dataset/include/dataset/vision.h"

namespace common = mindspore::common;

using namespace mindspore::dataset;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

/// Feature: PullBasedIterator GetNextRowPullMode
/// Description: Test PullBasedIterator on Album
/// Expectation: Output is the same as the normal iterator
TEST_F(MindDataTestPipeline, TestGetNextPullBasedAlbum) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetNextPullBasedAlbums.";

  std::string folder_path = datasets_root_path_ + "/testAlbum/images";
  std::string schema_file = datasets_root_path_ + "/testAlbum/datasetSchema.json";
  std::vector<std::string> column_names = {"label", "image"};
  std::shared_ptr<Dataset> ds = Album(folder_path, schema_file, column_names);
  EXPECT_NE(ds, nullptr);

  std::vector<mindspore::MSTensor> row;
  std::shared_ptr<PullIterator> iter = ds->CreatePullBasedIterator();
  EXPECT_NE(iter, nullptr);

  ASSERT_OK(iter->GetNextRow(&row));
  auto count = 0;
  while (row.size() > 0) {
    ++count;
    ASSERT_OK(iter->GetNextRow(&row));
    auto image = row[1];
    auto label = row[0];
  }
  EXPECT_EQ(count, 7);

  // Manually terminate the pipeline
  iter->Stop();
}

/// Feature: PullBasedIterator GetNextRowPullMode
/// Description: Test PullBasedIterator on Cityscapes
/// Expectation: Output is the same as the normal iterator
TEST_F(MindDataTestPipeline, TestGetNextPullBasedCityscapes) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetNextPullBasedCityscapes.";

  std::string dataset_path = datasets_root_path_ + "/testCityscapesData/cityscapes";
  std::string usage = "train";        // quality_mode=fine 'train', 'test', 'val'  else 'train', 'train_extra', 'val'
  std::string quality_mode = "fine";  // fine coarse
  std::string task = "color";         // instance semantic polygon color

  // Create a Cityscapes Dataset
  std::shared_ptr<Dataset> ds = Cityscapes(dataset_path, usage, quality_mode, task);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<PullIterator> iter = ds->CreatePullBasedIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::vector<mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row[1];
    auto task = row[0];
    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 5);

  // Manually terminate the pipeline
  iter->Stop();
}

TEST_F(MindDataTestPipeline, TestGetNextPullBasedCelebA) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetNextPullBasedCelebA.";

  // Create a CelebA Dataset
  std::string folder_path = datasets_root_path_ + "/testCelebAData/";
  std::shared_ptr<Dataset> ds = CelebA(folder_path);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<PullIterator> iter = ds->CreatePullBasedIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::vector<mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  // order: image, level
  // Check if CelebA() read correct images/attr
  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row[0];
    auto level = row[1];
    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
    MS_LOG(INFO) << "Tensor level shape: " << level.Shape();

    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  EXPECT_EQ(i, 4);

  // Manually terminate the pipeline
  iter->Stop();
}

/// Feature: PullBasedIterator GetNextRowPullMode
/// Description: Test PullBasedIterator on CMUArctic
/// Expectation: Output is the same as the normal iterator
TEST_F(MindDataTestPipeline, TestGetNextPullBasedCMUArctic) {
  MS_LOG(INFO) << "Doing CMUArcticDataTestPipeline-TestGetNextPullBasedCMUArctic.";

  std::string folder_path = datasets_root_path_ + "/testCMUArcticData";
  // Create a CMUArctic Dataset.
  std::shared_ptr<Dataset> ds = CMUArctic(folder_path);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<PullIterator> iter = ds->CreatePullBasedIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::vector<mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  std::string_view transcript_idx, utterance_id_idx;
  uint32_t rate = 0;
  uint64_t i = 0;

  while (row.size() != 0) {
    // order: waveform, sample_rate, transcript, utterance_id
    auto waveform = row[0];
    auto sample_rate = row[1];
    auto transcript = row[2];
    auto utterance_id = row[3];

    MS_LOG(INFO) << "Tensor waveform shape: " << waveform.Shape();

    std::shared_ptr<Tensor> trate;
    ASSERT_OK(Tensor::CreateFromMSTensor(sample_rate, &trate));
    ASSERT_OK(trate->GetItemAt<uint32_t>(&rate, {}));
    MS_LOG(INFO) << "Audio sample rate: " << rate;

    std::shared_ptr<Tensor> de_transcript;
    ASSERT_OK(Tensor::CreateFromMSTensor(transcript, &de_transcript));
    ASSERT_OK(de_transcript->GetItemAt(&transcript_idx, {}));
    std::string s_transcript(transcript_idx);
    MS_LOG(INFO) << "Tensor transcript value: " << transcript_idx;

    std::shared_ptr<Tensor> de_utterance_id;
    ASSERT_OK(Tensor::CreateFromMSTensor(utterance_id, &de_utterance_id));
    ASSERT_OK(de_utterance_id->GetItemAt(&utterance_id_idx, {}));
    std::string s_utterance_id(utterance_id_idx);
    MS_LOG(INFO) << "Tensor utterance_id value: " << utterance_id_idx;
    i++;
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 3);

  // Manually terminate the pipeline
  iter->Stop();
}

// /// Feature: PullBasedIterator GetNextRowPullMode
// /// Description: Test PullBasedIterator on CMUArctic
// /// Expectation: Output is the same as the normal iterator
// TEST_F(MindDataTestPipeline, TestGetNextPullBasedCifar10) {
//   MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetNextPullBasedCifar10.";

//   // Create a Cifar10 Dataset
//   std::string folder_path = datasets_root_path_ + "/testCifar10Data/";
//   std::shared_ptr<Dataset> ds = Cifar10(folder_path, "all", std::make_shared<RandomSampler>(false, 10));
//   EXPECT_NE(ds, nullptr);

//   // Create an iterator over the result of the above dataset
//   // This will trigger the creation of the Execution Tree and launch it.
//   std::shared_ptr<PullIterator> iter = ds->CreatePullBasedIterator();
//   EXPECT_NE(iter, nullptr);

//   // Iterate the dataset and get each row
//   std::vector<mindspore::MSTensor> row;
//   ASSERT_OK(iter->GetNextRow(&row));

//   // order: image, label
//   EXPECT_EQ(row.size(), 2);

//   uint64_t i = 0;
//   while (row.size() != 0) {
//     i++;
//     auto image = row[0];
//     MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
//     auto label = row[1];
//     MS_LOG(INFO) << "Tensor label shape: " << label.Shape();
//     ASSERT_OK(iter->GetNextRow(&row));
//   }

//   EXPECT_EQ(i, 10);

//   // Manually terminate the pipeline
//   iter->Stop();
// }
