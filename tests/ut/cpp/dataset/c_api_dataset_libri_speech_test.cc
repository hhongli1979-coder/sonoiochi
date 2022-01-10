/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "include/dataset/transforms.h"

using namespace mindspore::dataset;
using mindspore::dataset::Tensor;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

/// Feature: LibriSpeechDataset
/// Description: test LibriSpeech
/// Expectation: get correct LibriSpeech dataset
TEST_F(MindDataTestPipeline, TestLibriSpeechBasic) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLibriSpeechBasic.";

  std::string folder_path = datasets_root_path_ + "/testLibriSpeechData";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  uint64_t i = 0;

  while (row.size() != 0) {
    auto waveform = row["waveform"];
    auto sample_rate = row["sample_rate"];
    auto utterance = row["utterance"];
    auto speaker_id = row["speaker_id"];
    auto chapter_id = row["chapter_id"];
    auto utterance_id = row["utterance_id"];

    MS_LOG(INFO) << "Tensor waveform shape: " << waveform.Shape();
    i++;

    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 3);

  iter->Stop();
}

/// Feature: LibriSpeechDataset
/// Description: test LibriSpeech with Pipeline
/// Expectation: get correct LibriSpeech dataset
TEST_F(MindDataTestPipeline, TestLibriSpeechBasicWithPipeline) {
  MS_LOG(INFO) << "Doing DataSetOpBatchTest-TestLibriSpeechBasicWithPipeline.";

  // Create a LibriSpeechDataset Dataset
  std::string folder_path = datasets_root_path_ + "/testLibriSpeechData";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "train-clean-100", std::make_shared<SequentialSampler>(0, 2));
  EXPECT_NE(ds, nullptr);
  auto op = transforms::PadEnd({1, 10000});
  std::vector<std::string> input_columns = {"waveform"};
  std::vector<std::string> output_columns = {"waveform"};
  std::vector<std::string> project_columns = {"utterance", "speaker_id", "chapter_id", "utterance_id", "waveform"};
  ds = ds->Map({op}, input_columns, output_columns, project_columns);
  EXPECT_NE(ds, nullptr);
  ds = ds->Repeat(5);
  EXPECT_NE(ds, nullptr);
  ds = ds->Batch(2);
  EXPECT_NE(ds, nullptr);
  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);
  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);
  std::vector<std::string> expected_utterance = {"GOOD MORNING", "GOOD AFTERNOON"};
  std::vector<uint32_t> expected_speaker_id = {121, 121};
  std::vector<uint32_t> expected_chapter_id = {121726, 121726};
  std::vector<uint32_t> expected_utterance_id = {0, 1};
  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto waveform = row["waveform"];
    auto utterance = row["utterance"];
    auto sample_rate = row["sample_rate"];
    auto speaker_id = row["speaker_id"];
    auto chapter_id = row["chapter_id"];
    auto utterance_id = row["utterance_id"];

    std::shared_ptr<Tensor> de_expected_utterance;
    ASSERT_OK(Tensor::CreateFromVector(expected_utterance, &de_expected_utterance));
    mindspore::MSTensor fix_expected_utterance =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expected_utterance));
    EXPECT_MSTENSOR_EQ(utterance, fix_expected_utterance);

    std::shared_ptr<Tensor> de_expected_speaker_id;
    ASSERT_OK(Tensor::CreateFromVector(expected_speaker_id, &de_expected_speaker_id));
    mindspore::MSTensor fix_expected_speaker_id =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expected_speaker_id));
    EXPECT_MSTENSOR_EQ(speaker_id, fix_expected_speaker_id);

    std::shared_ptr<Tensor> de_expected_chapter_id;
    ASSERT_OK(Tensor::CreateFromVector(expected_chapter_id, &de_expected_chapter_id));
    mindspore::MSTensor fix_expected_chapter_id =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expected_chapter_id));
    EXPECT_MSTENSOR_EQ(chapter_id, fix_expected_chapter_id);

    std::shared_ptr<Tensor> de_expected_utterance_id;
    ASSERT_OK(Tensor::CreateFromVector(expected_utterance_id, &de_expected_utterance_id));
    mindspore::MSTensor fix_expected_utterance_id =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expected_utterance_id));
    EXPECT_MSTENSOR_EQ(utterance_id, fix_expected_utterance_id);

    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 5);
  iter->Stop();
}

/// Feature: LibriSpeechDataset
/// Description: test LibriSpeech with invalid directory
/// Expectation: get correct LibriSpeech dataset
TEST_F(MindDataTestPipeline, TestLibriSpeechError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLibriSpeechError.";

  // Create a LibriSpeech Dataset with non-existing dataset dir
  std::shared_ptr<Dataset> ds0 = LibriSpeech("NotExistFile");
  EXPECT_NE(ds0, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter0 = ds0->CreateIterator();
  // Expect failure: invalid LibriSpeech input
  EXPECT_EQ(iter0, nullptr);

  // Create a LibriSpeech Dataset with invalid string of dataset dir
  std::shared_ptr<Dataset> ds1 = LibriSpeech(":*?\"<>|`&;'");
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid LibriSpeech input
  EXPECT_EQ(iter1, nullptr);
}

/// Feature: LibriSpeechDataset
/// Description: test LibriSpeech with Getters
/// Expectation: dataset is null
TEST_F(MindDataTestPipeline, TestLibriSpeechGetters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLibriSpeechGetters.";

  std::string folder_path = datasets_root_path_ + "/testLibriSpeechData";
  // Create a LibriSpeech Dataset.
  std::shared_ptr<Dataset> ds1 = LibriSpeech(folder_path);
  std::shared_ptr<Dataset> ds2 = LibriSpeech(folder_path, "train-clean-100");

  std::vector<std::string> column_names = {"waveform",   "sample_rate", "utterance",
                                           "speaker_id", "chapter_id",  "utterance_id"};

  EXPECT_NE(ds1, nullptr);
  EXPECT_EQ(ds1->GetDatasetSize(), 3);
  EXPECT_EQ(ds1->GetColumnNames(), column_names);

  EXPECT_NE(ds2, nullptr);
  EXPECT_EQ(ds2->GetDatasetSize(), 3);
  EXPECT_EQ(ds2->GetColumnNames(), column_names);
}

/// Feature: LibriSpeechDataset
/// Description: test LibriSpeech dataset with invalid usage
/// Expectation: dataset is null
TEST_F(MindDataTestPipeline, TestLibriSpeechWithInvalidUsageError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLibriSpeechWithInvalidUsageError.";

  std::string folder_path = datasets_root_path_ + "/testLibriSpeechData";
  // Create a LibriSpeech Dataset.
  std::shared_ptr<Dataset> ds1 = LibriSpeech(folder_path, "----");
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid LibriSpeech input, sampler cannot be nullptr
  EXPECT_EQ(iter1, nullptr);

  std::shared_ptr<Dataset> ds2 = LibriSpeech(folder_path, "csacs");
  EXPECT_NE(ds2, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter2 = ds2->CreateIterator();
  // Expect failure: invalid LibriSpeech input, sampler cannot be nullptr
  EXPECT_EQ(iter2, nullptr);
}

/// Feature: LibriSpeechDataset
/// Description: test LibriSpeech dataset with null sampler
/// Expectation: dataset is null
TEST_F(MindDataTestPipeline, TestLibriSpeechWithNullSamplerError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLibriSpeechWithNullSamplerError.";

  std::string folder_path = datasets_root_path_ + "/testLibriSpeechData";
  // Create a LibriSpeech Dataset.
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "train-clean-100", nullptr);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid LibriSpeech input, sampler cannot be nullptr
  EXPECT_EQ(iter, nullptr);
}

/// Feature: LibriSpeechDataset
/// Description: test LibriSpeech with sequential sampler
/// Expectation: get correct LibriSpeech dataset
TEST_F(MindDataTestPipeline, TestLibriSpeechNumSamplers) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLibriSpeechNumSamplers.";

  std::string folder_path = datasets_root_path_ + "/testLibriSpeechData";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "all", std::make_shared<SequentialSampler>(0, 2));
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  std::string_view utterance_idx;
  uint32_t speaker_idx_id = 0, chapter_idx_id = 0, utterance_idx_id = 0;
  std::vector<std::string> expected_utterance = {"GOOD MORNING", "GOOD AFTERNOON"};
  std::vector<uint32_t> expected_speaker_id = {121, 121};
  std::vector<uint32_t> expected_chapter_id = {121726, 121726};
  std::vector<uint32_t> expected_utterance_id = {0, 1};
  uint32_t rate = 0;
  uint64_t i = 0;

  while (row.size() != 0) {
    auto waveform = row["waveform"];
    auto sample_rate = row["sample_rate"];
    auto utterance = row["utterance"];
    auto speaker_id = row["speaker_id"];
    auto chapter_id = row["chapter_id"];
    auto utterance_id = row["utterance_id"];

    MS_LOG(INFO) << "Tensor waveform shape: " << waveform.Shape();

    std::shared_ptr<Tensor> trate;
    ASSERT_OK(Tensor::CreateFromMSTensor(sample_rate, &trate));
    ASSERT_OK(trate->GetItemAt<uint32_t>(&rate, {}));
    EXPECT_EQ(rate, 16000);
    MS_LOG(INFO) << "Tensor utterance rate: " << rate;

    std::shared_ptr<Tensor> de_utterance;
    ASSERT_OK(Tensor::CreateFromMSTensor(utterance, &de_utterance));
    ASSERT_OK(de_utterance->GetItemAt(&utterance_idx, {}));
    std::string s_utterance(utterance_idx);
    EXPECT_STREQ(s_utterance.c_str(), expected_utterance[i].c_str());
    MS_LOG(INFO) << "Tensor utterance value: " << utterance_idx;

    std::shared_ptr<Tensor> de_speaker_id;
    ASSERT_OK(Tensor::CreateFromMSTensor(speaker_id, &de_speaker_id));
    ASSERT_OK(de_speaker_id->GetItemAt<uint32_t>(&speaker_idx_id, {}));
    EXPECT_EQ(speaker_idx_id, expected_speaker_id[i]);
    MS_LOG(INFO) << "Tensor speaker_id value: " << speaker_idx_id;

    std::shared_ptr<Tensor> de_chapter_id;
    ASSERT_OK(Tensor::CreateFromMSTensor(chapter_id, &de_chapter_id));
    ASSERT_OK(de_chapter_id->GetItemAt<uint32_t>(&chapter_idx_id, {}));
    EXPECT_EQ(chapter_idx_id, expected_chapter_id[i]);
    MS_LOG(INFO) << "Tensor chapter_id value: " << chapter_idx_id;

    std::shared_ptr<Tensor> de_utterance_id;
    ASSERT_OK(Tensor::CreateFromMSTensor(utterance_id, &de_utterance_id));
    ASSERT_OK(de_utterance_id->GetItemAt<uint32_t>(&utterance_idx_id, {}));
    EXPECT_EQ(utterance_idx_id, expected_utterance_id[i]);
    MS_LOG(INFO) << "Tensor utterance_id value: " << utterance_idx_id;

    i++;
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 2);

  iter->Stop();
}