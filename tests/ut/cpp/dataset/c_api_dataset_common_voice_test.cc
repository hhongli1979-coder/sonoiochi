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

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice
/// Expectation: get correct CommonVoice dataset
TEST_F(MindDataTestPipeline, TestCommonVoiceBasic) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestCommonVoiceBasic.";

  std::string folder_path = datasets_root_path_ + "/testCommonVoiceData";
  std::shared_ptr<Dataset> ds = CommonVoice(folder_path);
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
    i++;
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 3);

  iter->Stop();
}

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice with Pipeline
/// Expectation: get correct CommonVoice dataset
TEST_F(MindDataTestPipeline, TestCommonVoiceBasicWithPipeline) {
  MS_LOG(INFO) << "Doing DataSetOpBatchTest-TestCommonVoiceBasicWithPipeline.";

  // Create a CommonVoiceDataset Dataset
  std::string folder_path = datasets_root_path_ + "/testCommonVoiceData";
  std::shared_ptr<Dataset> ds = CommonVoice(folder_path, "train", std::make_shared<SequentialSampler>(0, 2));
  EXPECT_NE(ds, nullptr);
  auto op = transforms::PadEnd({1, 100000});
  std::vector<std::string> input_columns = {"waveform"};
  std::vector<std::string> output_columns = {"waveform"};
  std::vector<std::string> project_columns = {"waveform", "sample_rate", "path", "sentence", "age"};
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
  std::vector<std::string> expected_path = {"zh-CN_00000000.mp3", "zh-CN_00000001.mp3"};
  std::vector<std::string> expected_sentence = {"中文语句1。", "中文语句2。"};
  std::vector<std::string> expected_age = {"", ""};
  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto waveform = row["waveform"];
    auto sample_rate = row["sample_rate"];
    auto path = row["path"];
    auto sentence = row["sentence"];
    auto age = row["age"];
    std::shared_ptr<Tensor> de_expected_path;
    ASSERT_OK(Tensor::CreateFromVector(expected_path, &de_expected_path));
    mindspore::MSTensor fix_expected_path =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expected_path));
    EXPECT_MSTENSOR_EQ(path, fix_expected_path);

    std::shared_ptr<Tensor> de_expected_sentence;
    ASSERT_OK(Tensor::CreateFromVector(expected_sentence, &de_expected_sentence));
    mindspore::MSTensor fix_expected_sentence =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expected_sentence));
    EXPECT_MSTENSOR_EQ(sentence, fix_expected_sentence);

    std::shared_ptr<Tensor> de_expected_age;
    ASSERT_OK(Tensor::CreateFromVector(expected_age, &de_expected_age));
    mindspore::MSTensor fix_expected_age =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expected_age));
    EXPECT_MSTENSOR_EQ(age, fix_expected_age);

    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 5);
  iter->Stop();
}

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice with invalid directory
/// Expectation: get correct CommonVoice dataset
TEST_F(MindDataTestPipeline, TestCommonVoiceError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestCommonVoiceError.";

  // Create a CommonVoice Dataset with non-existing dataset dir
  std::shared_ptr<Dataset> ds0 = CommonVoice("NotExistFile");
  EXPECT_NE(ds0, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter0 = ds0->CreateIterator();
  // Expect failure: invalid CommonVoice input
  EXPECT_EQ(iter0, nullptr);

  // Create a CommonVoice Dataset with invalid string of dataset dir
  std::shared_ptr<Dataset> ds1 = CommonVoice(":*?\"<>|`&;'");
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid CommonVoice input
  EXPECT_EQ(iter1, nullptr);
}

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice with Getters
/// Expectation: dataset is null
TEST_F(MindDataTestPipeline, TestCommonVoiceGetters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestCommonVoiceGetters.";

  std::string folder_path = datasets_root_path_ + "/testCommonVoiceData";
  // Create a CommonVoice Dataset.
  std::shared_ptr<Dataset> ds1 = CommonVoice(folder_path);
  std::shared_ptr<Dataset> ds2 = CommonVoice(folder_path, "train");

  std::vector<std::string> column_names = {"waveform", "sample_rate", "client_id", "path",   "sentence",
                                           "up_votes", "down_votes",  "age",       "gender", "accent"};

  EXPECT_NE(ds1, nullptr);
  EXPECT_EQ(ds1->GetDatasetSize(), 3);
  EXPECT_EQ(ds1->GetColumnNames(), column_names);

  EXPECT_NE(ds2, nullptr);
  EXPECT_EQ(ds2->GetDatasetSize(), 3);
  EXPECT_EQ(ds2->GetColumnNames(), column_names);
}

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice dataset with invalid usage
/// Expectation: dataset is null
TEST_F(MindDataTestPipeline, TestCommonVoiceWithInvalidUsageError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestCommonVoiceWithInvalidUsageError.";

  std::string folder_path = datasets_root_path_ + "/testCommonVoiceData";
  // Create a CommonVoice Dataset.
  std::shared_ptr<Dataset> ds1 = CommonVoice(folder_path, "----");
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid CommonVoice input, sampler cannot be nullptr
  EXPECT_EQ(iter1, nullptr);

  std::shared_ptr<Dataset> ds2 = CommonVoice(folder_path, "csacs");
  EXPECT_NE(ds2, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter2 = ds2->CreateIterator();
  // Expect failure: invalid CommonVoice input, sampler cannot be nullptr
  EXPECT_EQ(iter2, nullptr);
}

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice dataset with null sampler
/// Expectation: dataset is null
TEST_F(MindDataTestPipeline, TestCommonVoiceWithNullSamplerError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestCommonVoiceWithNullSamplerError.";

  std::string folder_path = datasets_root_path_ + "/testCommonVoiceData";
  // Create a CommonVoice Dataset.
  std::shared_ptr<Dataset> ds = CommonVoice(folder_path, "train", nullptr);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid CommonVoice input, sampler cannot be nullptr
  EXPECT_EQ(iter, nullptr);
}

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice with PKSampler error
/// Expectation: error traversing the dataset
TEST_F(MindDataTestPipeline, TestCommonVoicePKSamplerError) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestCommonVoicePKSamplerError.";
  std::string folder_path = datasets_root_path_ + "/testCommonVoiceData";
  std::shared_ptr<Dataset> ds = CommonVoice(folder_path, "train", std::make_shared<PKSampler>(2, false, 2));
  EXPECT_NE(ds, nullptr);

  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  EXPECT_ERROR(iter->GetNextRow(&row));
}

/// Feature: CommonVoiceDataset
/// Description: test CommonVoice with sequential sampler
/// Expectation: get correct CommonVoice dataset
TEST_F(MindDataTestPipeline, TestCommonVoiceSequentialSamplers) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestCommonVoiceSequentialSamplers.";

  std::string folder_path = datasets_root_path_ + "/testCommonVoiceData";
  std::shared_ptr<Dataset> ds = CommonVoice(folder_path, "train", std::make_shared<SequentialSampler>(0, 2));
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  std::string_view path_idx, sentence_idx, age_idx;
  std::vector<std::string> expected_path = {"zh-CN_00000000.mp3", "zh-CN_00000001.mp3"};
  std::vector<std::string> expected_sentence = {"中文语句1。", "中文语句2。"};
  std::vector<std::string> expected_age = {"", ""};
  uint32_t rate = 0;
  uint64_t i = 0;

  while (row.size() != 0) {
    auto waveform = row["waveform"];
    auto sample_rate = row["sample_rate"];
    auto path = row["path"];
    auto sentence = row["sentence"];
    auto age = row["age"];

    MS_LOG(INFO) << "Tensor waveform shape: " << waveform.Shape();

    std::shared_ptr<Tensor> trate;
    ASSERT_OK(Tensor::CreateFromMSTensor(sample_rate, &trate));
    ASSERT_OK(trate->GetItemAt<uint32_t>(&rate, {}));
    EXPECT_EQ(rate, 48000);

    std::shared_ptr<Tensor> de_path;
    ASSERT_OK(Tensor::CreateFromMSTensor(path, &de_path));
    ASSERT_OK(de_path->GetItemAt(&path_idx, {}));
    std::string s_path(path_idx);
    EXPECT_STREQ(s_path.c_str(), expected_path[i].c_str());

    std::shared_ptr<Tensor> de_sentence;
    ASSERT_OK(Tensor::CreateFromMSTensor(sentence, &de_sentence));
    ASSERT_OK(de_sentence->GetItemAt(&sentence_idx, {}));
    std::string s_sentence(sentence_idx);
    EXPECT_STREQ(s_sentence.c_str(), expected_sentence[i].c_str());

    std::shared_ptr<Tensor> de_age;
    ASSERT_OK(Tensor::CreateFromMSTensor(age, &de_age));
    ASSERT_OK(de_age->GetItemAt(&age_idx, {}));
    std::string s_age(age_idx);
    EXPECT_STREQ(s_age.c_str(), expected_age[i].c_str());

    i++;
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 2);

  iter->Stop();
}