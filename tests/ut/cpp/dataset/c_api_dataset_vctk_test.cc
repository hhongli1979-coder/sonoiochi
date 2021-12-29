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

using namespace mindspore::dataset;
using mindspore::dataset::DataType;
using mindspore::dataset::Tensor;
using mindspore::dataset::TensorShape;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

/// Feature: VCTKDataset.
/// Description: read some samples from all files.
/// Expectation: 3 samples.
TEST_F(MindDataTestPipeline, TestVCTKDataset) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKDataset.";

  // Create a VCTK Dataset.
  std::string folder_path = datasets_root_path_ + "/testVCTKData";
  std::shared_ptr<Dataset> ds = VCTK(folder_path, "mic2", ".flac", std::make_shared<RandomSampler>(false, 3));
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  EXPECT_NE(row.find("waveform"), row.end());
  EXPECT_NE(row.find("sample_rate"), row.end());
  EXPECT_NE(row.find("transcript"), row.end());
  EXPECT_NE(row.find("speaker_id"), row.end());
  EXPECT_NE(row.find("utterance_id"), row.end());

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto waveform = row["waveform"];
    MS_LOG(INFO) << "Tensor waveform shape: " << waveform.Shape();
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 3);

  // Manually terminate the pipeline.
  iter->Stop();
}

/// Feature: VCTKDataset.
/// Description: read some samples with pipeline from all files.
/// Expectation: 3 * 2 samples.
TEST_F(MindDataTestPipeline, TestVCTKDatasetWithPipeline) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKDatasetWithPipeline.";

  // Create two VCTK Dataset
  std::string folder_path = datasets_root_path_ + "/testVCTKData";
  std::shared_ptr<Dataset> ds1 = VCTK(folder_path, "mic2", ".flac", std::make_shared<RandomSampler>(false, 3));
  std::shared_ptr<Dataset> ds2 = VCTK(folder_path, "mic1", ".flac", std::make_shared<RandomSampler>(false, 3));
  EXPECT_NE(ds1, nullptr);
  EXPECT_NE(ds2, nullptr);

  // Create two Repeat operation on ds
  int32_t repeat_num = 1;
  ds1 = ds1->Repeat(repeat_num);
  EXPECT_NE(ds1, nullptr);
  repeat_num = 1;
  ds2 = ds2->Repeat(repeat_num);
  EXPECT_NE(ds2, nullptr);

  // Create two Project operation on ds
  std::vector<std::string> column_project = {"waveform", "sample_rate", "transcript", "speaker_id", "utterance_id"};
  ds1 = ds1->Project(column_project);
  EXPECT_NE(ds1, nullptr);
  ds2 = ds2->Project(column_project);
  EXPECT_NE(ds2, nullptr);

  // Create a Concat operation on the ds
  ds1 = ds1->Concat({ds2});
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds1->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  EXPECT_NE(row.find("waveform"), row.end());
  EXPECT_NE(row.find("sample_rate"), row.end());
  EXPECT_NE(row.find("transcript"), row.end());
  EXPECT_NE(row.find("speaker_id"), row.end());
  EXPECT_NE(row.find("utterance_id"), row.end());

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto waveform = row["waveform"];
    MS_LOG(INFO) << "Tensor waveform shape: " << waveform.Shape();
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 3 * 2);

  // Manually terminate the pipeline
  iter->Stop();
}

/// Feature: VCTKDataset.
/// Description: read number of all samples from all files.
/// Expectation: 5
TEST_F(MindDataTestPipeline, TestVCTKGetDatasetSize) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKGetDatasetSize.";

  // Create a VCTK Dataset
  std::string folder_path = datasets_root_path_ + "/testVCTKData";
  std::shared_ptr<Dataset> ds = VCTK(folder_path, "mic1", ".flac");
  EXPECT_NE(ds, nullptr);

  EXPECT_EQ(ds->GetDatasetSize(), 5);
}

/// Feature: VCTKDataset.
/// Description: Includes tests for shape, type, size.
/// Expectation: correct shape, type, size.
TEST_F(MindDataTestPipeline, TestVCTKGetters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKGetters.";

  // Create a VCTK Dataset
  std::string folder_path = datasets_root_path_ + "/testVCTKData";
  std::shared_ptr<Dataset> ds = VCTK(folder_path, "mic2", ".flac");
  EXPECT_NE(ds, nullptr);

  EXPECT_EQ(ds->GetDatasetSize(), 3);
  std::vector<DataType> types = ToDETypes(ds->GetOutputTypes());
  std::vector<TensorShape> shapes = ToTensorShapeVec(ds->GetOutputShapes());
  std::vector<std::string> column_names = {"waveform", "sample_rate", "transcript", "speaker_id", "utterance_id"};
  int64_t num_classes = ds->GetNumClasses();
  EXPECT_EQ(types.size(), 5);
  EXPECT_EQ(types[0].ToString(), "float32");
  EXPECT_EQ(types[1].ToString(), "int32");
  EXPECT_EQ(types[2].ToString(), "string");
  EXPECT_EQ(types[3].ToString(), "string");
  EXPECT_EQ(types[4].ToString(), "string");
  EXPECT_EQ(shapes.size(), 5);
  EXPECT_EQ(shapes[1].ToString(), "<>");
  EXPECT_EQ(shapes[2].ToString(), "<>");
  EXPECT_EQ(shapes[3].ToString(), "<>");
  EXPECT_EQ(shapes[4].ToString(), "<>");
  EXPECT_EQ(num_classes, -1);
  EXPECT_EQ(ds->GetBatchSize(), 1);
  EXPECT_EQ(ds->GetRepeatCount(), 1);

  EXPECT_EQ(ds->GetDatasetSize(), 3);
  EXPECT_EQ(ToDETypes(ds->GetOutputTypes()), types);
  EXPECT_EQ(ToTensorShapeVec(ds->GetOutputShapes()), shapes);
  EXPECT_EQ(ds->GetNumClasses(), -1);

  EXPECT_EQ(ds->GetColumnNames(), column_names);
  EXPECT_EQ(ds->GetDatasetSize(), 3);
  EXPECT_EQ(ToDETypes(ds->GetOutputTypes()), types);
  EXPECT_EQ(ToTensorShapeVec(ds->GetOutputShapes()), shapes);
  EXPECT_EQ(ds->GetBatchSize(), 1);
  EXPECT_EQ(ds->GetRepeatCount(), 1);
  EXPECT_EQ(ds->GetNumClasses(), -1);
  EXPECT_EQ(ds->GetDatasetSize(), 3);
}

/// Feature: VCTKDataset.
/// Description: test with invalid path.
/// Expectation: unable to read in data.
TEST_F(MindDataTestPipeline, TestVCTKDatasetFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKDatasetFail.";

  // Create a VCTK Dataset
  std::shared_ptr<Dataset> ds = VCTK("", "mic2", ".flac", std::make_shared<RandomSampler>(false, 2));
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid VCTK input
  EXPECT_EQ(iter, nullptr);
}

/// Feature: VCTKDataset.
/// Description: test with invalid mic_id.
/// Expectation: unable to read in data.
TEST_F(MindDataTestPipeline, TestVCTKDatasetWithInvalidMicidFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKDatasetWithInvalidMicidFail.";

  // Create a VCTK Dataset
  std::string folder_path = datasets_root_path_ + "/testVCTKData";
  std::shared_ptr<Dataset> ds = VCTK(folder_path, "validation", ".flac");
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid VCTK input, validation is not a valid usage
  EXPECT_EQ(iter, nullptr);
}

/// Feature: VCTKDataset.
/// Description: test with invalid extensions.
/// Expectation: unable to read in data.
TEST_F(MindDataTestPipeline, TestVCTKDatasetWithInvalidExtensionsFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKDatasetWithInvalidExtensionsFail.";

  // Create a VCTK Dataset
  std::string folder_path = datasets_root_path_ + "/testVCTKData";
  std::shared_ptr<Dataset> ds = VCTK(folder_path, "mic2", ".FLAC");
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid VCTK input, ".FLAC" is not a valid usage
  EXPECT_EQ(iter, nullptr);
}

/// Feature: VCTKDataset.
/// Description: test with null sampler.
/// Expectation: unable to read in data.
TEST_F(MindDataTestPipeline, TestVCTKDatasetWithNullSamplerFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestVCTKDatasetWithNullSamplerFail.";

  // Create a VCTK Dataset
  std::string folder_path = datasets_root_path_ + "/testVCTKData";
  std::shared_ptr<Dataset> ds = VCTK(folder_path, "mic2", ".flac", nullptr);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid VCTK input, sampler cannot be nullptr
  EXPECT_EQ(iter, nullptr);
}
