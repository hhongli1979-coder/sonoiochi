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
using mindspore::dataset::DataType;
using mindspore::dataset::Tensor;
using mindspore::dataset::TensorShape;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

/// Feature: HMDB51TestDataset.
/// Description: test basic usage of HMDB51TestDataset.
/// Expectation: get correct data.
TEST_F(MindDataTestPipeline, TestHMDB51Dataset) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51Dataset.";

  // create a HMDB51 test dataset
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";
  std::shared_ptr<Dataset> ds = HMDB51(videos_path, splits_path, 3);

  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  // Read dataset.
  EXPECT_NE(row.find("video"), row.end());
  EXPECT_NE(row.find("audio"), row.end());
  EXPECT_NE(row.find("label"), row.end());

  int64_t data_size = ds->GetDatasetSize();
  // Test iteration.
  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row["video"];
    MS_LOG(INFO) << "Tensor video shape: " << image.Shape();
    auto audio = row["audio"];
    MS_LOG(INFO) << "Tensor audio shape: " << audio.Shape();
    auto label = row["label"];
    MS_LOG(INFO) << "Tensor label shape: " << label.Shape();
    ASSERT_OK(iter->GetNextRow(&row));
  }
  // Count the size.
  EXPECT_EQ(data_size, i);

  iter->Stop();
}

/// Feature: TestHMDB51DatasetFold.
/// Description: test fold of HMDB51TestDataset.
/// Expectation: get correct data.
TEST_F(MindDataTestPipeline, TestHMDB51DatasetFold) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51DatasetFold.";

  // Create a HMDB51 test dataset.
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";
  std::shared_ptr<Dataset> fold1 = HMDB51(videos_path, splits_path, 3, 1, 0, 1, "test");
  std::shared_ptr<Dataset> fold2 = HMDB51(videos_path, splits_path, 3, 1, 0, 2, "test");
  std::shared_ptr<Dataset> fold3 = HMDB51(videos_path, splits_path, 3, 1, 0, 3, "test");
  EXPECT_NE(fold1, nullptr);
  EXPECT_NE(fold2, nullptr);
  EXPECT_NE(fold3, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter1 = fold1->CreateIterator();
  std::shared_ptr<Iterator> iter2 = fold2->CreateIterator();
  std::shared_ptr<Iterator> iter3 = fold3->CreateIterator();

  EXPECT_NE(iter1, nullptr);
  EXPECT_NE(iter2, nullptr);
  EXPECT_NE(iter3, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  // Test iteration.
  ASSERT_OK(iter1->GetNextRow(&row));
  uint64_t data_size1 = 0;
  while (row.size() != 0) {
    data_size1++;
    ASSERT_OK(iter1->GetNextRow(&row));
  }
  // Test iteration.
  ASSERT_OK(iter2->GetNextRow(&row));
  uint64_t data_size2 = 0;
  while (row.size() != 0) {
    data_size2++;
    ASSERT_OK(iter2->GetNextRow(&row));
  }
  // Test iteration.
  uint64_t data_size3 = 0;
  ASSERT_OK(iter3->GetNextRow(&row));
  while (row.size() != 0) {
    data_size3++;
    ASSERT_OK(iter3->GetNextRow(&row));
  }

  EXPECT_NE(data_size1, data_size2);
  EXPECT_NE(data_size2, data_size3);
  iter1->Stop();
  iter2->Stop();
  iter3->Stop();
}

/// Feature: TestHMDB51DatasetWithPipeline.
/// Description: test usage of HMDB51TestDataset with pipeline.
/// Expectation: get correct data.
TEST_F(MindDataTestPipeline, TestHMDB51DatasetWithPipeline) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51DatasetWithPipeline.";

  // Create two HMDB51 Dataset.
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";
  std::shared_ptr<Dataset> ds1 = HMDB51(videos_path, splits_path, 3, 1, 0, 1, "train");
  std::shared_ptr<Dataset> ds2 = HMDB51(videos_path, splits_path, 2, 2, 0, 1, "train");
  EXPECT_NE(ds1, nullptr);
  EXPECT_NE(ds2, nullptr);

  // Create two Repeat operation on ds.
  int32_t repeat_num = 1;
  ds1 = ds1->Repeat(repeat_num);
  EXPECT_NE(ds1, nullptr);
  repeat_num = 1;
  ds2 = ds2->Repeat(repeat_num);
  EXPECT_NE(ds2, nullptr);

  // Create two Project operation on ds.
  std::vector<std::string> column_project = {"video", "audio", "label"};
  ds1 = ds1->Project(column_project);
  EXPECT_NE(ds1, nullptr);
  ds2 = ds2->Project(column_project);
  EXPECT_NE(ds2, nullptr);

  // Create a Concat operation on the ds.
  ds1 = ds1->Concat({ds2});
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset.
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds1->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row.
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  EXPECT_NE(row.find("video"), row.end());
  EXPECT_NE(row.find("audio"), row.end());
  EXPECT_NE(row.find("label"), row.end());

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row["video"];
    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, ds1->GetDatasetSize());
  // Manually terminate the pipeline.
  iter->Stop();
}

/// Feature: TestHMDB51GetDatasetSize.
/// Description: test HMDB51TestDataset GetDatasetSize.
/// Expectation: get correct data.
TEST_F(MindDataTestPipeline, TestHMDB51GetDatasetSize) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51GetDatasetSize.";

  // Create a HMDB51 test dataset.
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";
  std::shared_ptr<Dataset> ds = HMDB51(videos_path, splits_path, 10);
  EXPECT_NE(ds, nullptr);

  // Size depends on videoclips, expect non-zero value.
  EXPECT_NE(ds->GetDatasetSize(), 0);
}

/// Feature: TestHMDB51FramePerClips.
/// Description: test HMDB51TestDataset different frame_per_clip.
/// Expectation: get correct data.
TEST_F(MindDataTestPipeline, TestHMDB51FramePerClips) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51FramePerClips.";

  int32_t FRAME_PER_CLIP1 = 5;
  int32_t FRAME_PER_CLIP2 = 10;
  // Create a HMDB51 test dataset.
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";
  std::shared_ptr<Dataset> ds1 = HMDB51(videos_path, splits_path, FRAME_PER_CLIP1);
  EXPECT_NE(ds1, nullptr);

  std::vector<TensorShape> shapes1 = ToTensorShapeVec(ds1->GetOutputShapes());
  EXPECT_EQ(shapes1.size(), 3);
  EXPECT_NE(shapes1[0].ToString().find("<" + std::to_string(FRAME_PER_CLIP1)), std::string::npos);

  std::shared_ptr<Dataset> ds2 = HMDB51(videos_path, splits_path, FRAME_PER_CLIP2);
  EXPECT_NE(ds2, nullptr);

  std::vector<TensorShape> shapes2 = ToTensorShapeVec(ds2->GetOutputShapes());
  EXPECT_EQ(shapes2.size(), 3);
  EXPECT_NE(shapes2[0].ToString().find("<" + std::to_string(FRAME_PER_CLIP2)), std::string::npos);
}

/// Feature: TestHMDB51Getters.
/// Description: test HMDB51TestDataset getter.
/// Expectation: get correct data.
TEST_F(MindDataTestPipeline, TestHMDB51Getters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51Getters.";
  int32_t FRAME_PER_CLIPS = 10;

  // Create a HMDB51 test dataset.
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";
  std::shared_ptr<Dataset> ds = HMDB51(videos_path, splits_path, FRAME_PER_CLIPS);
  EXPECT_NE(ds, nullptr);

  EXPECT_NE(ds->GetDatasetSize(), 0);
  std::vector<DataType> types = ToDETypes(ds->GetOutputTypes());
  std::vector<TensorShape> shapes = ToTensorShapeVec(ds->GetOutputShapes());
  std::vector<std::string> column_names = {"video", "audio", "label"};
  int64_t num_classes = ds->GetNumClasses();

  MS_LOG(INFO) << "[TestHMDB51Getters] num_classes: " << num_classes << std::endl;
  MS_LOG(INFO) << "[TestHMDB51Getters] shapes[0].ToString(): " << shapes[0].ToString() << std::endl;
  MS_LOG(INFO) << "[TestHMDB51Getters] shapes[1].ToString(): " << shapes[1].ToString() << std::endl;
  MS_LOG(INFO) << "[TestHMDB51Getters] shapes[2].ToString(): " << shapes[2].ToString() << std::endl;

  EXPECT_EQ(types.size(), 3);
  EXPECT_EQ(types[0].ToString(), "uint8");
  EXPECT_EQ(types[1].ToString(), "float32");
  EXPECT_EQ(types[2].ToString(), "uint32");
  EXPECT_EQ(shapes.size(), 3);
  // Check data shape.
  EXPECT_NE(shapes[0].ToString(), "<>");
  EXPECT_NE(shapes[1].ToString(), "<>");
  EXPECT_EQ(shapes[2].ToString(), "<>");
  EXPECT_EQ(num_classes, -1);
  EXPECT_EQ(ds->GetBatchSize(), 1);
  EXPECT_EQ(ds->GetRepeatCount(), 1);
  EXPECT_EQ(ds->GetColumnNames(), column_names);
  EXPECT_EQ(ds->GetNumClasses(), -1);
}

/// Feature: TestHMDB51DatasetWithInvalidUsageFail.
/// Description: Test invalid file path for HMDB51Dataset.
/// Expectation: correctly handle exceptions.
TEST_F(MindDataTestPipeline, TestHMDB51DatasetWithInvalidUsageFail) {
  int32_t FRAME_PER_CLIPS = 10;
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51DatasetWithInvalidUsageFail.";

  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";

  // Create a HMDB51 test dataset with invalid videos path.
  std::shared_ptr<Dataset> ds1 = HMDB51("", splits_path, FRAME_PER_CLIPS);
  EXPECT_NE(ds1, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid HMDB51 input, validation is not a valid usage.
  EXPECT_EQ(iter1, nullptr);

  // Create a HMDB51 test dataset with invalid splits path.
  std::shared_ptr<Dataset> ds2 = HMDB51(videos_path, "", FRAME_PER_CLIPS);
  EXPECT_NE(ds2, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter2 = ds2->CreateIterator();
  // Expect failure: invalid HMDB51 input, validation is not a valid usage.
  EXPECT_EQ(iter2, nullptr);

  // Create a HMDB51 test dataset with both invalid path.
  std::shared_ptr<Dataset> ds3 = HMDB51("", "", FRAME_PER_CLIPS);
  EXPECT_NE(ds3, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter3 = ds3->CreateIterator();
  // Expect failure: invalid HMDB51 input, validation is not a valid usage.
  EXPECT_EQ(iter3, nullptr);
}

/// Feature: TestHMDB51DatasetWithNullSamplerFail.
/// Description: Test null sampler for HMDB51Dataset.
/// Expectation: correctly handle exceptions.
TEST_F(MindDataTestPipeline, TestHMDB51DatasetWithNullSamplerFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51DatasetWithNullSamplerFail.";

  // create a HMDB51 test dataset
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";
  std::shared_ptr<Dataset> ds = HMDB51(videos_path, splits_path, 10, 1, 0, 1, "train", nullptr, nullptr);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid HMDB51 input, sampler cannot be nullptr.
  EXPECT_EQ(iter, nullptr);
}

/// Feature: TestHMDB51DatasetWithWrongSamplerFail.
/// Description: Test wrong sampler for HMDB51Dataset.
/// Expectation: correctly handle exceptions.
TEST_F(MindDataTestPipeline, TestHMDB51DatasetWithWrongSamplerFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51DatasetWithWrongSamplerFail.";

  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";

  // Create a HMDB51 dataset.
  std::shared_ptr<Dataset> ds =
    HMDB51(videos_path, splits_path, 10, 1, 0, 1, "train", std::make_shared<RandomSampler>(false, -10), nullptr);
  EXPECT_NE(ds, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid HMDB51 input, sampler is not constructed correctly.
  EXPECT_EQ(iter, nullptr);
}

/// Feature: TestHMDB51DatasetFail.
/// Description: Test error cases for HMDB51Dataset.
/// Expectation: correctly handle exceptions.
TEST_F(MindDataTestPipeline, TestHMDB51DatasetFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestHMDB51DatasetFail.";

  // Create a HMDB51 test dataset.
  std::string videos_path = datasets_root_path_ + "/testHMDB51Data/videos";
  std::string splits_path = datasets_root_path_ + "/testHMDB51Data/splits";

  // Test frames_per_clip < 0.
  std::shared_ptr<Dataset> ds1 = HMDB51(videos_path, splits_path, -1);
  EXPECT_NE(ds1, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid HMDB51 input.
  EXPECT_EQ(iter1, nullptr);

  // Test step_betwee_clips <= 0.
  std::shared_ptr<Dataset> ds2 = HMDB51(videos_path, splits_path, 0, 0);
  EXPECT_NE(ds2, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter2 = ds2->CreateIterator();
  // Expect failure: invalid HMDB51 input.
  EXPECT_EQ(iter2, nullptr);

  // Test frame_rate < 0.
  std::shared_ptr<Dataset> ds3 = HMDB51(videos_path, splits_path, 0, 1, -1);
  EXPECT_NE(ds3, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter3 = ds3->CreateIterator();
  // Expect failure: invalid HMDB51 input.
  EXPECT_EQ(iter3, nullptr);

  // Test fold not an element in {1,2,3}.
  std::shared_ptr<Dataset> ds4 = HMDB51(videos_path, splits_path, 0, 1, 0, 4);
  EXPECT_NE(ds4, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter4 = ds4->CreateIterator();
  // Expect failure: invalid HMDB51 input.
  EXPECT_EQ(iter4, nullptr);

  // Test usage not in {"train", "test", "all"}.
  std::shared_ptr<Dataset> ds5 = HMDB51(videos_path, splits_path, 1, 0, 0, 2, "any");
  EXPECT_NE(ds5, nullptr);
  // Create an iterator over the result of the above dataset.
  std::shared_ptr<Iterator> iter5 = ds5->CreateIterator();
  // Expect failure: invalid HMDB51 input.
  EXPECT_EQ(iter5, nullptr);
}
