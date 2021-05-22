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
#include "common/common.h"
#include "minddata/dataset/include/datasets.h"
#include "minddata/dataset/core/tensor.h"

using namespace mindspore::dataset;
using mindspore::dataset::DataType;
using mindspore::dataset::Tensor;
using mindspore::dataset::TensorShape;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestPipeline, TestKITTIGetters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKITTIGetters.";

  // Create a KITTI Dataset
  std::string folder_path = datasets_root_path_ + "/testKITTI/kitti";

  std::shared_ptr<Dataset> ds = KITTI(folder_path, "train", false, std::make_shared<SequentialSampler>(0, 6));
  EXPECT_NE(ds, nullptr);

  ds = ds->Batch(2);
  ds = ds->Repeat(2);

  EXPECT_EQ(ds->GetDatasetSize(), 6);
  std::vector<std::string> column_names = {"image", "label",      "truncated", "occluded",  "alpha",
                                           "bbox",  "dimensions", "location",  "rotation_y"};
  EXPECT_EQ(ds->GetColumnNames(), column_names);
}

TEST_F(MindDataTestPipeline, TestKITTIWithNullSamplerError3) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKITTIWithNullSamplerError3.";

  // Create a KITTI Dataset
  std::string folder_path = datasets_root_path_ + "/testKITTI/kitti";
  std::shared_ptr<Dataset> ds = KITTI(folder_path, "train", false, nullptr);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  // Expect failure: invalid KITTI input, sampler cannot be nullptr
  EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestKITTI) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestKITTIDetection.";

  // Create a KITTI Dataset
  std::string folder_path = datasets_root_path_ + "/testKITTI/kitti";
  std::shared_ptr<Dataset> ds = KITTI(folder_path, "train", false, std::make_shared<SequentialSampler>(0, 4));
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  // Check if KITTI() read correct images/labels
  std::string expect_file[] = {"000000", "000003", "000025", "000051"};
  uint32_t expect_num[] = {4, 0, 0, 1};

  std::shared_ptr<Tensor> de_expect_label;
  ASSERT_OK(Tensor::CreateFromMemory(TensorShape({1, 1}), DataType(DataType::DE_UINT32), nullptr, &de_expect_label));

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    auto label = row["label"];
    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
    MS_LOG(INFO) << "Tensor label shape: " << label.Shape();

    mindspore::MSTensor expect_image =
      ReadFileToTensor(folder_path + "/data_object_image_2/training/image_2/" + expect_file[i] + ".png");
    EXPECT_MSTENSOR_EQ(image, expect_image);

    ASSERT_OK(de_expect_label->SetItemAt({0, 0}, expect_num[i]));
    mindspore::MSTensor expect_label =
      mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(de_expect_label));
    EXPECT_MSTENSOR_EQ(label, expect_label);

    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  EXPECT_EQ(i, 4);

  // Manually terminate the pipeline
  iter->Stop();
}