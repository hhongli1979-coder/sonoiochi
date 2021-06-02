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
#include "minddata/dataset/include/dataset/datasets.h"

using namespace mindspore::dataset;
using mindspore::dataset::DataType;
using mindspore::dataset::Tensor;
using mindspore::dataset::TensorShape;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestPipeline, TestUSPSTrainDataset) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSTrainDataset.";

// Create a USPS Train Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "train", std::make_shared<RandomSampler>(false, 5));
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("image"), row.end());
EXPECT_NE(row.find("label"), row.end());

uint64_t i = 0;
while (row.size() != 0) {
i++;
auto image = row["image"];
MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
ASSERT_OK(iter->GetNextRow(&row));
}

EXPECT_EQ(i, 5);

// Manually terminate the pipeline
iter->Stop();
}

TEST_F(MindDataTestPipeline, TestUSPSTestDataset) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSTestDataset.";

// Create a USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "test", std::make_shared<RandomSampler>(false, 2));
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("image"), row.end());
EXPECT_NE(row.find("label"), row.end());

uint64_t i = 0;
while (row.size() != 0) {
i++;
auto image = row["image"];
MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
ASSERT_OK(iter->GetNextRow(&row));
}

EXPECT_EQ(i, 2);

// Manually terminate the pipeline
iter->Stop();
}

TEST_F(MindDataTestPipeline, TestUSPSAllDataset) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSAllDataset.";

// Create a USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "all", std::make_shared<RandomSampler>(false, 10));
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("image"), row.end());
EXPECT_NE(row.find("label"), row.end());

uint64_t i = 0;
while (row.size() != 0) {
i++;
auto image = row["image"];
MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
ASSERT_OK(iter->GetNextRow(&row));
}

EXPECT_EQ(i, 10);

// Manually terminate the pipeline
iter->Stop();
}

TEST_F(MindDataTestPipeline, TestUSPSTrainDatasetWithPipeline) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSTrainDatasetWithPipeline.";

// Create two USPS Train Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds1 = USPS(folder_path, "train", std::make_shared<RandomSampler>(false, 5));
std::shared_ptr<Dataset> ds2 = USPS(folder_path, "train", std::make_shared<RandomSampler>(false, 5));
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
std::vector<std::string> column_project = {"image", "label"};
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

EXPECT_NE(row.find("image"), row.end());
EXPECT_NE(row.find("label"), row.end());

uint64_t i = 0;
while (row.size() != 0) {
i++;
auto image = row["image"];
MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
ASSERT_OK(iter->GetNextRow(&row));
}

EXPECT_EQ(i, 10);

// Manually terminate the pipeline
iter->Stop();
}

TEST_F(MindDataTestPipeline, TestUSPSTestDatasetWithPipeline) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSTestDatasetWithPipeline.";

// Create two USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds1 = USPS(folder_path, "test", std::make_shared<RandomSampler>(false, 2));
std::shared_ptr<Dataset> ds2 = USPS(folder_path, "test", std::make_shared<RandomSampler>(false, 2));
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
std::vector<std::string> column_project = {"image", "label"};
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

EXPECT_NE(row.find("image"), row.end());
EXPECT_NE(row.find("label"), row.end());

uint64_t i = 0;
while (row.size() != 0) {
i++;
auto image = row["image"];
MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
ASSERT_OK(iter->GetNextRow(&row));
}

EXPECT_EQ(i, 4);

// Manually terminate the pipeline
iter->Stop();
}

TEST_F(MindDataTestPipeline, TestUSPSAllDatasetWithPipeline) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSAllDatasetWithPipeline.";

// Create two USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds1 = USPS(folder_path, "all", std::make_shared<RandomSampler>(false, 10));
std::shared_ptr<Dataset> ds2 = USPS(folder_path, "all", std::make_shared<RandomSampler>(false, 10));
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
std::vector<std::string> column_project = {"image", "label"};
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

EXPECT_NE(row.find("image"), row.end());
EXPECT_NE(row.find("label"), row.end());

uint64_t i = 0;
while (row.size() != 0) {
i++;
auto image = row["image"];
MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
ASSERT_OK(iter->GetNextRow(&row));
}

EXPECT_EQ(i, 20);

// Manually terminate the pipeline
iter->Stop();
}

TEST_F(MindDataTestPipeline, TestGetUSPSTrainDatasetSize) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetUSPSTrainDatasetSize.";

// Create a USPS Train Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "train");
EXPECT_NE(ds, nullptr);

EXPECT_EQ(ds->GetDatasetSize(), 10);
}

TEST_F(MindDataTestPipeline, TestGetUSPSTestDatasetSize) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetUSPSTestDatasetSize.";

// Create a USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "test");
EXPECT_NE(ds, nullptr);

EXPECT_EQ(ds->GetDatasetSize(), 3);
}

TEST_F(MindDataTestPipeline, TestGetUSPSAllDatasetSize) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestGetUSPSAllDatasetSize.";

// Create a USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "all");
EXPECT_NE(ds, nullptr);

EXPECT_EQ(ds->GetDatasetSize(), 13);
}

TEST_F(MindDataTestPipeline, TestUSPSTrainDatasetGetters) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSTrainDatasetGetters.";

// Create a USPS Train Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "train");
EXPECT_NE(ds, nullptr);

EXPECT_EQ(ds->GetDatasetSize(), 10);
std::vector<DataType> types = ToDETypes(ds->GetOutputTypes());
std::vector<TensorShape> shapes = ToTensorShapeVec(ds->GetOutputShapes());
std::vector<std::string> column_names = {"image", "label"};
int64_t num_classes = ds->GetNumClasses();
EXPECT_EQ(types.size(), 2);
EXPECT_EQ(types[0].ToString(), "uint8");
EXPECT_EQ(types[1].ToString(), "uint32");
EXPECT_EQ(shapes.size(), 2);
EXPECT_EQ(shapes[0].ToString(), "<16,16,1>");
EXPECT_EQ(shapes[1].ToString(), "<>");
EXPECT_EQ(num_classes, -1);
EXPECT_EQ(ds->GetBatchSize(), 1);
EXPECT_EQ(ds->GetRepeatCount(), 1);

EXPECT_EQ(ds->GetDatasetSize(), 10);
EXPECT_EQ(ToDETypes(ds->GetOutputTypes()), types);
EXPECT_EQ(ToTensorShapeVec(ds->GetOutputShapes()), shapes);
EXPECT_EQ(ds->GetNumClasses(), -1);

EXPECT_EQ(ds->GetColumnNames(), column_names);
EXPECT_EQ(ds->GetDatasetSize(), 10);
EXPECT_EQ(ToDETypes(ds->GetOutputTypes()), types);
EXPECT_EQ(ToTensorShapeVec(ds->GetOutputShapes()), shapes);
EXPECT_EQ(ds->GetBatchSize(), 1);
EXPECT_EQ(ds->GetRepeatCount(), 1);
EXPECT_EQ(ds->GetNumClasses(), -1);
EXPECT_EQ(ds->GetDatasetSize(), 10);
}

TEST_F(MindDataTestPipeline, TestUSPSTestDatasetGetters) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSTestDatasetGetters.";

// Create a USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "test");
EXPECT_NE(ds, nullptr);

EXPECT_EQ(ds->GetDatasetSize(), 3);
std::vector<DataType> types = ToDETypes(ds->GetOutputTypes());
std::vector<TensorShape> shapes = ToTensorShapeVec(ds->GetOutputShapes());
std::vector<std::string> column_names = {"image", "label"};
int64_t num_classes = ds->GetNumClasses();
EXPECT_EQ(types.size(), 2);
EXPECT_EQ(types[0].ToString(), "uint8");
EXPECT_EQ(types[1].ToString(), "uint32");
EXPECT_EQ(shapes.size(), 2);
EXPECT_EQ(shapes[0].ToString(), "<16,16,1>");
EXPECT_EQ(shapes[1].ToString(), "<>");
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

TEST_F(MindDataTestPipeline, TestUSPSAllDatasetGetters) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSAllDatasetGetters.";

// Create a USPS Test Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "all");
EXPECT_NE(ds, nullptr);

EXPECT_EQ(ds->GetDatasetSize(), 13);
std::vector<DataType> types = ToDETypes(ds->GetOutputTypes());
std::vector<TensorShape> shapes = ToTensorShapeVec(ds->GetOutputShapes());
std::vector<std::string> column_names = {"image", "label"};
int64_t num_classes = ds->GetNumClasses();
EXPECT_EQ(types.size(), 2);
EXPECT_EQ(types[0].ToString(), "uint8");
EXPECT_EQ(types[1].ToString(), "uint32");
EXPECT_EQ(shapes.size(), 2);
EXPECT_EQ(shapes[0].ToString(), "<16,16,1>");
EXPECT_EQ(shapes[1].ToString(), "<>");
EXPECT_EQ(num_classes, -1);
EXPECT_EQ(ds->GetBatchSize(), 1);
EXPECT_EQ(ds->GetRepeatCount(), 1);

EXPECT_EQ(ds->GetDatasetSize(), 13);
EXPECT_EQ(ToDETypes(ds->GetOutputTypes()), types);
EXPECT_EQ(ToTensorShapeVec(ds->GetOutputShapes()), shapes);
EXPECT_EQ(ds->GetNumClasses(), -1);

EXPECT_EQ(ds->GetColumnNames(), column_names);
EXPECT_EQ(ds->GetDatasetSize(), 13);
EXPECT_EQ(ToDETypes(ds->GetOutputTypes()), types);
EXPECT_EQ(ToTensorShapeVec(ds->GetOutputShapes()), shapes);
EXPECT_EQ(ds->GetBatchSize(), 1);
EXPECT_EQ(ds->GetRepeatCount(), 1);
EXPECT_EQ(ds->GetNumClasses(), -1);
EXPECT_EQ(ds->GetDatasetSize(), 13);
}

TEST_F(MindDataTestPipeline, TestUSPSDatasetFail) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSDatasetFail.";

// Create a USPS Dataset
std::shared_ptr<Dataset> ds = USPS("", "train", std::make_shared<RandomSampler>(false, 5));
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: invalid USPS input
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestUSPSDatasetWithInvalidUsageFail) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSDatasetWithInvalidUsageFail.";

// Create a USPS Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "validation");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: invalid USPS input, validation is not a valid usage
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestUSPSDatasetWithNullSamplerFail) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestUSPSDatasetWithNullSamplerFail.";

// Create a USPS Dataset
std::string folder_path = datasets_root_path_ + "/testUSPSDataset/";
std::shared_ptr<Dataset> ds = USPS(folder_path, "train", nullptr);
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: invalid USPS input, sampler cannot be nullptr
EXPECT_EQ(iter, nullptr);
}
