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
#include "minddata/dataset/include/vision.h"

using namespace mindspore::dataset;
using mindspore::dataset::DataType;
using mindspore::dataset::Tensor;
using mindspore::dataset::TensorShape;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestPipeline, Level0_TestLFWWithNormalPath001) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithNormalPath.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path);
  // EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 13233);

  // Manually terminate the pipeline
  iter->Stop();
}

// 3.1.4 数据集加载算子 pipeline异常功能验证
TEST_F(MindDataTestPipeline, Level2_TestLFWHasNoPic002) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWHasNoPic.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/data";

  std::shared_ptr<Dataset> ds = LFW(folder_path);
  //  EXPECT_NE(ds, nullptr);

  std::vector<std::string> columns = {};
  std::shared_ptr<Iterator> iter = ds->CreateIterator(columns);
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);
  EXPECT_EQ(row.size(), 0);
}

// 3.1.2 参数完备性验证（003-005）
TEST_F(MindDataTestPipeline, Level0_TestLFWWithAllNormalPara003) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithAllNormalPara.";
  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true, std::make_shared<RandomSampler>(false, 5));
  //  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);
  // EXPECT_EQ(iter->NumNodes(), 0);//why doesn't iter has NumNodes() func.

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    iter->GetNextRow(&row);
    i++;
  }
  EXPECT_EQ(i, 5);
  // Manually terminate the pipeline
  iter->Stop();
}

TEST_F(MindDataTestPipeline, Level2_TestLFWWithNullPath004) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithNullPath.";

  // Create an LFW Dataset
  std::shared_ptr<Dataset> ds = LFW("");
  // EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, Level2_TestLFWWithNullSampler005) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithNullSampler.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true, nullptr);
  // EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}

// 3.1.2 参数异常验证（006-008）
TEST_F(MindDataTestPipeline, Level2_TestLFWWithNullPath006) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithNullPath.";

  // Create an LFW Dataset
  std::shared_ptr<Dataset> ds = LFW("");
  // EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, Level2_TestLFWWithNoExistPath007) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithNoExistPath.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/data22";

  std::shared_ptr<Dataset> ds = LFW(folder_path);
  // EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}

// 3.1.2 参数正常验证（009-022）

TEST_F(MindDataTestPipeline, Level0_TestLFWWithNormalPath008) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithNormalPath.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path);
  // EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 13233);

  // Manually terminate the pipeline
  iter->Stop();
}

TEST_F(MindDataTestPipeline, Level0_TestLFWWithDecodeTrue009) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithDecodeTrue.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true);
  // EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    EXPECT_EQ(image.Shape().size(), 3);
    iter->GetNextRow(&row);
    i++;
  }
  EXPECT_EQ(i, 13233);
  // Manually terminate the pipeline
  iter->Stop();
}

TEST_F(MindDataTestPipeline, Level0_TestLFWWithDecodeFalse010) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithDecodeFalse.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, false);
  // EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    EXPECT_EQ(image.Shape().size(), 1);
    iter->GetNextRow(&row);
    i++;
  }
  EXPECT_EQ(i, 13233);
  // Manually terminate the pipeline
  iter->Stop();
}

TEST_F(MindDataTestPipeline, Level0_TestLFWWithRandomSampler011) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWWithRandomSampler.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true, std::make_shared<RandomSampler>(false, 10));
  //  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    iter->GetNextRow(&row);
    i++;
  }
  EXPECT_EQ(i, 10);
  // Manually terminate the pipeline
  iter->Stop();
}

// 3.1.3 功能用例-数据集加载算子
// 数据集加载算子basic_ops (013-023)
// Test-Skip
TEST_F(MindDataTestPipeline, Level0_TestSkip012) {
  MS_LOG(INFO) << "Basic function test.";

  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true, std::make_shared<RandomSampler>(false, 10));
  EXPECT_NE(ds, nullptr);
  int32_t count = 3;
  ds = ds->Skip(count);
  EXPECT_NE(ds, nullptr);

  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);
  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row["image"];
    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
    iter->GetNextRow(&row);
  }
  MS_LOG(INFO) << "Number of rows: " << i;

  // Expect 10-3=7 rows
  EXPECT_EQ(i, 7);

  iter->Stop();
}

// Test-Batch
TEST_F(MindDataTestPipeline, Level0_TestBatchNormalWith013) {
  MS_LOG(INFO) << "Doing DataSetOpBatchTest-TestBatchNormalWith3.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, false, std::make_shared<RandomSampler>(false, 8));
  // EXPECT_NE(ds, nullptr);

  int32_t batch_size = 3;
  ds = ds->Batch(batch_size);
  // EXPECT_NE(ds, nullptr);
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    auto label = row["label"];
    // std::cout << "Tensor image shape: " << image.Shape() <<"\n Tensor label:" << *label;
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 3);

  // Manually terminate the pipeline
  iter->Stop();
}

// Test-Project
TEST_F(MindDataTestPipeline, Level0_TestProjectNorma014) {
  MS_LOG(INFO) << "Doing DataSetOpProjectTest-TestProjectNormal.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, false, std::make_shared<RandomSampler>(false, 5));
  // EXPECT_NE(ds, nullptr);

  ds = ds->Project({"label", "image"});
  // EXPECT_NE(ds, nullptr);
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    auto label = row["label"];
    // std::cout << "Tensor image shape: " << image.Shape() <<"\n Tensor label:" << label.Shape();
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 5);

  // Manually terminate the pipeline
  iter->Stop();
}

// Test-Shuffle
TEST_F(MindDataTestPipeline, Level0_TestShuffle015) {
  MS_LOG(INFO) << "Test shuffle basic,shuffle equals datasets value";

  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw/";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true, std::make_shared<RandomSampler>(false, 10));
  EXPECT_NE(ds, nullptr);

  int32_t shuffle_size = 10;
  ds = ds->Shuffle(shuffle_size);
  EXPECT_NE(ds, nullptr);

  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row["image"];
    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
    iter->GetNextRow(&row);
  }

  EXPECT_EQ(i, 10);
  iter->Stop();
}

// Test-Rename
TEST_F(MindDataTestPipeline, Level0_TestRenameNorma016) {
  MS_LOG(INFO) << "Doing DataSetOpRenameTest-TestRenameNormal1.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, false, std::make_shared<RandomSampler>(false, 6));
  // EXPECT_NE(ds, nullptr);

  ds = ds->Rename({"label", "image"}, {"label2", "image2"});
  // EXPECT_NE(ds, nullptr);
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    EXPECT_EQ(row.find("label"), row.end());
    EXPECT_EQ(row.find("image"), row.end());
    EXPECT_NE(row.find("label2"), row.end());
    EXPECT_NE(row.find("image2"), row.end());
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 6);

  // Manually terminate the pipeline
  iter->Stop();
}

// Test-Concat
TEST_F(MindDataTestPipeline, Level0_TestConcatNorma017) {
  MS_LOG(INFO) << "Doing DataSetOpConcatTest-TestConcatNormal1.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds1 = LFW(folder_path, false, std::make_shared<RandomSampler>(false, 6));
  // EXPECT_NE(ds1, nullptr);

  std::shared_ptr<Dataset> ds2 = LFW(folder_path, false, std::make_shared<RandomSampler>(false, 6));
  // EXPECT_NE(ds2, nullptr);

  ds1 = ds1->Concat({ds2});
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds1->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    // std::cout << "Tensor image shape: " << image.Shape();
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 12);

  // Manually terminate the pipeline
  iter->Stop();
}

// Test-TestMap
TEST_F(MindDataTestPipeline, Level0_TestMap018) {
  MS_LOG(INFO) << "Basic function test";

  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw/";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true, std::make_shared<RandomSampler>(false, 10));
  EXPECT_NE(ds, nullptr);

  std::shared_ptr<Iterator> iter1 = ds->CreateIterator();
  EXPECT_NE(iter1, nullptr);

  std::unordered_map<std::string, mindspore::MSTensor> row1;
  iter1->GetNextRow(&row1);

  auto random_vertical_flip_op = vision::RandomVerticalFlip(0.5);

  auto random_horizontal_flip_op = vision::RandomHorizontalFlip(0.5);

  std::vector<std::string> input_columns = {"image"};
  std::vector<std::string> output_columns = {"image"};
  std::vector<std::string> project_columns = {"label", "image"};
  ds = ds->Map({random_vertical_flip_op, random_horizontal_flip_op}, input_columns, output_columns, project_columns);
  EXPECT_NE(ds, nullptr);

  std::shared_ptr<Iterator> iter2 = ds->CreateIterator();
  EXPECT_NE(iter2, nullptr);

  std::unordered_map<std::string, mindspore::MSTensor> row2;
  iter2->GetNextRow(&row2);

  uint64_t i = 0;
  while (row1.size() != 0 && row2.size() != 0) {
    i++;
    iter1->GetNextRow(&row1);
    iter2->GetNextRow(&row2);
  }

  EXPECT_EQ(i, 10);
  iter1->Stop();
  iter2->Stop();
}

// Test-Repeat
TEST_F(MindDataTestPipeline, Level0_TestRepeatNormalWith019) {
  MS_LOG(INFO) << "Doing DataSetOpRepeatTest-TestRepeatNormalWith10.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, false, std::make_shared<RandomSampler>(false, 5));
  // EXPECT_NE(ds, nullptr);

  int32_t repeat_num = 10;
  ds = ds->Repeat(repeat_num);
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    auto label = row["label"];
    // std::cout << "Tensor image shape: " << image.Shape() <<"\n Tensor label:" << *label;
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 50);

  // Manually terminate the pipeline
  iter->Stop();
}

// Test-GetBatchSize
TEST_F(MindDataTestPipeline, Level0_TestLFWGetBatchSize020) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestLFWGetBatchSize.";

  // Create a Cifar10 Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path);
  EXPECT_EQ(ds->GetBatchSize(), 1);
  ds = ds->Batch(10);
  EXPECT_NE(ds, nullptr);
  EXPECT_EQ(ds->GetBatchSize(), 10);
}

// Test-Take
TEST_F(MindDataTestPipeline, Level0_TestTakeNormal1021) {
  MS_LOG(INFO) << "Doing DataSetOpTakeTest-TestTakeNormal1.";

  // Create a LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw";
  std::shared_ptr<Dataset> ds = LFW(folder_path, false, std::make_shared<RandomSampler>(false, 6));
  // EXPECT_NE(ds, nullptr);

  int32_t count = 5;
  ds = ds->Take(count);
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["image"];
    // std::cout << "Tensor image shape: " << image.Shape() <<"\n Tensor label:" << *label;
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 5);

  // Manually terminate the pipeline
  iter->Stop();
}

// Test-Zip
TEST_F(MindDataTestPipeline, Level0_Testzip022) {
  MS_LOG(INFO) << "Datasets is a single column. The datasets are the same but the column names are different.";

  // Create an LFW Dataset
  std::string folder_path = datasets_root_path_ + "/testLFWDataset/lfw/";
  std::shared_ptr<Dataset> ds = LFW(folder_path, true, std::make_shared<RandomSampler>(false, 10));
  EXPECT_NE(ds, nullptr);

  std::shared_ptr<Dataset> ds1 = LFW(folder_path, true, std::make_shared<RandomSampler>(false, 10));
  EXPECT_NE(ds1, nullptr);
  ds1 = ds1->Rename({"image", "label"}, {"col1", "col2"});
  EXPECT_NE(ds1, nullptr);

  // Create a Zip operation on the datasets
  ds = ds->Zip({ds1});
  EXPECT_NE(ds, nullptr);

  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  // Check zipped column names
  EXPECT_EQ(row.size(), 4);
  EXPECT_NE(row.find("image"), row.end());
  EXPECT_NE(row.find("label"), row.end());
  EXPECT_NE(row.find("col1"), row.end());
  EXPECT_NE(row.find("col2"), row.end());

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row["image"];
    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
    iter->GetNextRow(&row);
  }

  EXPECT_EQ(i, 10);
  iter->Stop();
}
