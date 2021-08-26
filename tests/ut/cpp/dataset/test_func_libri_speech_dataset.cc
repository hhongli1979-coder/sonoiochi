#include "common/common.h"
#include "include/dataset/datasets.h"
#include "include/dataset/vision.h"


using namespace mindspore::dataset;
using mindspore::dataset::Tensor;
using mindspore::dataset::TensorShape;

class DataSetLibriSpeechTest : public UT::DatasetOpTesting {
 protected:
};
// 3.1.4 数据集加载算子 pipeline正常功能验证
TEST_F(DataSetLibriSpeechTest, Level0_TestLibriSpeechWithNormalPath001) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithNormalPath.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path);
  //EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  std::string_view label_idx;
  uint64_t i = 0;
  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);
  while (row.size() != 0) {
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 8);

  // Manually terminate the pipeline
  iter->Stop();
}

// 3.1.4 数据集加载算子 pipeline异常功能验证
TEST_F(DataSetLibriSpeechTest, Level2_TestLibriSpeechHasNoPic002) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechHasNoPic.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data2/";

  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path);
  //  EXPECT_NE(ds, nullptr);

  std::vector<std::string> columns = {};
  std::shared_ptr<Iterator> iter = ds->CreateIterator(columns);
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);
  EXPECT_EQ(row.size(), 0);
}

// 3.1.2 参数完备性验证（003-006）
TEST_F(DataSetLibriSpeechTest, Level0_TestLibriSpeechWithAllNormalPara003) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithAllNormalPara.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", std::make_shared<RandomSampler>(false, 5));
  //  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);
  //EXPECT_EQ(iter->NumNodes(), 0);//why doesn't iter has NumNodes() func.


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

TEST_F(DataSetLibriSpeechTest, Level2_TestLibriSpeechWithNullPath004) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithNullPath.";

  // Create an LibriSpeech Dataset
  std::shared_ptr<Dataset> ds = LibriSpeech("");
  //EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}

TEST_F(DataSetLibriSpeechTest, Level2_TestLibriSpeechWithNullSampler005) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithNullSampler.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", nullptr);
  //EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}


TEST_F(DataSetLibriSpeechTest, Level2_TestLibriSpeechWithNullUsage006) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithNoUsageError.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";

  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "", std::make_shared<RandomSampler>());

  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}


// 3.1.2 参数异常验证（007-012）
TEST_F(DataSetLibriSpeechTest, Level2_TestLibriSpeechWithNullPath007) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithNullPath.";

  // Create an LibriSpeech Dataset
  std::shared_ptr<Dataset> ds = LibriSpeech("");
  //EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}

TEST_F(DataSetLibriSpeechTest, Level2_TestLibriSpeechWithNoExistPath008) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithNoExistPath.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data111/";

  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path);
  //EXPECT_EQ(ds, nullptr);
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_EQ(iter, nullptr);
}

// 3.1.2 参数正常验证（013-024）

TEST_F(DataSetLibriSpeechTest, Level0_TestLibriSpeechWithNormalPath009) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithNormalPath.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path);
  //EXPECT_NE(ds, nullptr);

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

  EXPECT_EQ(i, 8);

  // Manually terminate the pipeline
  iter->Stop();
}

TEST_F(DataSetLibriSpeechTest, Level0_TestLibriSpeechWithUsage010) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithUsage.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean");
  //EXPECT_NE(ds, nullptr);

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
  EXPECT_EQ(i, 8);
  // Manually terminate the pipeline
  iter->Stop();
}


TEST_F(DataSetLibriSpeechTest, Level0_TestLibriSpeechWithRandomSampler011) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithRandomSampler.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", std::make_shared<RandomSampler>(false, 5));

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
  EXPECT_EQ(i, 5);
  // Manually terminate the pipeline
  iter->Stop();
}

TEST_F(DataSetLibriSpeechTest, TestDistributedSamplerSuccess012) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestDistributedSamplerSuccess3.";
  // Test basic setting of distributed_sampler

  // num_shards=4, shard_id=0, shuffle=false, num_samplers=0, seed=0, offset=-1, even_dist=true
  DistributedSampler sampler = DistributedSampler(2, 0, false, 0, 0, -1, true);

  // Create an LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path,"test-clean", sampler);
  EXPECT_NE(ds, nullptr);

  // Iterate the dataset and get each row
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    ASSERT_OK(iter->GetNextRow(&row));
  }

  EXPECT_EQ(i, 4);
  iter->Stop();
}


TEST_F(DataSetLibriSpeechTest, Level0_TestLibriSpeechWithAllNormalPara013) {
  MS_LOG(INFO) << "Doing DataSetLibriSpeechTest-TestLibriSpeechWithAllNormalPara.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", std::make_shared<RandomSampler>(false, 5));
  //EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);
  //EXPECT_EQ(iter->NumNodes(), 0);//why doesn't iter has NumNodes() func.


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

//Test-Shuffle
TEST_F(DataSetLibriSpeechTest, Level0_TestShuffle014) {
  MS_LOG(INFO) << "Test shuffle basic,shuffle equals datasets value";

  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", std::make_shared<RandomSampler>(false, 5));
  EXPECT_NE(ds, nullptr);

  int32_t shuffle_size = 5;
  ds = ds->Shuffle(shuffle_size);
  EXPECT_NE(ds, nullptr);

  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    iter->GetNextRow(&row);
  }

  EXPECT_EQ(i, 5);
  iter->Stop();
}

//Test-Repeat
TEST_F(DataSetLibriSpeechTest, Level0_TestRepeatNormalWith015) {
  MS_LOG(INFO) << "Doing DataSetOpRepeatTest-TestRepeatNormalWith5.";

  // Create a LibriSpeech Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", std::make_shared<RandomSampler>(false, 5));
  //EXPECT_NE(ds, nullptr);

  int32_t repeat_num = 5;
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
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 25);

  // Manually terminate the pipeline
  iter->Stop();
}



//Test-Batch
TEST_F(DataSetLibriSpeechTest, Level0_TestBatchNormalWith016) {
  MS_LOG(INFO) << "Doing DataSetOpBatchTest-TestBatchNormalWith3.";

  // Create a LibriSpeechDataset Dataset
  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", std::make_shared<RandomSampler>(false, 8));
  //EXPECT_NE(ds, nullptr);
  auto op = vision::Resize({1, 5});
  std::vector<std::string> input_columns = {"waveform"};
  std::vector<std::string> output_columns = {"waveform"};
  std::vector<std::string> project_columns = {"utterance","waveform"};
  ds = ds->Map({ op },input_columns,output_columns,project_columns);
  EXPECT_NE(ds, nullptr);
  int32_t batch_size = 3;
  ds = ds->Batch(batch_size);
  //EXPECT_NE(ds, nullptr);
  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    auto image = row["waveform"];
    auto utterance = row["utterance"];
    //std::cout << "Tensor image shape: " << image.Shape() <<"\n Tensor utterance:" << *utterance;
    iter->GetNextRow(&row);
    i++;
  }

  EXPECT_EQ(i, 3);

  // Manually terminate the pipeline
  iter->Stop();
}

//Test-Map
TEST_F(DataSetLibriSpeechTest, Level0_TestMap017) {
  MS_LOG(INFO) << "Basic function test";

  std::string folder_path = datasets_root_path_ + "/librispeech/data1/";
  std::shared_ptr<Dataset> ds = LibriSpeech(folder_path, "test-clean", std::make_shared<RandomSampler>(false, 5));
  EXPECT_NE(ds, nullptr);
  std::shared_ptr<Iterator> iter1 = ds->CreateIterator();
  EXPECT_NE(iter1, nullptr);
  std::unordered_map<std::string, mindspore::MSTensor> row1;
  iter1->GetNextRow(&row1);
  auto op = vision::Resize({1, 5});
  std::vector<std::string> input_columns = {"waveform"};
  std::vector<std::string> output_columns = {"waveform"};
  std::vector<std::string> project_columns = {"utterance","waveform"};
  ds = ds->Map({ op },input_columns,output_columns,project_columns);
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
  EXPECT_EQ(i, 5);
  iter1->Stop();
  iter2->Stop();
}