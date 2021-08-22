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
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/include/dataset/datasets.h"

using namespace mindspore::dataset;

using mindspore::dataset::ShuffleMode;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetBasic) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetBasic.";
// Test PennTreebank Dataset with single text file and many default inputs

// Set configuration
uint32_t original_seed = GlobalContext::config_manager()->seed();
uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
GlobalContext::config_manager()->set_seed(987);
GlobalContext::config_manager()->set_num_parallel_workers(4);

std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 0, ShuffleMode::kFalse, "test");
EXPECT_NE(ds, nullptr);

std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("text"), row.end());
std::vector<std::string> expected_result = {
  {" no it was n't black monday "},
  {" but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos "},
  {" some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "},
};

uint64_t i = 0;
while (row.size() != 0) {
auto text = row["text"];
MS_LOG(INFO) << "Tensor text shape: " << text.Shape();
std::shared_ptr<Tensor> de_text;
ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
std::string_view sv;
ASSERT_OK(de_text->GetItemAt(&sv, {}));
std::string ss(sv);
MS_LOG(INFO) << "Text length: " << ss.length() << ", Text: " << ss.substr(0, 50);
// Compare against expected result
EXPECT_STREQ(ss.c_str(), expected_result[i].c_str());

i++;
ASSERT_OK(iter->GetNextRow(&row));
}

// Expect 3 samples
EXPECT_EQ(i, 3);

// Manually terminate the pipeline
iter->Stop();

// Restore configuration
GlobalContext::config_manager()->set_seed(original_seed);
GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetBasicWithPipeline) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetBasicWithPipeline.";
// Test PennTreebank Dataset with single text file and many default inputs

// Set configuration
uint32_t original_seed = GlobalContext::config_manager()->seed();
uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
GlobalContext::config_manager()->set_seed(987);
GlobalContext::config_manager()->set_num_parallel_workers(4);

std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds1 = PennTreebank(dataset_dir, 0, ShuffleMode::kFalse, "test");
std::shared_ptr<Dataset> ds2 = PennTreebank(dataset_dir, 0, ShuffleMode::kFalse, "test");
EXPECT_NE(ds1, nullptr);
EXPECT_NE(ds2, nullptr);

// Create two Repeat operation on ds
int32_t repeat_num = 2;
ds1 = ds1->Repeat(repeat_num);
EXPECT_NE(ds1, nullptr);
repeat_num = 3;
ds2 = ds2->Repeat(repeat_num);
EXPECT_NE(ds2, nullptr);

// Create a Concat operation on the ds
ds1 = ds1->Concat({ds2});
EXPECT_NE(ds1, nullptr);

// Create an iterator over the result of the above dataset.
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds1->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("text"), row.end());
std::vector<std::string> expected_result = {
  {" no it was n't black monday "},
  {" but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos "},
  {" some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "},
};

uint64_t i = 0;
while (row.size() != 0) {
auto text = row["text"];
MS_LOG(INFO) << "Tensor text shape: " << text.Shape();
i++;
ASSERT_OK(iter->GetNextRow(&row));
}

// Expect 15 samples
EXPECT_EQ(i, 15);

// Manually terminate the pipeline
iter->Stop();

// Restore configuration
GlobalContext::config_manager()->set_seed(original_seed);
GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}

TEST_F(MindDataTestPipeline, TestPennTreebankGetters) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankGetters.";
// Test PennTreebank Dataset with single text file and many default inputs

// Set configuration
uint32_t original_seed = GlobalContext::config_manager()->seed();
uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
GlobalContext::config_manager()->set_seed(987);
GlobalContext::config_manager()->set_num_parallel_workers(4);

std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 2, ShuffleMode::kFalse, "test");
EXPECT_NE(ds, nullptr);

std::vector<std::string> column_names = {"text"};
EXPECT_EQ(ds->GetDatasetSize(), 2);
EXPECT_EQ(ds->GetColumnNames(), column_names);

ds = PennTreebank(dataset_dir, 0, ShuffleMode::kFalse, "test");
EXPECT_NE(ds, nullptr);

EXPECT_EQ(ds->GetDatasetSize(), 3);

std::vector<DataType> types = ToDETypes(ds->GetOutputTypes());
std::vector<TensorShape> shapes = ToTensorShapeVec(ds->GetOutputShapes());
EXPECT_EQ(types.size(), 1);
EXPECT_EQ(types[0].ToString(), "string");
EXPECT_EQ(shapes.size(), 1);
EXPECT_EQ(shapes[0].ToString(), "<>");
// Restore configuration
GlobalContext::config_manager()->set_seed(original_seed);
GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetFail1) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetFail1.";

// Create a PennTreebank Dataset
// with invalid samplers=-1
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, -1, ShuffleMode::kFalse, "test");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: PennTreebank number of samples cannot be negative
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetFail2) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetFail2.";

// Attempt to create a PennTreebank Dataset
// with wrongful empty dataset_files input
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank("123", 2, ShuffleMode::kFalse, "test");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: dataset_dir is not specified
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetFail3) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetFail3.";

// Create a PennTreebank Dataset
// with non-existent dataset_files input
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 2, ShuffleMode::kFalse, "asd");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: invalid usage
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetFail4) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetFail4.";

// Create a PennTreebank Dataset
// with empty string dataset_files input
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank("", 2, ShuffleMode::kFalse, "test");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: specified dataset_files does not exist
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetFail5) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetFail5.";

// Create a PennTreebank Dataset
// with invalid num_shards=0 value
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 2, ShuffleMode::kFalse, "test", 0);
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: Number of shards cannot be <=0
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetFail6) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetFail6.";

// Create a PennTreebank Dataset
// with invalid shard_id=-1 value
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 2, ShuffleMode::kFalse, "test", 1, -1);
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: shard_id cannot be negative
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetFail7) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetFail7.";

// Create a PennTreebank Dataset
// with invalid shard_id=2 and num_shards=2 combination
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 2, ShuffleMode::kFalse, "test", 2, 2);
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
// Expect failure: Cannot have shard_id >= num_shards
EXPECT_EQ(iter, nullptr);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetShuffleFalse) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetShuffleFalse.";

// Set configuration
uint32_t original_seed = GlobalContext::config_manager()->seed();
uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
GlobalContext::config_manager()->set_seed(246);
GlobalContext::config_manager()->set_num_parallel_workers(2);

// Create a TextFile Dataset, with two text files
// Note: 1.txt has 3 rows
// Note: 2.txt has 2 rows
// Set shuffle to global shuffle
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 0, ShuffleMode::kFalse, "all");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("text"), row.end());
std::vector<std::string> expected_result =  {
  {" no it was n't black monday "},
  {" aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter "},
  {" but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos "},
  {" pierre <unk> N years old will join the board as a nonexecutive director nov. N "},
  {" some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "},
  {" mr. <unk> is chairman of <unk> n.v. the dutch publishing group "},
  {" consumers may want to move their telephones a little closer to the tv set "},
  {" <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> "},
  {" two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues "},
};


uint64_t i = 0;
while (row.size() != 0) {
auto text = row["text"];
MS_LOG(INFO) << "Tensor text shape: " << text.Shape();
std::shared_ptr<Tensor> de_text;
ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
std::string_view sv;
ASSERT_OK(de_text->GetItemAt(&sv, {}));
std::string ss(sv);
MS_LOG(INFO) << "Text length: " << ss.length() << ", Text: " << ss.substr(0, 50);
// Compare against expected result
EXPECT_STREQ(ss.c_str(), expected_result[i].c_str());

i++;
ASSERT_OK(iter->GetNextRow(&row));
}

// Expect 9 samples
EXPECT_EQ(i, 9);

// Manually terminate the pipeline
iter->Stop();

// Restore configuration
GlobalContext::config_manager()->set_seed(original_seed);
GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}


TEST_F(MindDataTestPipeline, TestPennTreebankDatasetShuffleFilesA) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetShuffleFilesA.";

// Set configuration
uint32_t original_seed = GlobalContext::config_manager()->seed();
uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
GlobalContext::config_manager()->set_seed(654);
GlobalContext::config_manager()->set_num_parallel_workers(1);

std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 0, ShuffleMode::kFiles, "all");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("text"), row.end());
std::vector<std::string> expected_result = {
  {" aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter "},
  {" pierre <unk> N years old will join the board as a nonexecutive director nov. N "},
  {" mr. <unk> is chairman of <unk> n.v. the dutch publishing group "},
  {" no it was n't black monday "},
  {" but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos "},
  {" some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "},
  {" consumers may want to move their telephones a little closer to the tv set "},
  {" <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> "},
  {" two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues "},
};

uint64_t i = 0;
while (row.size() != 0) {
auto text = row["text"];
MS_LOG(INFO) << "Tensor text shape: " << text.Shape();
std::shared_ptr<Tensor> de_text;
ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
std::string_view sv;
ASSERT_OK(de_text->GetItemAt(&sv, {}));
std::string ss(sv);
MS_LOG(INFO) << "Text length: " << ss.length() << ", Text: " << ss.substr(0, 50);
// Compare against expected result
EXPECT_STREQ(ss.c_str(), expected_result[i].c_str());

i++;
ASSERT_OK(iter->GetNextRow(&row));
}

// Expect 9 samples
EXPECT_EQ(i, 9);

// Manually terminate the pipeline
iter->Stop();

// Restore configuration
GlobalContext::config_manager()->set_seed(original_seed);
GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetShuffleFilesB) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetShuffleFilesB.";

// Set configuration
uint32_t original_seed = GlobalContext::config_manager()->seed();
uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
GlobalContext::config_manager()->set_seed(130);
GlobalContext::config_manager()->set_num_parallel_workers(4);

std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 0, ShuffleMode::kInfile, "all");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("text"), row.end());
std::vector<std::string> expected_result = {
  {" no it was n't black monday "},
  {" aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter "},
  {" consumers may want to move their telephones a little closer to the tv set "},
  {" but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos "},
  {" pierre <unk> N years old will join the board as a nonexecutive director nov. N "},
  {" <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> "},
  {" some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "},
  {" mr. <unk> is chairman of <unk> n.v. the dutch publishing group "},
  {" two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues "},
};

uint64_t i = 0;
while (row.size() != 0) {
auto text = row["text"];
MS_LOG(INFO) << "Tensor text shape: " << text.Shape();
std::shared_ptr<Tensor> de_text;
ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
std::string_view sv;
ASSERT_OK(de_text->GetItemAt(&sv, {}));
std::string ss(sv);
MS_LOG(INFO) << "Text length: " << ss.length() << ", Text: " << ss.substr(0, 50);
// Compare against expected result
EXPECT_STREQ(ss.c_str(), expected_result[i].c_str());

i++;
ASSERT_OK(iter->GetNextRow(&row));
}

// Expect 9 samples
EXPECT_EQ(i, 9);

// Manually terminate the pipeline
iter->Stop();

// Restore configuration
GlobalContext::config_manager()->set_seed(original_seed);
GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}

TEST_F(MindDataTestPipeline, TestPennTreebankDatasetShuffleGlobal) {
MS_LOG(INFO) << "Doing MindDataTestPipeline-TestPennTreebankDatasetShuffleGlobal.";

// Set configuration
uint32_t original_seed = GlobalContext::config_manager()->seed();
uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
GlobalContext::config_manager()->set_seed(246);
GlobalContext::config_manager()->set_num_parallel_workers(4);

// Create a TextFile Dataset, with two text files
// Note: 1.txt has 3 rows
// Note: 2.txt has 2 rows
// Set shuffle to global shuffle
std::string dataset_dir = datasets_root_path_ + "/testPennTreebank/";
std::shared_ptr<Dataset> ds = PennTreebank(dataset_dir, 0, ShuffleMode::kGlobal, "all");
EXPECT_NE(ds, nullptr);

// Create an iterator over the result of the above dataset.
// This will trigger the creation of the Execution Tree and launch it.
std::shared_ptr<Iterator> iter = ds->CreateIterator();
EXPECT_NE(iter, nullptr);

// Iterate the dataset and get each row
std::unordered_map<std::string, mindspore::MSTensor> row;
ASSERT_OK(iter->GetNextRow(&row));

EXPECT_NE(row.find("text"), row.end());
std::vector<std::string> expected_result =  {
  {" two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues "},
  {" aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter "},
  {" but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos "},
  {" no it was n't black monday "},
  {" consumers may want to move their telephones a little closer to the tv set "},
  {" <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> "},
  {" some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "},
  {" pierre <unk> N years old will join the board as a nonexecutive director nov. N "},
  {" mr. <unk> is chairman of <unk> n.v. the dutch publishing group "},
};


uint64_t i = 0;
while (row.size() != 0) {
auto text = row["text"];
MS_LOG(INFO) << "Tensor text shape: " << text.Shape();
std::shared_ptr<Tensor> de_text;
ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
std::string_view sv;
ASSERT_OK(de_text->GetItemAt(&sv, {}));
std::string ss(sv);
MS_LOG(INFO) << "Text length: " << ss.length() << ", Text: " << ss.substr(0, 50);
// Compare against expected result
EXPECT_STREQ(ss.c_str(), expected_result[i].c_str());

i++;
ASSERT_OK(iter->GetNextRow(&row));
}

// Expect 9 samples
EXPECT_EQ(i, 9);

// Manually terminate the pipeline
iter->Stop();

// Restore configuration
GlobalContext::config_manager()->set_seed(original_seed);
GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}
