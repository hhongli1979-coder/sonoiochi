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

#include "minddata/dataset/engine/ir/datasetops/source/agnews_node.h"

using namespace mindspore::dataset;

class MindDataTestPipeline : public UT::DatasetOpTesting {
 protected:
};

TEST_F(MindDataTestPipeline, TestAGNEWSDatasetBasic) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetBasic.";

  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::vector<std::string> column_names = {"col1", "col2", "col3"};

  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "test", 0, ShuffleMode::kFalse);
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Fears for T N pension after talks",
     "Unions representing workers at Turner   Newall say they are "
     "'disappointed' after talks with stricken parent firm "
     "Federal Mogul."},
    {"4", "Nokia To Expand On-Device Storage Options",
     "&lt;a "
     "href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/"
     "2100-1039_3-5365922.html\"&gt;Nokia joins "
     "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 "
     "color=#6f6f6f&gt;&lt;nobr&gt;CNET "
     "News.com&lt;/nobr&gt;"},

  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 2 samples
  EXPECT_EQ(i, 2);

  // Manually terminate the pipeline
  iter->

    Stop();
}
TEST_F(MindDataTestPipeline, TestAGNEWSGetters) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSGetters.";

  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "test", 0, ShuffleMode::kFalse);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  EXPECT_EQ(ds->

            GetDatasetSize(),

            2);
  EXPECT_EQ(ds->

            GetColumnNames(),
            column_names

  );
}

TEST_F(MindDataTestPipeline, TestAGNEWSDatasetFail) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetFail.";

  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::string invalid_csv_file = "./NotExistFile";
  std::vector<std::string> column_names = {"col1", "col2", "col3"};

  std::shared_ptr<Dataset> ds0 = AGNEWS("", "test", 0);
  EXPECT_NE(ds0, nullptr);
  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter0 = ds0->CreateIterator();
  // Expect failure: invalid AGNEWS input
  EXPECT_EQ(iter0, nullptr);

  // Create a YelpReview Dataset with invalid usage
  std::shared_ptr<Dataset> ds1 = AGNEWS(invalid_csv_file);
  EXPECT_NE(ds1, nullptr);

  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter1 = ds1->CreateIterator();
  // Expect failure: invalid AGNEWS input
  EXPECT_EQ(iter1, nullptr);

  // Test invalid num_samples < -1
  std::shared_ptr<Dataset> ds2 = AGNEWS(dataset_dir, "test", -1, ShuffleMode::kFalse);
  EXPECT_NE(ds2, nullptr);
  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter2 = ds2->CreateIterator();
  // Expect failure: invalid AGNEWS input
  EXPECT_EQ(iter2, nullptr);

  // Test invalid num_shards < 1
  std::shared_ptr<Dataset> ds3 = AGNEWS(dataset_dir, "test", 0, ShuffleMode::kFalse, 0);
  EXPECT_NE(ds3, nullptr);
  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter3 = ds3->CreateIterator();
  // Expect failure: invalid AGNEWS input
  EXPECT_EQ(iter3, nullptr);

  // Test invalid shard_id >= num_shards
  std::shared_ptr<Dataset> ds4 = AGNEWS(dataset_dir, "test", 0, ShuffleMode::kFalse, 2, 2);
  EXPECT_NE(ds4, nullptr);
  // Create an iterator over the result of the above dataset
  std::shared_ptr<Iterator> iter4 = ds4->CreateIterator();
  // Expect failure: invalid AGNEWS input
  EXPECT_EQ(iter4, nullptr);
}
TEST_F(MindDataTestPipeline, TestAGNEWSDatasetNumSamples) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetNumSamples.";

  // Create a CSVDataset, with single CSV file
  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "test", 2, ShuffleMode::kFalse);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Fears for T N pension after talks",
     "Unions representing workers at Turner   Newall say they are "
     "'disappointed' after talks with stricken parent firm "
     "Federal Mogul."},
    {"4", "Nokia To Expand On-Device Storage Options",
     "&lt;a "
     "href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/"
     "2100-1039_3-5365922.html\"&gt;Nokia joins "
     "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 "
     "color=#6f6f6f&gt;&lt;nobr&gt;CNET "
     "News.com&lt;/nobr&gt;"},
  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 2 samples
  EXPECT_EQ(i, 2);

  // Manually terminate the pipeline
  iter->

    Stop();
}
TEST_F(MindDataTestPipeline, TestAGNEWSDatasetDistribution) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetDistribution.";

  // Create a CSVDataset, with single CSV file
  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "test", 0, ShuffleMode::kFalse, 2, 0);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Fears for T N pension after talks",
     "Unions representing workers at Turner   Newall say they are "
     "'disappointed' after talks with stricken parent firm "
     "Federal Mogul."},
    {"4", "Nokia To Expand On-Device Storage Options",
     "&lt;a "
     "href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/"
     "2100-1039_3-5365922.html\"&gt;Nokia joins "
     "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 "
     "color=#6f6f6f&gt;&lt;nobr&gt;CNET "
     "News.com&lt;/nobr&gt;"},
  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 1 samples
  EXPECT_EQ(i, 1);

  // Manually terminate the pipeline
  iter->

    Stop();
}
TEST_F(MindDataTestPipeline, TestAGNEWSDatasetMultiFiles) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetMultiFiles.";

  // Create a CSVDataset, with single CSV file
  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "all", 0, ShuffleMode::kFalse);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Wall St. Bears Claw Back Into the Black (Reuters)",
     "Reuters - Short-sellers, Wall Street's dwindling\\band of "
     "ultra-cynics, are seeing green again."},
    {"3", "Fears for T N pension after talks",
     "Unions representing workers at Turner   Newall say they are "
     "'disappointed' after talks with stricken parent firm "
     "Federal Mogul."},
    {"3", "Carlyle Looks Toward Commercial Aerospace (Reuters)",
     "Reuters - Private investment firm Carlyle Group,\\which has a "
     "reputation for making well-timed and "
     "occasionally\\controversial plays in the defense industry, has quietly "
     "placed\\its bets on another part of the "
     "market."},
    {"4", "Nokia To Expand On-Device Storage Options",
     "&lt;a "
     "href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/"
     "2100-1039_3-5365922.html\"&gt;Nokia joins "
     "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 "
     "color=#6f6f6f&gt;&lt;nobr&gt;CNET "
     "News.com&lt;/nobr&gt;"},

    {"3", "Oil and Economy Cloud Stocks' Outlook (Reuters)",
     "Reuters - Soaring crude prices plus worries\\about the economy and the "
     "outlook for earnings are expected "
     "to\\hang "
     "over the stock market next week during the depth of the\\summer "
     "doldrums."},
  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 5 samples
  EXPECT_EQ(i, 5);

  // Manually terminate the pipeline
  iter->

    Stop();
}
TEST_F(MindDataTestPipeline, TestAGNEWSDatasetHeader) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetHeader.";

  // Create a CSVDataset, with single CSV file
  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "test", 0, ShuffleMode::kFalse);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Fears for T N pension after talks",
     "Unions representing workers at Turner   Newall say they are "
     "'disappointed' after talks with stricken parent firm "
     "Federal Mogul."},
    {"4", "Nokia To Expand On-Device Storage Options",
     "&lt;a "
     "href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/"
     "2100-1039_3-5365922.html\"&gt;Nokia joins "
     "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 "
     "color=#6f6f6f&gt;&lt;nobr&gt;CNET "
     "News.com&lt;/nobr&gt;"},
  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 2 samples
  EXPECT_EQ(i, 2);

  // Manually terminate the pipeline
  iter->

    Stop();
}

TEST_F(MindDataTestPipeline, TestAGNEWSDatasetShuffleFilesA) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetShuffleFilesA.";

  // Set configuration
  uint32_t original_seed = GlobalContext::config_manager()->seed();
  uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
  MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
  GlobalContext::config_manager()->set_seed(130);
  GlobalContext::config_manager()->set_num_parallel_workers(4);

  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "all", 0, ShuffleMode::kFiles);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Fears for T N pension after talks",
     "Unions representing workers at Turner   Newall say they are "
     "'disappointed' after talks with stricken parent firm "
     "Federal Mogul."},
    {"3", "Wall St. Bears Claw Back Into the Black (Reuters)",
     "Reuters - Short-sellers, Wall Street's dwindling\\band of "
     "ultra-cynics, are seeing green again."},
    {"4", "Nokia To Expand On-Device Storage Options",
     "&lt;a "
     "href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/"
     "2100-1039_3-5365922.html\"&gt;Nokia joins "
     "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 "
     "color=#6f6f6f&gt;&lt;nobr&gt;CNET "
     "News.com&lt;/nobr&gt;"},
    {"3", "Carlyle Looks Toward Commercial Aerospace (Reuters)",
     "Reuters - Private investment firm Carlyle Group,\\which has a "
     "reputation for making well-timed and "
     "occasionally\\controversial plays in the defense industry, has quietly "
     "placed\\its bets on another part of the "
     "market."},
    {"3", "Oil and Economy Cloud Stocks' Outlook (Reuters)",
     "Reuters - Soaring crude prices plus worries\\about the economy and the "
     "outlook for earnings are expected "
     "to\\hang over the stock market next week during the depth of "
     "the\\summer doldrums."},
  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 5 samples
  EXPECT_EQ(i, 5);

  // Manually terminate the pipeline
  iter->

    Stop();

  // Restore configuration
  GlobalContext::config_manager()->set_seed(original_seed);
  GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}

TEST_F(MindDataTestPipeline, TestAGNEWSDatasetShuffleFilesB) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetShuffleFilesB.";

  // Set configuration
  uint32_t original_seed = GlobalContext::config_manager()->seed();
  uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
  MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
  GlobalContext::config_manager()->set_seed(130);
  GlobalContext::config_manager()->set_num_parallel_workers(4);

  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "all", 0, ShuffleMode::kInfile);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Wall St. Bears Claw Back Into the Black (Reuters)",
     "Reuters - Short-sellers, Wall Street's dwindling\\band of "
     "ultra-cynics, are seeing green again."},
    {"3", "Fears for T N pension after talks",
     "Unions representing workers at Turner   Newall say they are "
     "'disappointed' after talks with stricken parent firm "
     "Federal Mogul."},
    {"3", "Carlyle Looks Toward Commercial Aerospace (Reuters)",
     "Reuters - Private investment firm Carlyle Group,\\which has a "
     "reputation for making well-timed and "
     "occasionally\\controversial plays in the defense industry, has quietly "
     "placed\\its bets on another part of the "
     "market."},
    {"4", "Nokia To Expand On-Device Storage Options",
     "&lt;a "
     "href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/"
     "2100-1039_3-5365922.html\"&gt;Nokia joins "
     "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 "
     "color=#6f6f6f&gt;&lt;nobr&gt;CNET "
     "News.com&lt;/nobr&gt;"},
    {"3", "Oil and Economy Cloud Stocks' Outlook (Reuters)",
     "Reuters - Soaring crude prices plus worries\\about the economy and the "
     "outlook for earnings are expected "
     "to\\hang over the stock market next week during the depth of "
     "the\\summer doldrums."},
  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      MS_LOG(INFO) << "Text length: "
                   << ss.

                      length()

                   << ", Text: " << ss.substr(0, 50);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 5 samples
  EXPECT_EQ(i, 5);

  // Manually terminate the pipeline
  iter->

    Stop();

  // Restore configuration
  GlobalContext::config_manager()->set_seed(original_seed);
  GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}

TEST_F(MindDataTestPipeline, TestAGNEWSDatasetShuffleGlobal) {
  MS_LOG(INFO) << "Doing MindDataTestPipeline-TestAGNEWSDatasetShuffleGlobal.";
  // Test AGNEWS Dataset with GLOBLE shuffle
  uint32_t original_seed = GlobalContext::config_manager()->seed();
  uint32_t original_num_parallel_workers = GlobalContext::config_manager()->num_parallel_workers();
  MS_LOG(DEBUG) << "ORIGINAL seed: " << original_seed << ", num_parallel_workers: " << original_num_parallel_workers;
  GlobalContext::config_manager()->set_seed(135);
  GlobalContext::config_manager()->set_num_parallel_workers(4);

  std::string dataset_dir = datasets_root_path_ + "/testAGNEWS/";
  std::shared_ptr<Dataset> ds = AGNEWS(dataset_dir, "train", 0, ShuffleMode::kGlobal);
  std::vector<std::string> column_names = {"col1", "col2", "col3"};
  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  ASSERT_OK(iter->GetNextRow(&row));
  EXPECT_NE(row.find("col1"), row.

                              end()

  );
  std::vector<std::vector<std::string>> expected_result = {
    {"3", "Carlyle Looks Toward Commercial Aerospace (Reuters)",
     "Reuters - Private investment firm Carlyle Group,\\which has a "
     "reputation for making well-timed and "
     "occasionally\\controversial plays in the defense industry, has quietly "
     "placed\\its bets on another part of the "
     "market."},
    {"3", "Oil and Economy Cloud Stocks' Outlook (Reuters)",
     "Reuters - Soaring crude prices plus worries\\about the economy and the "
     "outlook for earnings are expected "
     "to\\hang over the stock market next week during the depth of "
     "the\\summer doldrums."},
    {"3", "Wall St. Bears Claw Back Into the Black (Reuters)",
     "Reuters - Short-sellers, Wall Street's dwindling\\band of "
     "ultra-cynics, are seeing green again."},
  };

  uint64_t i = 0;
  while (row.

         size()

         != 0) {
    for (int j = 0; j < column_names.

                        size();

         j++) {
      auto text = row[column_names[j]];
      std::shared_ptr<Tensor> de_text;
      ASSERT_OK(Tensor::CreateFromMSTensor(text, &de_text));
      std::string_view sv;
      ASSERT_OK(de_text->GetItemAt(&sv, {}));
      std::string ss(sv);
      EXPECT_STREQ(ss.

                   c_str(),
                   expected_result[i][j]

                     .

                   c_str()

      );
    }
    ASSERT_OK(iter->GetNextRow(&row));
    i++;
  }

  // Expect 3 samples
  EXPECT_EQ(i, 3);

  // Manually terminate the pipeline
  iter->

    Stop();
  // Restore configuration
  GlobalContext::config_manager()->set_seed(original_seed);
  GlobalContext::config_manager()->set_num_parallel_workers(original_num_parallel_workers);
}
