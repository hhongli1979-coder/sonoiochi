/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <iostream>
#include <memory>
#include <vector>

#include "dataset/core/client.h"
#include "common/common.h"
#include "common/utils.h"

#include "gtest/gtest.h"
#include "utils/log_adapter.h"
#include "dataset/engine/datasetops/source/factory_op.h"
#include "dataset/util/status.h"

namespace common = mindspore::common;

using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::INFO;

class MindDataTestFactoryOp : public UT::DatasetOpTesting {};

std::shared_ptr<BatchOp> Batch(int batch_size = 1, bool drop = false, int rows_per_buf = 2);

std::shared_ptr<RepeatOp> Repeat(int repeat_cnt);

std::shared_ptr<ExecutionTree> Build(std::vector<std::shared_ptr<DatasetOp>> ops);

std::shared_ptr<FactoryOp> ImageFolderFactory(int64_t num_works, int64_t rows, int64_t conns, std::string path,
                                              bool shuf = false, std::shared_ptr<Sampler> sampler = nullptr) {
  const std::string args_str = "{ \"dataset_dir\":\"" + path + "\"}";
  nlohmann::json daa = nlohmann::json::parse(args_str);

  std::shared_ptr<FactoryOp> so;
  FactoryOp::Builder builder;
  Status rc = builder.SetDataAdapterName("ImageFolderAdapter")
                .SetDataAdapterArgsByJson(daa)
                .SetNumWorkers(num_works)
                .SetRowsPerBuffer(rows)
                .SetOpConnectorQueueSize(conns)
                .SetSampler(std::move(sampler))
                .Build(&so);
  // TODO .SetExtensions({".jpg", ".JPEG"})
  // .SetDecode(decode)
  return so;
}

TEST_F(MindDataTestFactoryOp, TestFactoryBasic) {
  // Start with an empty execution tree
  auto tree = std::make_shared<ExecutionTree>();

  std::string dataset_path;
  dataset_path = datasets_root_path_ + "/testCLUE/afqmc/train.json";
  const std::string args_str = "{ \"files\":[\"" + dataset_path +
                               "\"], "
                               "  \"columns\": {"
                               "                \"sentence1\": \"sentence1\", "
                               "                \"sentence2\": \"sentence2\", "
                               "                \"label\": \"label\" "
                               "   }"
                               "}";

  nlohmann::json daa = nlohmann::json::parse(args_str);

  std::shared_ptr<FactoryOp> op;
  FactoryOp::Builder builder;
  Status rc = builder.SetDataAdapterName("ClueAdapter").SetNumWorkers(4).SetDataAdapterArgsByJson(daa).Build(&op);
  ASSERT_TRUE(rc.IsOk());

  rc = tree->AssociateNode(op);
  ASSERT_TRUE(rc.IsOk());

  rc = tree->AssignRoot(op);
  ASSERT_TRUE(rc.IsOk());

  MS_LOG(INFO) << "Launching tree and begin iteration.";
  rc = tree->Prepare();
  ASSERT_TRUE(rc.IsOk());

  rc = tree->Launch();
  ASSERT_TRUE(rc.IsOk());

  // Start the loop of reading tensors from our pipeline
  DatasetIterator di(tree);
  TensorRow tensor_list;
  rc = di.FetchNextTensorRow(&tensor_list);
  ASSERT_TRUE(rc.IsOk());

  int row_count = 0;
  while (!tensor_list.empty()) {
    // Display the tensor by calling the printer on it
    for (int i = 0; i < tensor_list.size(); i++) {
      std::ostringstream ss;
      ss << "(" << tensor_list[i] << "): " << *tensor_list[i] << std::endl;
      MS_LOG(INFO) << "Tensor print: " << ss.str() << ".";
    }

    rc = di.FetchNextTensorRow(&tensor_list);
    ASSERT_TRUE(rc.IsOk());
    row_count++;
  }

  ASSERT_EQ(row_count, 3);
}

TEST_F(MindDataTestFactoryOp, TestTotalRows) {
  std::string tf_file1 = datasets_root_path_ + "/testCLUE/afqmc/train.json";
  std::string tf_file2 = datasets_root_path_ + "/testCLUE/afqmc/dev.json";

  const std::string args_str_1 = "{ \"files\":[\"" + tf_file1 +
                                 "\"], "
                                 "  \"columns\": {"
                                 "                \"sentence1\": \"sentence1\", "
                                 "                \"sentence2\": \"sentence2\", "
                                 "                \"label\": \"label\" "
                                 "   }"
                                 "}";

  nlohmann::json daa_1 = nlohmann::json::parse(args_str_1);

  int64_t total_rows = 0;
  FactoryOp::CountTotalRowsByJson("ClueAdapter", daa_1, &total_rows);
  ASSERT_EQ(total_rows, 3);

  const std::string args_str_2 = "{ \"files\":[\"" + tf_file2 +
                                 "\"], "
                                 "  \"columns\": {"
                                 "                \"sentence1\": \"sentence1\", "
                                 "                \"sentence2\": \"sentence2\", "
                                 "                \"label\": \"label\" "
                                 "   }"
                                 "}";

  nlohmann::json daa_2 = nlohmann::json::parse(args_str_2);

  total_rows = 0;
  FactoryOp::CountTotalRowsByJson("ClueAdapter", daa_2, &total_rows);
  ASSERT_EQ(total_rows, 3);

  const std::string args_str_all = "{ \"files\":[\"" + tf_file1 +
                                   "\",  "
                                   "             \"" +
                                   tf_file2 +
                                   "\"], "
                                   "  \"columns\": {"
                                   "                \"sentence1\": \"sentence1\", "
                                   "                \"sentence2\": \"sentence2\", "
                                   "                \"label\": \"label\" "
                                   "   }"
                                   "}";

  nlohmann::json daa_all = nlohmann::json::parse(args_str_all);

  total_rows = 0;
  FactoryOp::CountTotalRowsByJson("ClueAdapter", daa_all, &total_rows);
  ASSERT_EQ(total_rows, 6);
}

TEST_F(MindDataTestFactoryOp, TestSequentialFactoryWithRepeat) {
  std::string folder_path = datasets_root_path_ + "/testPK/data";
  auto tree = Build({ImageFolderFactory(16, 2, 32, folder_path, false), Repeat(2)});
  tree->Prepare();
  int32_t res[] = {0, 1, 2, 3};
  Status rc = tree->Launch();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Return code error detected during tree launch: " << common::SafeCStr(rc.ToString()) << ".";
    EXPECT_TRUE(false);
  } else {
    DatasetIterator di(tree);
    TensorMap tensor_map;
    di.GetNextAsMap(&tensor_map);
    EXPECT_TRUE(rc.IsOk());
    uint64_t i = 0;
    int32_t label = 0;
    while (tensor_map.size() != 0) {
      tensor_map["label"]->GetItemAt<int32_t>(&label, {});
      EXPECT_TRUE(res[(i % 44) / 11] == label);
      MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
      i++;
      di.GetNextAsMap(&tensor_map);
    }
    EXPECT_TRUE(i == 88);
  }
}
