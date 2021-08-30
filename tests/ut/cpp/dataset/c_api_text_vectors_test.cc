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
 * /home/user03/wang3/mindspore/tests/ut/cpp/dataset/
 * /home/user03/wang3/mindspore/mindspore/ccsrc/minddata/dataset/text/
 */

#include <string>
#include <memory>
#include <unordered_map>
#include <vector>
#include <typeinfo>

#include "common/common.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/include/dataset/iterator.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/text/vectorsop.h"
#include "minddata/dataset/text/vectors.h"

using namespace mindspore::dataset;
using mindspore::Status;
using mindspore::dataset::Tensor;
using mindspore::dataset::Vectors;
using mindspore::dataset::VectorsOp;
using MSTensorVec = std::vector<mindspore::MSTensor>;

class MindDataTestVectors : public UT::DatasetOpTesting{
protected:
};

TEST_F(MindDataTestVectors, TestVectorsWithSequenceNoneWrod) 
{
  MS_LOG(INFO) << "Doing MindDataTestVectors-TestVectorsWithSequenceNoneWrod.";
  std::string vectors_dir = datasets_root_path_ + "/testVectors/words.txt";
  std::shared_ptr<VectorsOp> vectorsop;
  EXPECT_EQ(VectorsOp::BuildFromFile(&vectorsop, vectors_dir), Status::OK());
  std::vector<std::string> words = {"the", ",", ".", "of", "to", "and", "none"};
  std::vector<std::string> wordTemp;
  
  std::vector<double> labels = {
    0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411, 
    0.013441, 0.23682, -0.16899, 0.40951, 0.63812, 0.47709, 
    0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973,
    0.70853, 0.57088, -0.4716, 0.18048, 0.54449, 0.72603,  
    0.68047, -0.039263, 0.30186, -0.17792, 0.42962, 0.032246,
    0.26818, 0.14346, -0.27877, 0.016257, 0.11384, 0.69923,
    0, 0, 0, 0, 0, 0
  };
  TensorPtr expected;
  std::vector<dsize_t> shape_ = {7, 6};
  TensorShape shape(shape_);
  Tensor::CreateFromVector(labels, shape, &expected);
  
  for (uint32_t i = 0; i < 7; ++i)
  {
    wordTemp.push_back(words[i]);
  }
  TensorPtr x = vectorsop->Lookup(wordTemp);
  EXPECT_EQ(*x, *expected);
}

TEST_F(MindDataTestVectors, TestVectorsWithRandomNoneWord) 
{
  MS_LOG(INFO) << "Doing MindDataTestVectors-TestVectorsWithRandomNoneWord.";
  std::string vectors_dir = datasets_root_path_ + "/testVectors/words.txt";
  std::shared_ptr<VectorsOp> vectorsop;
  EXPECT_EQ(VectorsOp::BuildFromFile(&vectorsop, vectors_dir), Status::OK());
  std::vector<std::string> words = {"the", ",", "none", "of", "to", "and", "."};
  std::vector<std::string> wordTemp;
  
  std::vector<double> labels = {
    0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411, 
    0.013441, 0.23682, -0.16899, 0.40951, 0.63812, 0.47709, 
    0, 0, 0, 0, 0, 0,
    0.70853, 0.57088, -0.4716, 0.18048, 0.54449, 0.72603,  
    0.68047, -0.039263, 0.30186, -0.17792, 0.42962, 0.032246,
    0.26818, 0.14346, -0.27877, 0.016257, 0.11384, 0.69923,
    0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973
  };
  TensorPtr expected;
  std::vector<dsize_t> shape_ = {7, 6};
  TensorShape shape(shape_);
  Tensor::CreateFromVector(labels, shape, &expected);
  
  for (uint32_t i = 0; i < 7; ++i)
  {
    wordTemp.push_back(words[i]);
  }
  TensorPtr x = vectorsop->Lookup(wordTemp);
  EXPECT_EQ(*x, *expected);
}

TEST_F(MindDataTestVectors, TestVectorsWithoutInfoHeaderAll) 
{
  MS_LOG(INFO) << "Doing MindDataTestVectors-TestVectorsWithoutInfoHeaderAll.";

  // Create a Vectors from file max_vectors = 3
  int max_vectors = 3;
  std::string data_file = datasets_root_path_ + "/testVectors/words.txt";
  std::vector<double> unkLabels = {-1, -1, -1, -1, -1, -1};
  TensorPtr tensor_test;
  Tensor::CreateFromVector(unkLabels, TensorShape({6}), &tensor_test);
  // auto t = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(tensor_temp));
  std::shared_ptr<VectorsOp> vectorsop;
  EXPECT_EQ(VectorsOp::BuildFromFile(&vectorsop, data_file, tensor_test, max_vectors), Status::OK());

  // Look up specified words
  std::vector<std::string> words = {"the", "no", ".", "of", "to", "and", "none"};
  std::vector<std::string> wordTemp;
  std::vector<double> labels = {
    0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411, 
    -1, -1, -1, -1, -1, -1, 
    0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973,
    -1, -1, -1, -1, -1, -1,  
    -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1
  };
  TensorPtr expected;
  std::vector<dsize_t> shape_ = {7, 6};
  TensorShape shape(shape_);
  Tensor::CreateFromVector(labels, shape, &expected);
  for (uint32_t i = 0; i < 7; ++i)
  {
    wordTemp.push_back(words[i]);
  }
  TensorPtr x = vectorsop->Lookup(wordTemp);
  EXPECT_EQ(*x, *expected);
}

TEST_F(MindDataTestVectors, TestVectorsWithInfoHeaderAll) 
{
    MS_LOG(INFO) << "Doing MindDataTestVectors-TestVectorsWithInfoHeaderAll.";

  // Create a Vectors from file max_vectors = 3
  int max_vectors = 3;
  std::string data_file = datasets_root_path_ + "/testVectors/words_with_info.txt";
  std::vector<double> unkLabels = {-1, -1, -1, -1, -1, -1};
  TensorPtr tensor_test;
  Tensor::CreateFromVector(unkLabels, TensorShape({6}), &tensor_test);
  // auto t = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(tensor_temp));
  std::shared_ptr<VectorsOp> vectorsop;
  EXPECT_EQ(VectorsOp::BuildFromFile(&vectorsop, data_file, tensor_test, max_vectors), Status::OK());

  // Look up specified words
  std::vector<std::string> words = {"the", "no", ".", "of", "to", "and", "none"};
  std::vector<std::string> wordTemp;
  std::vector<double> labels = {
    0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411, 
    -1, -1, -1, -1, -1, -1, 
    0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973,
    -1, -1, -1, -1, -1, -1,  
    -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1
  };
  TensorPtr expected;
  std::vector<dsize_t> shape_ = {7, 6};
  TensorShape shape(shape_);
  Tensor::CreateFromVector(labels, shape, &expected);
  for (uint32_t i = 0; i < 7; ++i)
  {
    wordTemp.push_back(words[i]);
  }
  TensorPtr x = vectorsop->Lookup(wordTemp);
  EXPECT_EQ(*x, *expected);
}

TEST_F(MindDataTestVectors, TestVectorsFromFile)
{
  MS_LOG(INFO) << "Doing MindDataTestVectors-TestVectorsFromFile.";
  std::string vectors_dir = datasets_root_path_ + "/testVectors/words.txt";

  int max_vectors = 3;
  std::vector<double> unkLabels = {-1, -1, -1, -1, -1, -1};
  TensorPtr tensor_temp;
  Tensor::CreateFromVector(unkLabels, TensorShape({6}), &tensor_temp);
  auto t = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(tensor_temp));

  std::shared_ptr<Vectors> vectors = std::make_shared<Vectors>(vectors_dir,
                                                               std::make_shared<mindspore::MSTensor>(t), max_vectors);
  std::vector<std::string> words = {"the", "no", ".", "of", "to", "and", "none"};
  std::vector<std::string> wordTemp;

  std::vector<double> labels = {
      0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411,
      -1, -1, -1, -1, -1, -1,
      0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973,
      -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1};
  TensorPtr expected_ptr;
  dsize_t dim = 6;
  std::vector<dsize_t> shape = {(dsize_t)words.size(), dim};
  Tensor::CreateFromVector(labels, TensorShape(shape), &expected_ptr);
  auto expected = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(expected_ptr));

  for (uint32_t i = 0; i < 7; ++i)
  {
    wordTemp.push_back(words[i]);
  }
  mindspore::MSTensor res = vectors->Lookup(wordTemp);
  EXPECT_MSTENSOR_EQ(res, expected);
}

TEST_F(MindDataTestVectors, TestVectorsFromFileCapital)
{
  MS_LOG(INFO) << "Doing MindDataTestVectors-TestVectorsFromFileCapital.";
  std::string vectors_dir = datasets_root_path_ + "/testVectors/words.txt";

  std::shared_ptr<Vectors> vectors = std::make_shared<Vectors>(vectors_dir);
  std::vector<std::string> words = {"The", "no", ".", "OF", "to", "and", "None"};
  std::vector<std::string> wordTemp;

  std::vector<double> labels = {
      0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411,
      0, 0, 0, 0, 0, 0,
      0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973,
      0.70853, 0.57088, -0.4716, 0.18048, 0.54449, 0.72603,
      0.68047, -0.039263, 0.30186, -0.17792, 0.42962, 0.032246,
      0.26818, 0.14346, -0.27877, 0.016257, 0.11384, 0.69923,
      0, 0, 0, 0, 0, 0};
  TensorPtr expected_ptr;
  dsize_t dim = 6;
  std::vector<dsize_t> shape = {(dsize_t)words.size(), dim};
  Tensor::CreateFromVector(labels, TensorShape(shape), &expected_ptr);
  auto expected = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(expected_ptr));

  for (uint32_t i = 0; i < 7; ++i)
  {
    wordTemp.push_back(words[i]);
  }
  mindspore::MSTensor res = vectors->Lookup(wordTemp, true);
  EXPECT_MSTENSOR_EQ(res, expected);
}
