/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/audio/kernels/spectrogram_op.h"
#include "common/common.h"
#include "utils/log_adapter.h"
#include "minddata/dataset/util/status.h"

#include <memory>
#include <vector>
#include <string>
#include <iostream>

using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::INFO;

class MindDataTestSpectrogramOp : public UT::Common {
    protected:
        MindDataTestSpectrogramOp() {};
};

TEST_F(MindDataTestSpectrogramOp, Test1) {
    MS_LOG(INFO) << "Doing TestSpectrogramOpPass1.";
    std::unique_ptr<SpectrogramOp> op (new SpectrogramOp());
    std::vector<double> input_(1000);
    for(int i=0;i<1000;i++){
      input_[i] = rand()%10;
    //  std::cout<<input_[i]<<std::endl;
    }
    std::shared_ptr<Tensor> test_output_tensor;
    std::shared_ptr<Tensor> test_input_tensor;

    Tensor::CreateFromVector(input_, TensorShape({ (long int)input_.size(),1}), &test_input_tensor);
    Status s = op->Compute(test_input_tensor, &test_output_tensor);
    EXPECT_TRUE(s.IsOk());

    ASSERT_TRUE(test_output_tensor->Rank() == 2);
    ASSERT_TRUE(test_output_tensor->type() == test_input_tensor->type());
    MS_LOG(DEBUG) << *test_output_tensor << std::endl;
     // 通过宏判断算子结果是否符合预期 EXPECT_EQ(actual, expected); }
}

TEST_F(MindDataTestSpectrogramOp, Test2) {
    MS_LOG(INFO) << "Doing TestSpectrogramOpPass2.";
    // 创建算子，执行相关功能 …
    int n_fft=512;
    int win_length=512;
    int hop_length=200;
    int pad=200;
    std::string window = "Kaiser";
    float power = 2;
    bool normalized = false;
    std::map<std::string, int64_t> wkwargs = {{"none",1}};
    std::unique_ptr<SpectrogramOp> op (new SpectrogramOp(n_fft,win_length,hop_length,pad,window,power,normalized,wkwargs));
    std::vector<double> input_(2000);
    for(int i=0;i<input_.size();i++){
      input_[i] = rand()%10;
    //  std::cout<<input_[i]<<std::endl;
    }
    std::shared_ptr<Tensor> test_output_tensor;
    std::shared_ptr<Tensor> test_input_tensor;

    Tensor::CreateFromVector(input_, TensorShape({ (long int)input_.size(),1}), &test_input_tensor);
    Status s = op->Compute(test_input_tensor, &test_output_tensor);
    EXPECT_TRUE(s.IsOk());

    ASSERT_TRUE(test_output_tensor->Rank() == 2);
    ASSERT_TRUE(test_output_tensor->type() == test_input_tensor->type());
    MS_LOG(DEBUG) << *test_output_tensor << std::endl;
     // 通过宏判断算子结果是否符合预期 EXPECT_EQ(actual, expected); }
}

TEST_F(MindDataTestSpectrogramOp, Test3) {
    MS_LOG(INFO) << "Doing TestSpectrogramOpPass3.";
    // 创建算子，执行相关功能 …
    int n_fft= -512;
    std::unique_ptr<SpectrogramOp> op (new SpectrogramOp(n_fft));
    std::vector<double> input_(2000);
    for(int i=0;i<input_.size();i++){
      input_[i] = rand()%10;
    //  std::cout<<input_[i]<<std::endl;
    }
    std::shared_ptr<Tensor> test_output_tensor;
    std::shared_ptr<Tensor> test_input_tensor;

    Tensor::CreateFromVector(input_, TensorShape({ (long int)input_.size(),1}), &test_input_tensor);
    Status s = op->Compute(test_input_tensor, &test_output_tensor);
    EXPECT_TRUE(s.IsOk());

    ASSERT_TRUE(test_output_tensor->Rank() == 2);
    ASSERT_TRUE(test_output_tensor->type() == test_input_tensor->type());
    MS_LOG(DEBUG) << *test_output_tensor << std::endl;
     // 通过宏判断算子结果是否符合预期 EXPECT_EQ(actual, expected); }
}
