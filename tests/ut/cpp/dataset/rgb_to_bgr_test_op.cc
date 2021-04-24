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

#include <opencv2/imgcodecs.hpp>
#include "common/common.h"
#include "common/cvop_common.h"
#include "minddata/dataset/kernels/image/rgb_to_bgr_op.h"
#include "minddata/dataset/core/cv_tensor.h"
#include "utils/log_adapter.h"
#include <iostream>
using namespace std;
using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::INFO;

class MindDataTestRgbToBgrOp : public UT::CVOP::CVOpCommon {
 protected:
  MindDataTestRgbToBgrOp() : CVOpCommon() {}

  std::shared_ptr<Tensor> output_tensor_;
};

TEST_F(MindDataTestRgbToBgrOp, TestOp1) {
  MS_LOG(INFO) << "Doing testRGBA2BGR.";
  std::unique_ptr<RgbToBgrOp> op(new RgbToBgrOp());
  EXPECT_TRUE(op->OneToOne());
  // prepare rgb channel image
  cv::Mat rgb_image;
  // First create the image
  cv::cvtColor(raw_cv_image_, rgb_image, cv::COLOR_BGR2RGB);
  std::vector<cv::Mat> channels(3);
  cv::split(rgb_image, channels);
  cv::merge(channels, rgb_image);
  // create new tensor to test conversion
  std::shared_ptr<Tensor> rgb_input;
  std::shared_ptr<CVTensor> input_cv_tensor;
  CVTensor::CreateFromMat(rgb_image, &input_cv_tensor);
  rgb_input = std::dynamic_pointer_cast<Tensor>(input_cv_tensor);

  Status s = op->Compute(rgb_input, &output_tensor_);
  size_t actual = 0;
  if (s == Status::OK()) {
    actual = output_tensor_->shape()[0] * output_tensor_->shape()[1] * output_tensor_->shape()[2];
  }
  EXPECT_EQ(actual, input_tensor_->shape()[0] * input_tensor_->shape()[1] * input_tensor_->shape()[2]);
  EXPECT_EQ(s, Status::OK());
}
