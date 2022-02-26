/**
 * Copyright 2019，2022 Huawei Technologies Co., Ltd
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
#include "common/cvop_common.h"
#include "minddata/dataset/kernels/image/resize_op.h"
#include "utils/log_adapter.h"

using namespace mindspore::dataset;
using mindspore::MsLogLevel::INFO;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::LogStream;

class MindDataTestResizeOp : public UT::CVOP::CVOpCommon {
 public:
  MindDataTestResizeOp() : CVOpCommon() {}
};

TEST_F(MindDataTestResizeOp, TestOp) {
  MS_LOG(INFO) << "Doing testResize";
  // Resizing with a factor of 0.5
  TensorShape s = input_tensor_->shape();
  int output_w = 0.5 * s[0];
  int output_h = (s[0] * output_w) / s[1];
  std::shared_ptr<Tensor> output_tensor;
  // Resizing
  std::unique_ptr<ResizeOp> op(new ResizeOp(output_h, output_w));
  Status st = op->Compute(input_tensor_, &output_tensor);
  EXPECT_TRUE(st.IsOk());
  CheckImageShapeAndData(output_tensor, kResizeBilinear);
  MS_LOG(INFO) << "testResize end.";
}

/// Feature: Test ResizeOp in cpp transformations with 4 dimension input
/// Description: Input tensor with 4 dimension input
/// Expectation: success
TEST_F(MindDataTestResizeOp, TestOpVideo) {
  MS_LOG(INFO) << "Doing TestResizeOp::TestOpVideo.";
  // Resizing with high dimension input
  // construct a fake 4 dimension data
  std::shared_ptr<Tensor> input_tensor_cp;
  Tensor::CreateFromTensor(input_tensor_, &input_tensor_cp);
  TensorRow tensor_list;
  tensor_list.push_back(input_tensor_cp);
  tensor_list.push_back(input_tensor_cp);

  TensorShape shape = input_tensor_cp->shape();
  std::shared_ptr<Tensor> input_4d;
  Tensor::CreateEmpty(TensorShape({2, shape[0], shape[1], 3}), tensor_list[0]->type(), &input_4d);

  // insert 3D tensor into input_4d
  for (dsize_t i = 0; i < tensor_list.size(); i++) {
    // insert 2d image tensor into row NO.i, actually replace
    input_4d->InsertTensor({i}, tensor_list[i], true);
  }
  TensorShape s_two = input_4d->shape();
  int output_w_two = 0.5 * s_two[1];
  int output_h_two = (s_two[1] * output_w_two) / s_two[2];
  std::shared_ptr<Tensor> output_tensor_two;
  // Resizing
  std::unique_ptr<ResizeOp> op_two = std::make_unique<ResizeOp>(output_h_two, output_w_two);
  Status st_two = op_two->Compute(input_4d, &output_tensor_two);
  EXPECT_TRUE(st_two.IsOk());
  MS_LOG(INFO) << "testResize end.";
}
