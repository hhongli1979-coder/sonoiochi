/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/audio/kernels/compute_deltas_op.h"

#include "minddata/dataset/core/client.h"
#include "common/common.h"
#include "utils/ms_utils.h"

using namespace mindspore::dataset;

class MindDataTestComputeDeltasOP : public UT::DatasetOpTesting {};

Status CreateRandomTensor(TensorPtr *output, const TensorShape &shape) {
  RETURN_IF_NOT_OK(Tensor::CreateEmpty(shape, DataType(DataType::DE_FLOAT32), output));

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dis(0.1, 10);
  auto generator = [&]() { return dis(gen); };
  auto start = (*output)->begin<float>();
  auto end = (*output)->end<float>();

  std::generate(start, end, generator);
  return Status::OK();
}

// 2.1.1 Tensor shape 验证
TEST_F(MindDataTestComputeDeltasOP, TestInvalidShapeTensor) {
  MS_LOG(INFO) << "Doing TestInvalidShapeTensor with ComposeTransforms.";

  std::shared_ptr<Tensor> input_tensor;

  CreateRandomTensor(&input_tensor, TensorShape{2, 3, 9, 10});  // 4D Tensor is invalid

  auto compute_delta_op = std::make_shared<ComputeDeltasOp>();
  TensorPtr output;
  Status rc = compute_delta_op->Compute(input_tensor, &output);
  EXPECT_FALSE(rc.IsOk());
}

// Eager 模式(001-003)

TEST_F(MindDataTestComputeDeltasOP, Level2_TestComputeDeltas001) {
  MS_LOG(INFO) << "The value in the win_length is 0.";
  std::shared_ptr<Tensor> input_tensor;

  CreateRandomTensor(&input_tensor, TensorShape{3, 10, 200});  // 3D Tensor is valid
  auto compute_delta_op = std::make_shared<ComputeDeltasOp>(/* win_length */ 0);
  TensorPtr output;
  Status rc = compute_delta_op->Compute(input_tensor, &output);
  EXPECT_FALSE(rc.IsOk());
}

TEST_F(MindDataTestComputeDeltasOP, Level2_TestComputeDeltas002) {
  MS_LOG(INFO) << "Parameters for ComputeDeltasOp is default . ";
  std::shared_ptr<Tensor> input_tensor;

  CreateRandomTensor(&input_tensor, TensorShape{3, 10, 200});  // 3D Tensor is valid
  auto compute_delta_op = std::make_shared<ComputeDeltasOp>();
  TensorPtr output;
  Status rc = compute_delta_op->Compute(input_tensor, &output);
  EXPECT_TRUE(rc.IsOk());
}

TEST_F(MindDataTestComputeDeltasOP, Level2_TestComputeDeltas003) {
  MS_LOG(INFO) << "Pad mode is BorderType::kReflect.";
  std::shared_ptr<Tensor> input_tensor;

  CreateRandomTensor(&input_tensor, TensorShape{10, 200});  // 2D Tensor is valid
  auto compute_delta_op = std::make_shared<ComputeDeltasOp>(/*win_length*/ 5, /*mode*/ BorderType::kReflect);
  TensorPtr output;
  Status rc = compute_delta_op->Compute(input_tensor, &output);
  EXPECT_TRUE(rc.IsOk());
}