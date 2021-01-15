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

#include "minddata/dataset/include/execute.h"
#include "minddata/dataset/include/de_tensor.h"
#include "minddata/dataset/include/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#ifndef ENABLE_ANDROID
#include "utils/log_adapter.h"
#else
#include "mindspore/lite/src/common/log_adapter.h"
#endif

namespace mindspore {
namespace dataset {

Execute::Execute(std::shared_ptr<TensorOperation> op) { ops_.emplace_back(std::move(op)); }

Execute::Execute(std::vector<std::shared_ptr<TensorOperation>> ops) : ops_(std::move(ops)) {}

std::shared_ptr<mindspore::MSTensor> Execute::operator()(std::shared_ptr<mindspore::MSTensor> input) {
  // Validate input tensor
  if (input == nullptr) {
    MS_LOG(ERROR) << "Input Tensor should not be null";
  }

  // Validate and build runtime ops
  std::vector<std::shared_ptr<TensorOp>> transforms;
  if (ops_.empty()) {
    MS_LOG(ERROR) << "Input TensorOperation should be provided";
    return nullptr;
  }
  for (int32_t i = 0; i < ops_.size(); i++) {
    if (ops_[i] == nullptr) {
      MS_LOG(ERROR) << "Input TensorOperation[" << i << "] is null";
      return nullptr;
    }
    Status rc = ops_[i]->ValidateParams();
    if (rc.IsError()) {
      MS_LOG(ERROR) << "Validate TransformOp failed:" << rc;
      return nullptr;
    }
    transforms.emplace_back(std::move(ops_[i]->Build()));
  }

  // Convert mindspore::Tensor to dataset::Tensor
  std::shared_ptr<dataset::Tensor> de_tensor;
  dataset::Tensor::CreateFromMemory(dataset::TensorShape(input->Shape()), DETensor::ToDEType(input->DataType()),
                                    (const uchar *)(input->Data().get()), &de_tensor);

  // Apply transforms on tensor
  for (auto &t : transforms) {
    std::shared_ptr<dataset::Tensor> de_output;
    Status rc = t->Compute(de_tensor, &de_output);

    // check execution failed
    if (rc.IsError()) {
      MS_LOG(ERROR) << "Operation execution failed : " << rc.ToString();
      return nullptr;
    }

    // For next transform
    de_tensor = std::move(de_output);
  }

  // Convert dataset::Tensor to mindspore::Tensor
  if (!de_tensor->HasData()) {
    MS_LOG(ERROR) << "Apply transform failed, output tensor has no data";
    return nullptr;
  }
  auto output = std::make_shared<mindspore::MSTensor>(std::make_shared<DETensor>(de_tensor));
  return output;
}

}  // namespace dataset
}  // namespace mindspore
