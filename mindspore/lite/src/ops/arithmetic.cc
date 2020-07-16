/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "src/ops/ops.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "src/ir/tensor.h"

namespace mindspore::lite {
int Arithmetic::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const {
  if (inputs_.size() != kDoubleNum) {
    MS_LOG(ERROR) << "The number of input must be " << kDoubleNum;
    return RET_INPUT_TENSOR_ERROR;
  }
  if (outputs_.size() != kSingleNum) {
    MS_LOG(ERROR) << "The number of output must be " << kSingleNum;
    return RET_INPUT_TENSOR_ERROR;
  }
  auto input0 = inputs_.front();
  MS_EXCEPTION_IF_NULL(input0);
  auto input1 = inputs_.front();
  MS_EXCEPTION_IF_NULL(input1);
  auto output = outputs_.front();
  MS_EXCEPTION_IF_NULL(output);

  auto input_shape0 = input0->shape();
  auto input_shape1 = input1->shape();

  std::vector<int> in_shape0;
  std::vector<int> in_shape1;
  std::vector<int> out_shape;
  in_shape0.resize(5);
  in_shape1.resize(5);
  out_shape.resize(5);

  int ndim = input_shape0.size();
  if (input_shape0.size() < input_shape1.size()) {
    ndim = input_shape1.size();
    auto fill_dim_num = input_shape1.size() - input_shape0.size();
    int j = 0;
    for (int i = 0; i < input_shape1.size(); i++) {
      if (i < fill_dim_num) {
        in_shape0[i] = 1;
      } else {
        in_shape0[i] = input_shape0[j++];
      }
      in_shape1[i] = input_shape1[i];
    }
  } else if (input_shape0.size() > input_shape1.size()) {
    ndim = input_shape0.size();
    auto fill_dim_num = input_shape0.size() - input_shape1.size();
    int j = 0;
    for (int i = 0; i < input_shape0.size(); i++) {
      if (i < fill_dim_num) {
        in_shape1[i] = 1;
      } else {
        in_shape1[i] = input_shape1[j++];
      }
      in_shape0[i] = input_shape0[i];
    }
  } else {
    for (int i = 0; i < input_shape0.size(); i++) {
      in_shape1[i] = input_shape1[i];
      in_shape0[i] = input_shape0[i];
    }
  }

  // bool broadcasting = false;
  std::vector<int> output_shape;
  for (size_t i = 0; i < ndim; i++) {
    if (in_shape0[i] != in_shape1[i]) {
      if (in_shape0[i] == 1) {
        out_shape[i] = in_shape1[i];
      } else if (in_shape1[i] == 1) {
        out_shape[i] = in_shape0[i];
      } else {
        MS_LOG(ERROR) << "shapes of input tensors can not be broadCasted";
        return -1;
      }
    } else {
      out_shape[i] = in_shape0[i];
    }
    output_shape.push_back(out_shape[i]);
  }

  output->set_shape(output_shape);
  output->set_data_type(input0->data_type());
  return RET_OK;
}
}  // namespace mindspore::lite
