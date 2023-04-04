/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "src/extendrt/delegate/tensorrt/op/assign_tensorrt.h"
#include <cuda_runtime.h>
#include <numeric>
#include <memory>
#include <functional>
#include "ops/assign.h"
#include "ops/tensor_copy.h"

namespace mindspore::lite {
int AssignTensorRT::IsSupport(const BaseOperatorPtr &base_operator, const std::vector<TensorInfo> &in_tensors,
                              const std::vector<TensorInfo> &out_tensors) {
  return RET_OK;
}

int AssignTensorRT::AddInnerOp(TensorRTContext *ctx) {
  nvinfer1::ITensor *cast_out = input(ctx, 0).trt_tensor_;
  ctx->RegisterTensor(ITensorHelper{cast_out}, out_tensors_[0].Name());
  return RET_OK;
}
REGISTER_TENSORRT_CREATOR(ops::kNameAssign, AssignTensorRT)
REGISTER_TENSORRT_CREATOR(ops::kNameTensorMove, AssignTensorRT)
}  // namespace mindspore::lite
