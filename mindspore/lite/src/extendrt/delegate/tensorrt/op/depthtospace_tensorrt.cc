/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/extendrt/delegate/tensorrt/op/depthtospace_tensorrt.h"
#include <numeric>
#include "src/extendrt/delegate/tensorrt/tensorrt_utils.h"
#include "ops/depth_to_space.h"

namespace mindspore::lite {
int DepthToSpaceTensorRT::IsSupport(const BaseOperatorPtr &base_operator, const std::vector<TensorInfo> &in_tensors,
                                    const std::vector<TensorInfo> &out_tensors) {
  if (in_tensors.size() != 1 || out_tensors.size() != 1) {
    MS_LOG(ERROR) << "Unsupported input tensor size, size is " << in_tensors.size() << " : " << op_name_;
    return RET_ERROR;
  }
  return RET_OK;
}

int DepthToSpaceTensorRT::AddInnerOp(TensorRTContext *ctx) {
  auto input0 = input(ctx, 0).trt_tensor_;
  auto op = AsOps<ops::DepthToSpace>();
  if (op == nullptr) {
    MS_LOG(ERROR) << "op action convert failed";
    return RET_ERROR;
  }
  int block_size = op->get_block_size();
  auto BS = ctx->ConvertTo1DTensor(block_size);
  auto N = ShapeIndex(ctx, input0, 0);
  auto C = ShapeIndex(ctx, input0, 1);
  auto H = ShapeIndex(ctx, input0, 2);
  auto W = ShapeIndex(ctx, input0, 3);

  auto nC = Div(ctx, Div(ctx, C, BS), BS);

  auto mode = op->get_mode();
  std::vector<nvinfer1::ITensor *> concat_input;

  if (mode == "CRD") {
    concat_input = {N, nC, BS, BS, H, W};
  } else {
    concat_input = {N, BS, BS, nC, H, W};
  }

  auto first_shape =
    ctx->network()->addConcatenation(concat_input.data(), static_cast<int>(concat_input.size()))->getOutput(0);
  auto shuffle_layer = ctx->network()->addShuffle(*input0);
  shuffle_layer->setInput(1, *first_shape);

  if (mode == "CRD") {
    shuffle_layer->setSecondTranspose(nvinfer1::Permutation{0, 1, 4, 2, 5, 3});
  } else {
    shuffle_layer->setSecondTranspose(nvinfer1::Permutation{0, 3, 4, 1, 5, 2});
  }

  auto out_tensor = shuffle_layer->getOutput(0);

  auto nH = Mul(ctx, H, BS);
  auto nW = Mul(ctx, W, BS);
  std::vector<nvinfer1::ITensor *> concat_input2 = {N, nC, nH, nW};
  auto final_shape =
    ctx->network()->addConcatenation(concat_input2.data(), static_cast<int>(concat_input2.size()))->getOutput(0);
  shuffle_layer = ctx->network()->addShuffle(*out_tensor);
  shuffle_layer->setInput(1, *final_shape);
  out_tensor = shuffle_layer->getOutput(0);

  ctx->RegisterTensor(ITensorHelper{out_tensor, Format::NCHW, true}, out_tensors_[0].Name());
  this->layer_ = shuffle_layer;
  return RET_OK;
}
REGISTER_TENSORRT_CREATOR(ops::kNameDepthToSpace, DepthToSpaceTensorRT)
}  // namespace mindspore::lite
