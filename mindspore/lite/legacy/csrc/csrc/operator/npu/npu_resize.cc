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

#include "operator/npu/npu_resize.h"
#include "operator/npu/npu_op_common.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"

#include "schema_c/inner/op_generated.h"

namespace mindspore {
namespace predict_c {
NPUOpResize::NPUOpResize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : OpResize(inputs, outputs, opDef, ctx, desc) {
  auto params = opDef.attr_as_Resize();
  method = params->method();
  alignCorners = params->alignCorners();
  preserveAspectRatio = params->preserveAspectRatio();
  outHeight = params->newHeight();
  outWidth = params->newWidth();
  name = String(opDef.name()->c_str());
}

int NPUOpResize::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

int NPUOpResize::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

Unique_ptr<ge::Operator> NPUOpResize::GetNpuOp() { return geOp; }

void NPUOpResize::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  Vector<int32_t> data = {outHeight, outWidth};
  auto outSize = std::make_shared<ge::op::Const>(name + "_size");
  ge::TensorPtr outSizeTensor = std::make_shared<ge::Tensor>();
  ge::TensorDesc tensorDesc(ge::Shape({2}), ge::FORMAT_NCHW, ge::DT_INT32);
  outSizeTensor->SetTensorDesc(tensorDesc);
  outSizeTensor->SetData((uint8_t *)data.data(), data.size() * sizeof(int32_t));

  outSize->set_attr_value(outSizeTensor);
  npuInputs.push_back(outSize);

  if (method == ResizeMethod_BILINEAR) {
    auto npuOp = std::make_shared<ge::op::ResizeBilinear>(name);
    npuOp->set_attr_align_corners(alignCorners);
    npuOp->set_input_x(*geInputs[0]);
    npuOp->set_input_size(*outSize);
    geOp = npuOp;
  } else {
    auto npuOp = std::make_shared<ge::op::ResizeNearestNeighbor>(name);
    npuOp->set_attr_align_corners(alignCorners);
    npuOp->set_input_image(*geInputs[0]);
    npuOp->set_input_size(*outSize);
    geOp = npuOp;
  }

  return;
}

OpBase *NPUResizeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto *op = new (std::nothrow) NPUOpResize(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new op return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kNPU, OpT_Resize, NPUResizeCreate)
}  // namespace predict_c
}  // namespace mindspore