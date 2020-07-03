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

#include "npu_concat.h"
//#include "fp32/concat_fp32.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "csrc/operator/cpu/uint8/concat_uint8.h"
#include "csrc/operator/cpu/creator/concat.h"
#include "npu_op_common.h"

namespace mindspore {
namespace predict_c {
NPUOpConcat::NPUOpConcat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  auto concatParam = opDef.attr_as_Concat();
  MS_ASSERT(concatParam != nullptr);
  axis = concatParam->axis();
  if (axis < 0) {
    axis += inputs.front()->GetNDim();
  }
  name = opDef.name()->data();
}

int NPUOpConcat::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (outputs.size() != kConcatOutputNum) {
    MS_LOGE("The number of output for concat must be %u", kConcatOutputNum);
    return RET_ERROR;
  }

  auto dataType = inputs.front()->GetDataType();

  auto in0Shape = inputs.front()->GetDims();
  for (auto tensor : inputs) {
    if (tensor == nullptr) {
      MS_LOGE("input is nullptr");
      return RET_ERROR;
    }
    if (tensor->GetDataType() != dataType) {
      MS_LOGE("All inputs of concat should have same dataType");
      return RET_ERROR;
    }
    if (tensor->GetNDim() != in0Shape.size()) {
      MS_LOGE("All inputs of concat should have same dimNumber");
      return RET_ERROR;
    }
  }

  Vector<int64_t> outputShape(in0Shape);
  long outputAxisDim = 0;
  for (auto tensor : inputs) {
    for (size_t i = 0; i < in0Shape.size(); i++) {
      if (i == axis) {
        outputAxisDim += tensor->GetDims().at(i);
        continue;
      }
      if (tensor->GetDims().at(i) != in0Shape.at(i)) {
        MS_LOGE("Concat should have same dim expect axis");
        return RET_ERROR;
      }
    }
  }

  outputShape[axis] = outputAxisDim;
  outputs.front()->SetDims(outputShape);
  outputs.front()->SetFormat(inputs.front()->GetFormat());
  outputs.front()->SetDataType(dataType);
  return RET_OK;
}

int NPUOpConcat::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_ERROR;
}

int NPUOpConcat::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_OK;
}

int NPUOpConcat::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return 0; }

void NPUOpConcat::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const Vector<Unique_ptr<ge::Operator>> &geInputs)  {
  inputsNum = geInputs.size();
  geInputs_.resize(inputsNum);
  geConcat = std::make_shared<ge::op::Concat>(name);
  geConcat->set_attr_axis(axis);
#if USE_HIAI_DDK
  geConcat->set_attr_N(inputsNum);
#endif
  geConcat->create_dynamic_input_x(geInputs.size());

  for (int i = 0; i < inputsNum; ++i) {
    geConcat->set_dynamic_input_x(i + 1, *geInputs[i]);
    geInputs_[i] = geInputs[i];
  }
  return;
}

OpBase *NPUConcatCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto op = new (std::nothrow) NPUOpConcat(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new NPUOpConcat return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("NPUOpConcat InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("NPUOpConcat Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kNPU, OpT_Concat, NPUConcatCreate)
}  // namespace predict_c
}  // namespace mindspore
