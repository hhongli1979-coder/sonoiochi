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

#include "reverse_sequence.h"
#include "csrc/op_registry.h"
#include "common_c/utils.h"

namespace mindspore {
namespace predict_c {
OpReverseSequence::OpReverseSequence(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                     const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpReverseSequence");
  auto reverseParam = opDef.attr_as_ReverseSequence();
  MS_ASSERT(reverseParam != nullptr);

  seqAxis = reverseParam->seqAxis();
  batchAxis = reverseParam->batchAxis();
}

int OpReverseSequence::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kReverseSequenceInputNum) {
    MS_LOGE("OpReverseSequence should has %d inputs, actual : %zu", kReverseSequenceInputNum, inputs.size());
    return RET_ERROR;
  }
  auto &inTensor = inputs.at(0);
  MS_ASSERT(inTensor != nullptr);
  auto &outTensor = outputs.at(0);
  MS_ASSERT(outTensor != nullptr);

  outTensor->SetDataType(inTensor->GetDataType());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDims(inTensor->GetDims());

  return RET_OK;
}

int OpReverseSequence::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (seqAxis == batchAxis) {
    MS_LOGE("ReverseSequence seqAxis and batchAxis can't be equal.");
    return RET_ERROR;
  }

  int minAxis = batchAxis;
  int maxAxis = seqAxis;
  if (minAxis > maxAxis) {
    auto temp = maxAxis;
    maxAxis = minAxis;
    minAxis = temp;
  }

  area = inputs[0]->Stride(maxAxis);  // copy len one time

  outerCount = 1;
  for (int i = 0; i < minAxis; i++) {
    outerCount *= inputs[0]->GetDims()[i];
  }

  outerStride = 1;
  for (int i = minAxis; i < inputs[0]->GetDims().size(); i++) {
    outerStride *= inputs[0]->GetDims()[i];
  }

  innerCount = 1;
  for (int i = minAxis + 1; i < maxAxis; i++) {
    innerCount *= inputs[0]->GetDims()[i];
  }

  innerStride = 1;
  for (int i = maxAxis; i < inputs[0]->GetDims().size(); i++) {
    innerStride *= inputs[0]->GetDims()[i];
  }

  return RET_OK;
}

int OpReverseSequence::GetSeqLength(const Tensor *input1, int32_t limit, int num) {
  auto lengthTensor = input1;
  auto size = lengthTensor->GetElementSize();
  if (size != num) {
    MS_LOGE("ReverseSequence seq_length should equal the input's batch_axis shape.");
    return RET_ERROR;
  }

  MS_ASSERT(lengthTensor->GetData() != nullptr);
  switch (lengthTensor->GetDataType()) {
    case DataType_DT_INT8: {
      auto data = reinterpret_cast<int8_t *>(lengthTensor->GetData());
      for (size_t i = 0; i < size; i++) {
        seqLengths.push_back((int32_t)data[i]);
      }
    } break;
    case DataType_DT_FLOAT: {
      auto data = reinterpret_cast<float *>(lengthTensor->GetData());
      for (size_t i = 0; i < size; i++) {
        seqLengths.push_back((int32_t)data[i]);
      }
    } break;
    case DataType_DT_INT32: {
      auto data = reinterpret_cast<int32_t *>(lengthTensor->GetData());
      for (size_t i = 0; i < size; i++) {
        seqLengths.push_back(data[i]);
      }
    } break;
    default: {
      MS_LOGE("ReverseSequence seq_length tensor has unsupported dataType: %d", lengthTensor->GetDataType());
      return RET_ERROR;
    }
  }

  for (int i = 0; i < seqLengths.size(); i++) {
    if (seqLengths[i] > limit) {
      MS_LOGE("Element of reverse sequence's seq_length can't be bigger than the input's seq_axis shape.");
      return RET_ERROR;
    }
  }
  return RET_OK;
}

template <typename T>
int OpReverseSequence::ReverseSequenceRun(const Tensor *input, const Tensor *output) {
  (void)memcpy(output->GetData(), input->GetData(), input->GetElementSize() * sizeof(T));

  auto batchSize = input->GetDims()[batchAxis];
  auto srcPtr = static_cast<T *>(input->GetData());
  auto dstPtr = static_cast<T *>(output->GetData());

  for (int o = 0; o < outerCount; o++) {
    const auto in = srcPtr + o * outerStride;
    auto out = dstPtr + o * outerStride;
    for (int batch = 0; batch < batchSize; batch++) {
      auto seq = seqLengths[batch];
      const auto inputBatch = in + batch * input->Stride(batchAxis);
      auto outputBatch = out + batch * output->Stride(batchAxis);
      for (int s = 0; s < seq; ++s) {
        const auto inputP = inputBatch + (seq - s - 1) * input->Stride(seqAxis);
        auto outputP = outputBatch + s * output->Stride(seqAxis);

        for (int m = 0; m < innerCount; ++m) {
          const auto srcM = inputP + m * innerStride;
          auto dstM = outputP + m * innerStride;

          ::memcpy(dstM, srcM, area * sizeof(T));
        }
      }
    }
  }
  return RET_OK;
}

int OpReverseSequence::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto curFormat = inputs[0]->GetFormat();
  // Only support Nhwc format for tensorflow
  auto ret = PreExecute(inputs, outputs, Format_NHWC);
  if (ret != RET_OK) {
    MS_LOGE("OpReverseSequence PreExecute failed.");
  }
  auto input = inputs[0];
  auto output = outputs[0];

  // Get Seq Lengths from second input tensor.
  GetSeqLength(inputs[1], input->GetDims()[seqAxis], input->GetDims()[batchAxis]);

  switch (input->GetDataType()) {
    case DataType_DT_UINT8: {
      ReverseSequenceRun<uint8_t>(input, output);
    } break;
    case DataType_DT_INT32: {
      ReverseSequenceRun<int32_t>(input, output);
    } break;
    case DataType_DT_FLOAT: {
      ReverseSequenceRun<float>(input, output);
    } break;
    case DataType_DT_INT8: {
      ReverseSequenceRun<int8_t>(input, output);
    } break;
    case DataType_DT_UINT32: {
      ReverseSequenceRun<uint32_t>(input, output);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", input->GetDataType());
      return RET_ERROR;
    }
  }

  ret = PostExecute(inputs, outputs, curFormat);
  if (ret != RET_OK) {
    MS_LOGE("OpReverseSequence PostExecute failed.");
  }

  return RET_OK;
}

OpBase *ReverseSequenceCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                              const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpReverseSequence> op(new (std::nothrow) OpReverseSequence(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new OpReverseSequence return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReverseSequence InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReverseSequence Init Failed");
    return nullptr;
  }
  return op.release();
}

REG_OP(kCPU, OpT_ReverseSequence, ReverseSequenceCreate)
}  // namespace predict_c
}  // namespace mindspore
