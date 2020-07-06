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

#include "convolution_1x1.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
Convolution1x1::Convolution1x1(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpConv(inputs, outputs, opDef, ctx, desc) {}

Convolution1x1::~Convolution1x1() {
  if (inWeight != nullptr) {
    delete inWeight;
    inWeight = nullptr;
  }
  if (inBias != nullptr) {
    delete inBias;
    inBias = nullptr;
  }

  if (bPreTrans) {
    if (inInput != nullptr) {
      delete inInput;
      inInput = nullptr;
    }
    if (inOutput != nullptr) {
      delete inOutput;
      inOutput = nullptr;
    }
  }
}

int Convolution1x1::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (bPreTrans) {
    if (inInput != nullptr) {
      delete inInput;
      inInput = nullptr;
    }
    if (inOutput != nullptr) {
      delete inOutput;
      inOutput = nullptr;
    }
  }

  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Conv1x1 Init base failed, error: %d", ret);
    return RET_ERROR;
  }

  InitParms();

  ret = InitInTensor();
  if (ret != RET_OK) {
    MS_LOGE("Conv1x1 Init InTensor failed, error: %d", ret);
    return RET_ERROR;
  }

  return RET_OK;
}

int Convolution1x1::InitInTensor() {
  if (!bPreTrans) {
    return RET_OK;
  }

  Vector<int64_t> dimsIn = {inputC4, outSize, 4};
  inInput = new Tensor(DataType_DT_FLOAT, dimsIn, Format_NCHW, nullptr);
  if (inInput == nullptr) {
    MS_LOGE("Init inInput tensor failed");
    return RET_ERROR;
  }
  auto ret = inInput->MallocData();
  if (ret != RET_OK) {
    MS_LOGE("Malloc inInput tensor data failed, error: %d", ret);
    return RET_ERROR;
  }

  Vector<int64_t> dimsOut = {outputC4, outSize, 4};
  inOutput = new Tensor(DataType_DT_FLOAT, dimsOut, Format_NCHW, nullptr);
  if (inOutput == nullptr) {
    MS_LOGE("Init inOutput tensor failed");
    return RET_ERROR;
  }
  ret = inOutput->MallocData();
  if (ret != RET_OK) {
    MS_LOGE("Malloc inOutput tensor data failed, error: %d", ret);
    return RET_ERROR;
  }

  return RET_OK;
}

int Convolution1x1::InitBiasWeight(const Vector<Tensor *> &inputs) {
  if (inputs.empty()) {
    MS_LOGE("Input tensors are empty!");
    return RET_ERROR;
  }

  inBias = MallocBias(inputs, {outputC4, 4});
  if (inBias == nullptr) {
    MS_LOGE("Init bias tensor failed, error");
    return RET_ERROR;
  }

  auto weightDataSize = weight->GetElementSize();
  auto weightCalSize = (int)weightDataSize / outputChannel;
  Vector<int64_t> dims = {UP_DIV(outputChannel, 4), UP_DIV(weightCalSize, 4), 16};

  inWeight = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, nullptr);
  auto ret = inWeight->MallocData();
  if (ret != RET_OK) {
    MS_LOGE("Init inWeight tensor failed, error");
    return RET_ERROR;
  }

  Unique_ptr<Tensor> tmpWeight(new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, nullptr));
  ret = tmpWeight->MallocData();
  if (ret != RET_OK) {
    MS_LOGE("Init tmpWeight tensor failed, error");
    return RET_ERROR;
  }

  (void)memset((float *)inWeight->GetData(), 0, inWeight->GetDataSize());

  ConvBase::reorderWeight((float *)inWeight->GetData(), (float *)weight->GetData(), weightCalSize, outputChannel, 1,
                          (float *)tmpWeight->GetData());
  return RET_OK;
}

void Convolution1x1::InitParms() {
  outSize = outputWidth * outputHeight;
  inSize = inputWidth * inputHeight;
  calMaxRec = 5;
  bPreTrans = (input->Batch() > 1) || (!(padW == 0 && padH == 0 && strideH == 1 && strideW == 1));
  bCalByOut = outSize > CALSTEP_SLIDE * 8 * threadCount && outSize > outputC4;

  if (bCalByOut) {
    calStep = UP_DIV(outSize, threadCount);
  } else {
    threadCount = (threadCount < outputC4) ? threadCount : outputC4;
    calStep = UP_DIV(outputC4, threadCount);
  }
}

int Convolution1x1::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Conv1x1 Init base failed, error: %d", ret);
    return RET_ERROR;
  }

  InitParms();

  ret = InitBiasWeight(inputs);
  if (ret != RET_OK) {
    MS_LOGE("Conv1x1 Init bias weight failed, error: %d", ret);
    return RET_ERROR;
  }

  ret = InitInTensor();
  if (ret != RET_OK) {
    MS_LOGE("Conv1x1 Init InTensor failed, error: %d", ret);
    return RET_ERROR;
  }
  GetWeight(inputs)->ResetData();
  return RET_OK;
}

int Convolution1x1::DoPreInputTrans(const float *srcInputPtr, float *inputPtr) const {
  int startH, endH, startW, endW;
  for (startH = 0; startH * strideH - padH < 0; ++startH) {
  }
  for (endH = outputHeight - 1; endH * strideH - padH >= inputHeight; --endH) {
  }
  for (startW = 0; startW * strideW - padW < 0; ++startW) {
  }
  for (endW = outputWidth - 1; endW * strideW - padW >= inputHeight; --endW) {
  }

  auto sizeH = endH - startH + 1;
  auto sizeW = endW - startW + 1;

  auto postStartH = startH * strideH - padH;
  auto postStartW = startW * strideW - padW;

  auto dstStride = 4;
  auto srcStride = strideW * 4;

  for (int wStep = 0; wStep < inputC4; wStep++) {
    auto dstPtrW = inputPtr + 4 * (startW + wStep * outSize + startH * outputWidth);
    auto srcPtrW = srcInputPtr + 4 * (postStartW + wStep * inSize + postStartH * inputWidth);
    for (int hStep = 0; hStep < sizeH; hStep++) {
      auto dstPtrH = dstPtrW + hStep * outputWidth * 4;
      auto srcPtrH = srcPtrW + hStep * strideH * inputWidth * 4;
      MSCopyC4WithStride(srcPtrH, dstPtrH, srcStride, dstStride, sizeW);
    }
  }
  return RET_OK;
}

int Convolution1x1::PreInputTrans() {
  if (!bPreTrans) {
    return RET_OK;
  }

  auto srcInputPtr = inputPtr;
  inputPtr = (float *)inInput->GetData();
  outputPtr = (float *)inOutput->GetData();

  if (padW == 0 && padH == 0 && strideH == 1 && strideW == 1) {
    (void)memcpy(inputPtr,  srcInputPtr, inInput->GetDataSize());
  } else {
    (void)memset(inputPtr, 0, inInput->GetDataSize());
    DoPreInputTrans(srcInputPtr, inputPtr);
  }
  return RET_OK;
}

int Convolution1x1::DoExecuteByOutSizeByCalStep(int startPos) {
  int planeEnd = (startPos + calStep) < outSize ? (startPos + calStep) : outSize;
  int planeSize = planeEnd - startPos;

  if (planeSize <= 0) {
    return RET_OK;
  }
  Unique_ptr<MatrixMultiply> matrixMul(new MatrixMultiply(calMaxRec));

  Unique_ptr<Tensor> tmpInput(new Tensor(DataType_DT_FLOAT, {inputC4, planeSize, 4}, Format_NCHW, nullptr));
  tmpInput->SetData(inputPtr + 4 * startPos);
  tmpInput->SetStride(0, (int64_t)outSize * 4);

  Unique_ptr<Tensor> tmpOutput(new Tensor(DataType_DT_FLOAT, {outputC4, planeSize, 4}, Format_NCHW, nullptr));
  tmpOutput->SetData(outputPtr + 4 * startPos);
  tmpOutput->SetStride(0, (int64_t)outSize * 4);

  matrixMul->doMatrixMultiplication(tmpInput.get(), inWeight, tmpOutput.get(), false);

  auto dstDataPtr = (float *)tmpOutput->GetData();
  auto biasDataPtr = (float *)inBias->GetData();
  auto stride = tmpOutput->Stride(0);
  for (int step = 0; step < outputC4; step++) {
    auto dstPtr = dstDataPtr + stride * step;
    auto biasPtr = biasDataPtr + 4 * step;
    postFunction(dstPtr, biasPtr, planeSize, 1);
  }

  tmpInput->SetData(nullptr);
  tmpOutput->SetData(nullptr);

  return RET_OK;
}

int Convolution1x1::DoExecuteByocC4SizeByCalStep(int startPos) {
  int endPos = (startPos + calStep) < outputC4 ? (startPos + calStep) : outputC4;
  int ocSize = endPos - startPos;
  if (ocSize <= 0) {
    return RET_OK;
  }

  std::unique_ptr<MatrixMultiply> matrixMul(new MatrixMultiply(calMaxRec));

  Unique_ptr<Tensor> tmpInput(new Tensor(DataType_DT_FLOAT, {inputC4, outSize, 4}, Format_NCHW, nullptr));
  tmpInput->SetData(inputPtr);

  Unique_ptr<Tensor> tmpOutput(new Tensor(DataType_DT_FLOAT, {ocSize, outSize, 4}, Format_NCHW, nullptr));
  tmpOutput->SetData(outputPtr + 4 * outSize * startPos);

  Unique_ptr<Tensor> tmpWeight(new Tensor(DataType_DT_FLOAT, {ocSize, inputC4, 16}, Format_NCHW, nullptr));
  tmpWeight->SetData((float *)inWeight->GetData() + 16 * inputC4 * startPos);

  matrixMul->doMatrixMultiplication(tmpInput.get(), tmpWeight.get(), tmpOutput.get(), false);

  auto dstDataPtr = (float *)tmpOutput->GetData();
  auto biasDataPtr = (float *)inBias->GetData() + startPos * 4;
  postFunction(dstDataPtr, biasDataPtr, outSize, ocSize);

  tmpInput->SetData(nullptr);
  tmpOutput->SetData(nullptr);
  tmpWeight->SetData(nullptr);
  return RET_OK;
}

int Convolution1x1::DoExecute(int taskId) {
  int calStart = taskId * calStep;

  if (bCalByOut) {
    DoExecuteByOutSizeByCalStep(calStart);
  } else {
    DoExecuteByocC4SizeByCalStep(calStart);
  }

  return RET_OK;
}

int Convolution1x1Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto conv = (Convolution1x1 *)cdata;
  auto ret = conv->DoExecute(task_id);
  if (ret != RET_OK) {
    MS_LOGE("in Convolution1x1Run DoExecute failed, error:%d", ret);
    return RET_ERROR;
  }
  return RET_OK;
}

int Convolution1x1::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs);

  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    inputPtr = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
    outputPtr = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    auto ret = PreInputTrans();
    if (ret != RET_OK) {
      MS_LOGE("PreInputTrans error %d", ret);
      return ret;
    }

    ret = LiteBackendParallelLaunch(Convolution1x1Run, this, threadCount);
    if (ret != RET_OK) {
      MS_LOGE("in Convolution1x1 Execute LiteBackendParallelLaunch failed, error:%d", ret);
      return ret;
    }

    if (bPreTrans) {
      auto StepLen = output->GetDataSize() / output->Batch();
      auto tmpDst = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
      auto tmpSrc = (float *)inOutput->GetData();
      (void)memcpy(tmpDst, tmpSrc, StepLen);
    }
  }

  auto ret = PostExecute(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("in Convolution1x1 Execute PostExecute failed, error:%d", ret);
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
