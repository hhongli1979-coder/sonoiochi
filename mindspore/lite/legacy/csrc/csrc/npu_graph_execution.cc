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

#ifdef USE_HIAI_DDK
#include <memory>

#include <map>
#include "cinclude/ms_collection.h"
#include <iostream>
#include "csrc/npu_graph_execution.h"

using namespace Vector;
using namespace Unique_ptr;
using namespace hiai::AiModelDescription;
using namespace hiai::MemBuffer;
using namespace hiai::AiModelBuilder;
namespace mindspore {
namespace predict_c {
NPUGraphExecution::NPUGraphExecution(const char *modelBuf, size_t size, const InnerContext *ctx)
    : GraphExecution(ctx), ctx_(ctx->deviceCtx.npuCtx) {
  clientSync_ = LoadModelSync(modelBuf, size);
}

NPUGraphExecution::~NPUGraphExecution() {
  for (auto output : outputTensors) {
    delete output;
  }
  outputTensors.clear();
  for (auto input : inputTensors) {
    delete input;
  }
  inputTensors.clear();
}

Vector<Tensor *> NPUGraphExecution::GetInput() { return inputTensors; }

int NPUGraphExecution::Resize(const Vector<mindspore::predict_c::Tensor *> &inputs) { return 0; }

Unique_ptr<hiai::AiModelMngerClient> NPUGraphExecution::LoadModelSync(const char *modelBuf, size_t size) {
  auto clientSync = make_shared<AiModelMngerClient>();
  if (clientSync == nullptr) {
    MS_LOGE("Model Manager Client make_shared error.");
    return nullptr;
  }

  int ret = clientSync->Init(nullptr);
  if (ret != 0) {
    MS_LOGE("Model Manager Init Failed.");
    return nullptr;
  }

  shared_ptr<AiModelBuilder> mcbuilder = make_shared<AiModelBuilder>(clientSync);

  Vector<shared_ptr<AiModelDescription>> model_desc;
  Vector<MemBuffer *> resource;

  MemBuffer *buffer = mcbuilder->InputMemBufferCreate((void *)modelBuf, size);
  if (buffer == nullptr) {
    MS_LOGE("cannot find the model file.");
    return nullptr;
  }
  resource.push_back(buffer);

  shared_ptr<AiModelDescription> desc =
    make_shared<AiModelDescription>(ctx_.modelName, ctx_.freq, ctx_.fmkType, ctx_.modelType, ctx_.deviceType);
  desc->SetModelBuffer(buffer->GetMemBufferData(), buffer->GetMemBufferSize());

  MS_LOGI("loadModel %s IO Tensor.", desc->GetName().c_str());
  model_desc.push_back(desc);

  ret = clientSync->Load(model_desc);
  for (auto tmpBuffer : resource) {
    mcbuilder->MemBufferDestroy(tmpBuffer);
  }

  if (ret != 0) {
    MS_LOGE("Model Load Failed.");
    return nullptr;
  }

  if (clientSync->GetModelIOTensorDim(ctx_.modelName, inputDims, outputDims) != hiai::AI_SUCCESS) {
    MS_LOGE("Get the dimensions of input and output tensors failed!");
    return nullptr;
  }

  deviceInputTensors.resize(inputDims.size());
  deviceOutputTensors.resize(outputDims.size());

  for (int i = 0; i < inputDims.size(); i++) {
    //    std::cout << "[NPU] Input dims[" << i << "]: {" << inputDims[i].GetNumber() << "," <<
    //    inputDims[i].GetChannel()
    //              << "," << inputDims[i].GetHeight() << "," << inputDims[i].GetWidth() << "}" << endl;

    deviceInputTensors[i].reset(new hiai::AiTensor);
    deviceInputTensors[i]->Init(&(inputDims[i]));

    Vector<int64_t> dims = {(int64_t)inputDims[i].GetNumber(), (int64_t)inputDims[i].GetChannel(),
                            (int64_t)inputDims[i].GetHeight(), (int64_t)inputDims[i].GetWidth()};

    float *buf = (float *)malloc(deviceInputTensors[i]->GetSize());
    Tensor *input = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, buf);
    inputTensors.push_back(input);
  }
  for (int i = 0; i < outputDims.size(); i++) {
    //    std::cout << "[NPU] Output dims[" << i << "]: {" << outputDims[i].GetNumber() << "," <<
    //    outputDims[i].GetChannel()
    //              << "," << outputDims[i].GetHeight() << "," << outputDims[i].GetWidth() << "}" << endl;

    deviceOutputTensors[i].reset(new hiai::AiTensor);
    deviceOutputTensors[i]->Init(&(outputDims[i]));

    Vector<int64_t> dims = {(int64_t)outputDims[i].GetNumber(), (int64_t)outputDims[i].GetChannel(),
                            (int64_t)outputDims[i].GetHeight(), (int64_t)outputDims[i].GetWidth()};

    float *buf = (float *)malloc(deviceOutputTensors[i]->GetSize());
    Tensor *output = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, buf);
    outputTensors.push_back(output);
  }

  return clientSync;
}

int NPUGraphExecution::Run(const Vector<Tensor *> &inputs, const TensorCallBack &before,
                           const TensorCallBack &after) {
  for (size_t i = 0; i < inputs.size(); i++) {
    (void)memcpy(static_cast<float *>(deviceInputTensors[i]->GetBuffer()), inputs[i]->GetData(), sizeof(float) * static_cast<size_t>(inputs[i]->GetElementSize()));
  }
  hiai::AiContext aiCtx;
  String key = "model_name";
  aiCtx.AddPara(key, ctx_.modelName);

  int istamp;
  int ret = clientSync_->Process(aiCtx, deviceInputTensors, deviceOutputTensors, 1000, istamp);
  if (ret) {
    MS_LOGE("Runmodel Failed!, ret=%d\n", ret);
  }

  for (size_t i = 0; i < deviceOutputTensors.size(); i++) {
    void *buf = outputTensors[i]->GetData();

    (void)memcpy(buf, static_cast<float *>(deviceOutputTensors[i]->GetBuffer()), deviceOutputTensors[i]->GetSize());

    Vector<int64_t> dims = {(int64_t)outputDims[i].GetNumber(), (int64_t)outputDims[i].GetChannel(),
                            (int64_t)outputDims[i].GetHeight(), (int64_t)outputDims[i].GetWidth()};
  }

  return 0;
}

Vector<Tensor *> NPUGraphExecution::GetOutput(const String &nodeName) {
  // OM model execution does not support output node name map yet, so let's return
  // the outputs directly
  Vector<Tensor *> ret;
  for (auto output : outputTensors) {
    Tensor *tensor = new Tensor(*output, true);
    ret.push_back(tensor);
  }
  return ret;
}

Map<String, Vector<Tensor *>> NPUGraphExecution::GetAllOutput() {
  Vector<Tensor *> ret;
  for (auto output : outputTensors) {
    Tensor *tensor = new Tensor(*output, true);
    ret.push_back(tensor);
  }

  // OM model execution does not support output node name map yet, so let's set
  // the outputs map with empty name
  Map<String, Vector<Tensor *>> tensorMap;
  tensorMap[""] = ret;
  return tensorMap;
}

}  // namespace predict_c
}  // namespace mindspore

#endif
