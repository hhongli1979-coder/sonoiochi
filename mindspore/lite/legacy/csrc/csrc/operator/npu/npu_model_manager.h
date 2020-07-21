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

#ifndef MINDSPORE_PREDICT_NPU_MODEL_MNGER_H
#define MINDSPORE_PREDICT_NPU_MODEL_MNGER_H

#include <unordered_map>
#include "cinclude/ms_collection.h"
#if USE_HIAI_DDK
#include "hiai_ir_build.h"
#include "HiAiModelManagerService.h"
#endif
#include "cinclude/errorcode.h"
#include "cinclude/context.h"
#include "common_c/mslog.h"
#include "npu_subgraph_node.h"
#include <sys/types.h>
#include <sys/stat.h>

namespace mindspore {
namespace predict_c {
const int MaxModelNumPerClient = 20;
#ifdef SUPPORT_NPU
#if USE_HIAI_DDK
struct SubGraphModel {
 public:
  SubGraphModel(String modelName, NPUContext ctx, Unique_ptr<domi::ModelBufferData> omModelBufIn,
                NPUGraphNode *npuGraphNode)
      : modelName_(modelName), npuCtx_(ctx), omModelBuf(std::move(omModelBufIn)), npuGraphNode_(npuGraphNode) {
    this->modelDesc =
      std::make_shared<hiai::AiModelDescription>(modelName, ctx.freq, ctx.fmkType, ctx.modelType, ctx.deviceType);
    MS_ASSERT(this->omModelBuf != nullptr);
    modelDesc->SetModelBuffer(this->omModelBuf->data, this->omModelBuf->length);
    freed = false;
  }
  String modelName_;
  NPUContext npuCtx_;
  bool freed = true;
  Unique_ptr<domi::ModelBufferData> omModelBuf = nullptr;
  Unique_ptr<hiai::AiModelDescription> modelDesc = nullptr;
  bool isLoaded = false;
  Unique_ptr<hiai::AiModelMngerClient> modelMngerClient = nullptr;
  NPUGraphNode *npuGraphNode_ = nullptr;
};

class NpuModelMgr {
 public:
  ~NpuModelMgr();
  Unique_ptr<SubGraphModel> BuildNpuGraphNode(SubGraph *graph, Vector<Node *> npuNodes,
                                                   const InnerContext *ctx,
                                                   Unique_ptr<hiai::AiModelMngerClient> client);

  STATUS SetNpuGraphNodesExecEnv(Vector<Unique_ptr<SubGraphModel>> &submodels,
                                 Unique_ptr<hiai::AiModelMngerClient> client);

  void FreeBuffer(const String &modelName);

  void FreeBuffers(std::unordered_map<String, Unique_ptr<SubGraphModel>> &models);

  STATUS UnLoadModels();
  int UnLoadModels(Unique_ptr<hiai::AiModelMngerClient> managerClient);
  static NpuModelMgr *GetInstance();
  int RebuildIR(Unique_ptr<hiai::AiModelMngerClient> managerClient);
  void DeleteClient(Unique_ptr<hiai::AiModelMngerClient> managerClient);
  String GenerateModelName(const String &preName);
  Unique_ptr<hiai::AiModelMngerClient> CreateAIModelManagerClient();

 protected:
  domi::ModelBufferData *ReadIRModel(const String &modelPath, SubGraph *subGraph,
                                     Unique_ptr<hiai::AiModelMngerClient> client);
  int WriteIRModel(const String &modelPath, domi::ModelBufferData *omModelBuf, SubGraph *subGraph);
  domi::ModelBufferData *BuildIRModel(NPUGraphNode *npuGraphNode, Unique_ptr<hiai::AiModelMngerClient> client);
  Unique_ptr<SubGraphModel> AddModel(NPUGraphNode *npuGraphNode, String modelName, const InnerContext *ctx,
                                          Unique_ptr<hiai::AiModelMngerClient> client);

  STATUS LoadModels(Vector<Unique_ptr<SubGraphModel>> &submodels,
                    Unique_ptr<hiai::AiModelMngerClient> client);

  STATUS GetModelIOTensorDim(String modelName, Vector<hiai::TensorDimension> &inputDims,
                             Vector<hiai::TensorDimension> &outputDims);

  Unique_ptr<hiai::AiModelMngerClient> GetModelMngerClient(String modelName);

  STATUS LoadModels(Unique_ptr<hiai::AiModelMngerClient> aiModelMngerClient,
                    Vector<Unique_ptr<hiai::AiModelDescription>> modelDescriptions);

  int SetModelIOTensor(Vector<Unique_ptr<SubGraphModel>> &setModels);

 protected:
  std::unordered_map<String, Unique_ptr<SubGraphModel>> models;
  Vector<Unique_ptr<hiai::AiModelMngerClient>> clients;
  std::unordered_map<Unique_ptr<hiai::AiModelMngerClient>, Vector<Unique_ptr<SubGraphModel>>>
    clientModels;
 private:
  NpuModelMgr();
};

bool CheckNPUDevice();
#endif
#else
bool CheckNPUDevice() { return false; }
#endif
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_NPU_MODEL_MNGER_H
