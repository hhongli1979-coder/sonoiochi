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
#if USE_HIAI_DDK
#include "npu_model_manager.h"
#include "common_c/file_utils.h"
#include <fstream>
#include <climits>
#include <cstdio>

using namespace std;
using namespace hiai;

namespace mindspore {
namespace predict_c {
// "_MS_"
const int64_t PREDICT_OMMODEL_MAGIC = 1599294815;
struct PredictOMModelHeader {
  int64_t magic = PREDICT_OMMODEL_MAGIC;
  uint32_t modelIDLen = 0;
  uint32_t modelBufLen = 0;
};

NpuModelMgr::NpuModelMgr() {
  auto dir = GetAndroidPackagePath();
  mkdir(dir.c_str(), S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH);
  dir = dir + "mspredict_npusubmodel/";
  mkdir(dir.c_str(), S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH);
}

domi::ModelBufferData *NpuModelMgr::ReadIRModel(const String &modelPath, SubGraph *subGraph,
                                                Unique_ptr<hiai::AiModelMngerClient> client) {
  if (client == nullptr) {
    return nullptr;
  }
  std::ifstream ifs(modelPath);
  if (!ifs.good()) {
    MS_LOGD("file: %s is not exist", modelPath.c_str());
    return nullptr;
  }
  if (!ifs.is_open()) {
    MS_LOGD("file: %s open failed", modelPath.c_str());
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  auto fileSize = ifs.tellg();
  if (fileSize < sizeof(struct PredictOMModelHeader)) {
    ifs.close();
    remove(modelPath.c_str());
    MS_LOGW("invalid model file(%s) and remove it.", modelPath.c_str());
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);

  PredictOMModelHeader modelHeader;

  ifs.read((char *)&modelHeader, sizeof(PredictOMModelHeader));
  if (fileSize != sizeof(struct PredictOMModelHeader) + modelHeader.modelIDLen + modelHeader.modelBufLen) {
    ifs.close();
    remove(modelPath.c_str());
    MS_LOGW("invalid model file(%s) and remove it.", modelPath.c_str());
    return nullptr;
  }
  if (modelHeader.magic != PREDICT_OMMODEL_MAGIC) {
    ifs.close();
    remove(modelPath.c_str());
    MS_LOGW("check magic fail, invalid model file(%s) and remove it.", modelPath.c_str());
    return nullptr;
  }
  if (modelHeader.modelBufLen == 0) {
    ifs.close();
    remove(modelPath.c_str());
    return nullptr;
  }
  if (modelHeader.modelIDLen > 0) {
    String modelid;
    modelid.resize(modelHeader.modelIDLen);
    ifs.read((char *)modelid.data(), modelHeader.modelIDLen);
    if (modelid != subGraph->GraphName()) {
      ifs.close();
      remove(modelPath.c_str());
      MS_LOGW(" check fail model id and remove it,filename %s,file modelid %s,cur modelid %s.", modelPath.c_str(),
              modelid.c_str(), subGraph->GraphName().c_str());
      return nullptr;
    }
  }

  char *buf = new (std::nothrow) char[modelHeader.modelBufLen];
  ifs.read(buf, modelHeader.modelBufLen);
  ifs.close();
  Unique_ptr<hiai::AiModelBuilder> mcbuilder = std::make_shared<hiai::AiModelBuilder>(client);

  hiai::MemBuffer *buffer = mcbuilder->InputMemBufferCreate((void *)buf, modelHeader.modelBufLen);
  if (buffer == nullptr) {
    delete[] buf;
    return nullptr;
  }
  auto *omModelBuf = new domi::ModelBufferData;
  omModelBuf->data = buffer->GetMemBufferData();
  omModelBuf->length = buffer->GetMemBufferSize();
  buffer->data_ = nullptr;
  mcbuilder->MemBufferDestroy(buffer);

  MS_LOGI("om model read succ,%s %p buf %p ", modelPath.c_str(), omModelBuf->data, buf);
  return omModelBuf;
}

int NpuModelMgr::WriteIRModel(const String &modelPath, domi::ModelBufferData *omModelBuf, SubGraph *subGraph) {
  std::ofstream output(modelPath, std::ofstream::binary);
  if (!output.is_open()) {
    MS_LOGI("ofstream open failed, modelPath: %s", modelPath.c_str());
    return RET_ERROR;
  }
  PredictOMModelHeader modelHeader;
  modelHeader.modelIDLen = subGraph->GraphName().size();
  modelHeader.modelBufLen = omModelBuf->length;
  output.write((const char *)&modelHeader, sizeof(PredictOMModelHeader));
  output.write(subGraph->GraphName().c_str(), modelHeader.modelIDLen);
  output.write((const char *)omModelBuf->data, omModelBuf->length);
  output.close();
  MS_LOGI("om model write succ,%s,omModelBuf->length,modelHeader.modelIDLen %u %u,idlen %u", modelPath.c_str(),
          omModelBuf->length, omModelBuf->length, modelHeader.modelIDLen);
  return RET_OK;
}

domi::ModelBufferData *NpuModelMgr::BuildIRModel(NPUGraphNode *npuGraphNode,
                                                 Unique_ptr<hiai::AiModelMngerClient> client) {
  MS_ASSERT(npuGraphNode != nullptr);
  String filename = npuGraphNode->GetModelName();
  replace(filename.begin(), filename.end(), '/', '_');
  String modelPath = GetAndroidPackagePath() + "mspredict_npusubmodel/" + filename;
  auto omModelBuf = ReadIRModel(modelPath, npuGraphNode->RootGraph(), client);
  if (omModelBuf != nullptr) {
    return omModelBuf;
  }
  auto ret = npuGraphNode->BuildNpuOPInput();
  if (ret != RET_OK) {
    MS_LOGE("build npu op input fail");
    return nullptr;
  }
  domi::HiaiIrBuild irBuild;
  ge::Graph irGraph("graph");
  auto inputGeNodes = npuGraphNode->GetInputGeNodes();
  auto outputGeNodes = npuGraphNode->GetOutputGeNodes();
  irGraph.SetInputs(inputGeNodes).SetOutputs(outputGeNodes);
  ge::Model omModel("model", "model_v00001");
  omModel.SetGraph(irGraph);

  omModelBuf = new domi::ModelBufferData;
  if (!irBuild.CreateModelBuff(omModel, *omModelBuf)) {
    MS_LOGE("createModelBuff failed!");
    delete omModelBuf;
    return nullptr;
  }

  if (!irBuild.BuildIRModel(omModel, *omModelBuf)) {
    MS_LOGE("buildIRModel failed! %s", npuGraphNode->ID().c_str());
    irBuild.ReleaseModelBuff(*omModelBuf);
    delete omModelBuf;
    return nullptr;
  }
  MS_LOGI("buildIRModel succ!!!!!!!!!!!!!!!! %s", npuGraphNode->ID().c_str());
  if (client != nullptr) {
    auto ret = WriteIRModel(modelPath, omModelBuf, npuGraphNode->RootGraph());
    if (ret != RET_OK) {
      MS_LOGI("WriteIRModel failed");
    }
  }

  return omModelBuf;
}

Unique_ptr<SubGraphModel> NpuModelMgr::AddModel(NPUGraphNode *npuGraphNode, String modelName,
                                                     const InnerContext *ctx,
                                                     Unique_ptr<hiai::AiModelMngerClient> client) {
  MS_ASSERT(npuGraphNode != nullptr);

  auto *omModelBuf = BuildIRModel(npuGraphNode, client);
  if (omModelBuf == nullptr) {
    MS_LOGE("build ir model failed!");
    return nullptr;
  }
  auto subGraphModel = std::make_shared<SubGraphModel>(
    modelName, ctx->deviceCtx.npuCtx, std::make_shared<domi::ModelBufferData>(*omModelBuf), npuGraphNode);
  this->models.insert(std::make_pair(modelName, subGraphModel));

  return subGraphModel;
}

STATUS NpuModelMgr::LoadModels(Vector<Unique_ptr<SubGraphModel>> &submodels,
                               Unique_ptr<hiai::AiModelMngerClient> client) {
  Vector<Unique_ptr<hiai::AiModelDescription>> modelDescs;
  for (auto subGraphModel : submodels) {
    MS_ASSERT(subGraphModel != nullptr);
    if (subGraphModel->freed && subGraphModel->isLoaded) {
      continue;
    }
    modelDescs.emplace_back(subGraphModel->modelDesc);
    if (modelDescs.size() == MaxModelNumPerClient) {
      auto status = LoadModels(client, modelDescs);
      if (status != RET_OK) {
        MS_LOGE("LoadModels failed: %d", status);
        return RET_ERROR;
      }
      modelDescs.clear();
    }
  }
  if (!modelDescs.empty()) {
    auto status = LoadModels(client, modelDescs);
    if (status != RET_OK) {
      MS_LOGE("LoadModels failed: %d", status);
      return RET_ERROR;
    }
    modelDescs.clear();
  }
  FreeBuffers(models);
  return RET_OK;
}

Unique_ptr<hiai::AiModelMngerClient> NpuModelMgr::CreateAIModelManagerClient() {
  // create AiModelMngerClient
  auto aiModelMngerClient = std::make_shared<hiai::AiModelMngerClient>();
  auto ret = aiModelMngerClient->Init(nullptr);
  if (ret != hiai::AI_SUCCESS) {
    MS_LOGE("Call hiai::AiModelMngerClient:Init() failed: %d", ret);
    return nullptr;
  }
  return aiModelMngerClient;
}

STATUS NpuModelMgr::LoadModels(Unique_ptr<hiai::AiModelMngerClient> aiModelMngerClient,
                               Vector<Unique_ptr<hiai::AiModelDescription>> modelDescriptions) {
  // load model
  auto ret = aiModelMngerClient->Load(modelDescriptions);
  if (ret != hiai::AI_SUCCESS) {
    MS_LOGE("Call hiai::AiModelMngerClient::Load() failed: %d", ret);
    return RET_ERROR;
  }
  // save AiModelMngerClient
  for (const auto &modelDesc : modelDescriptions) {
    auto findIter = models.find(modelDesc->GetName());
    MS_ASSERT(findIter != models.end());
    MS_ASSERT(findIter->second != nullptr);
    findIter->second->isLoaded = true;
    findIter->second->modelMngerClient = aiModelMngerClient;
  }
  this->clients.emplace_back(aiModelMngerClient);

  return RET_OK;
}

STATUS NpuModelMgr::GetModelIOTensorDim(String modelName, Vector<hiai::TensorDimension> &inputDims,
                                        Vector<hiai::TensorDimension> &outputDims) {
  auto findIter = models.find(modelName);
  if (findIter == models.end()) {
    MS_LOGE("%s hasn't been loaded", modelName.c_str());
    return RET_ERROR;
  }
  if (!(findIter->second->isLoaded)) {
    MS_LOGE("%s hasn't been loaded", modelName.c_str());
    return RET_ERROR;
  }
  auto aiModelMngerClient = findIter->second->modelMngerClient;
  MS_ASSERT(aiModelMngerClient != nullptr);
  auto ret = aiModelMngerClient->GetModelIOTensorDim(modelName, inputDims, outputDims);
  if (ret != hiai::AI_SUCCESS) {
    MS_LOGE("Call hiai::AiModelMngerClient:GetModelIOTensorDim() failed: %d", ret);
    return RET_ERROR;
  }
  return RET_OK;
}

Unique_ptr<hiai::AiModelMngerClient> NpuModelMgr::GetModelMngerClient(String modelName) {
  auto findIter = models.find(modelName);
  if (findIter == models.end()) {
    return nullptr;
  }
  if (findIter->second->isLoaded) {
    return findIter->second->modelMngerClient;
  } else {
    return nullptr;
  }
}

NpuModelMgr::~NpuModelMgr() {
  this->models.clear();
  this->clients.clear();
}

NpuModelMgr *NpuModelMgr::GetInstance() {
  static NpuModelMgr instance;
  return &instance;
}

void NpuModelMgr::FreeBuffer(const String &modelName) {
  auto findIter = models.find(modelName);
  if (findIter == models.end()) {
    return;
  }
  domi::HiaiIrBuild ir_build;
  auto subGraphModel = findIter->second;
  MS_ASSERT(subGraphModel != nullptr);
  if (!subGraphModel->freed) {
    MS_ASSERT(subGraphModel->omModelBuf != nullptr);
    MS_ASSERT(subGraphModel->modelDesc != nullptr);
    ir_build.ReleaseModelBuff(*(subGraphModel->omModelBuf));
    subGraphModel->omModelBuf.reset();
    subGraphModel->omModelBuf = nullptr;
    subGraphModel->modelDesc.reset();
    subGraphModel->modelDesc = nullptr;
    subGraphModel->freed = true;
  }
}

void NpuModelMgr::FreeBuffers(std::unordered_map<String, Unique_ptr<SubGraphModel>> &models) {
  domi::HiaiIrBuild ir_build;
  for (auto iter = models.begin(); iter != models.end(); iter++) {
    auto subGraphModel = iter->second;
    MS_ASSERT(subGraphModel != nullptr);
    if (!subGraphModel->freed) {
      MS_ASSERT(subGraphModel->omModelBuf != nullptr);
      MS_ASSERT(subGraphModel->modelDesc != nullptr);
      ir_build.ReleaseModelBuff(*(subGraphModel->omModelBuf));
      subGraphModel->omModelBuf.reset();
      subGraphModel->omModelBuf = nullptr;
      subGraphModel->modelDesc.reset();
      subGraphModel->modelDesc = nullptr;
      subGraphModel->freed = true;
    }
  }
}

STATUS NpuModelMgr::UnLoadModels() {
  hiai::AIStatus ret;
  for (const auto &client : clients) {
    MS_ASSERT(client != nullptr);
    ret = client->UnLoadModel();
    if (ret != hiai::AI_SUCCESS) {
      MS_LOGE("Call AiModelMngerClient::UnLoadModels failed: %d", ret);
      return RET_ERROR;
    }
  }
  clients.clear();
  for (auto iter = models.begin(); iter != models.end(); iter++) {
    auto subGraphModel = iter->second;
    MS_ASSERT(subGraphModel != nullptr);
    if (!subGraphModel->isLoaded) {
      continue;
    }
    MS_ASSERT(subGraphModel->modelMngerClient != nullptr);
    subGraphModel->modelMngerClient.reset();
    subGraphModel->modelMngerClient = nullptr;
    subGraphModel->isLoaded = false;
  }
  return RET_OK;
}

Unique_ptr<SubGraphModel> NpuModelMgr::BuildNpuGraphNode(SubGraph *graph, Vector<Node *> npuNodes,
                                                              const InnerContext *ctx,
                                                              Unique_ptr<hiai::AiModelMngerClient> client) {
  auto npuGraphNode = new NPUGraphNode(npuNodes.back()->ID());
  auto ret = npuGraphNode->Build(graph, npuNodes, ctx);
  if (ret != RET_OK) {
    MS_LOGE("build npu graph fail");
    return nullptr;
  }
  auto model = this->AddModel(npuGraphNode, npuGraphNode->GetModelName(), ctx, client);
  if (model == nullptr) {
    MS_LOGE("AddModel failed");
    return nullptr;
  }
  return model;
}

STATUS NpuModelMgr::SetNpuGraphNodesExecEnv(Vector<Unique_ptr<SubGraphModel>> &submodels,
                                            Unique_ptr<hiai::AiModelMngerClient> client) {
  auto status = LoadModels(submodels, client);
  if (status != RET_OK) {
    MS_LOGE("LoadModels failed: %d", status);
    return status;
  }
  for (auto model : submodels) {
    MS_ASSERT(model != nullptr);
    auto npuGraphNode = model->npuGraphNode_;
    if (npuGraphNode == nullptr) {
      MS_LOGE("npuGraphNode is nullptr");
      continue;
    }

    clientModels[client].push_back(model);

    npuGraphNode->SetClientSync(client);
    Vector<hiai::TensorDimension> inputDims;
    Vector<hiai::TensorDimension> outputDims;
    status = this->GetModelIOTensorDim(npuGraphNode->GetModelName(), inputDims, outputDims);
    if (status != RET_OK) {
      MS_LOGE("GetModelIOTensorDim failed: %d", status);
      return status;
    }
    npuGraphNode->SetInputDims(inputDims);
    npuGraphNode->SetOutputDims(outputDims);
  }
  return RET_OK;
}

int NpuModelMgr::UnLoadModels(Unique_ptr<hiai::AiModelMngerClient> managerClient) {
  MS_ASSERT(managerClient != nullptr);

  auto modesIter = clientModels.find(managerClient);
  if (modesIter == clientModels.end()) {
    MS_LOGE("not found managerClient");
    return RET_ERROR;
  }

  auto ret = managerClient->UnLoadModel();
  if (ret != hiai::AI_SUCCESS) {
    MS_LOGE("Call AiModelMngerClient::UnLoadModels failed: %d", ret);
    return RET_ERROR;
  }

  for (auto subGraphModel : modesIter->second) {
    MS_ASSERT(subGraphModel != nullptr);
    if (!subGraphModel->isLoaded) {
      continue;
    }
    MS_ASSERT(subGraphModel->modelMngerClient != nullptr);
    subGraphModel->modelMngerClient.reset();
    subGraphModel->modelMngerClient = nullptr;
    subGraphModel->isLoaded = false;
  }

  return RET_OK;
}

int NpuModelMgr::SetModelIOTensor(Vector<Unique_ptr<SubGraphModel>> &setModels) {
  for (auto model : setModels) {
    MS_ASSERT(model != nullptr);
    auto npuGraphNode = model->npuGraphNode_;
    if (npuGraphNode == nullptr) {
      MS_LOGE("npuGraphNode is nullptr");
      continue;
    }
    auto client = this->GetModelMngerClient(npuGraphNode->GetModelName());
    if (client == nullptr) {
      MS_LOGE("GetModelMngerClient return nullptr");
      return RET_ERROR;
    }
    npuGraphNode->SetClientSync(client);
    Vector<hiai::TensorDimension> inputDims;
    Vector<hiai::TensorDimension> outputDims;
    auto ret = this->GetModelIOTensorDim(npuGraphNode->GetModelName(), inputDims, outputDims);
    if (ret != RET_OK) {
      MS_LOGE("GetModelIOTensorDim failed: %d", ret);
      return ret;
    }
    npuGraphNode->SetInputDims(inputDims);
    npuGraphNode->SetOutputDims(outputDims);
  }

  return RET_OK;
}

int NpuModelMgr::RebuildIR(Unique_ptr<hiai::AiModelMngerClient> managerClient) {
  auto ret = UnLoadModels(managerClient);
  if (ret != RET_OK) {
    MS_LOGE("UnLoadModels failed: %d", ret);
    return RET_ERROR;
  }
  std::unordered_map<String, Unique_ptr<SubGraphModel>> tmpModels;
  Vector<Unique_ptr<SubGraphModel>> newModels;
  Vector<Unique_ptr<hiai::AiModelDescription>> modelDescs;
  auto modesIter = clientModels.find(managerClient);
  if (modesIter == clientModels.end()) {
    MS_LOGE("not found managerClient!");
    return RET_ERROR;
  }

  for (auto oldmodel : modesIter->second) {
    auto npuGraphNode = oldmodel->npuGraphNode_;
    MS_ASSERT(npuGraphNode != nullptr);
    npuGraphNode->ReSize();
    auto *omModelBuf = BuildIRModel(npuGraphNode, nullptr);
    if (omModelBuf == nullptr) {
      MS_LOGE("build ir model failed!");
      return RET_ERROR;
    }

    auto subGraphModel = std::make_shared<SubGraphModel>(
      oldmodel->modelName_, oldmodel->npuCtx_, std::make_shared<domi::ModelBufferData>(*omModelBuf), npuGraphNode);

    tmpModels.insert(std::make_pair(oldmodel->modelName_, subGraphModel));
    newModels.push_back(subGraphModel);
    modelDescs.push_back(subGraphModel->modelDesc);
  }

  clientModels[managerClient] = newModels;
  ret = LoadModels(managerClient, modelDescs);
  if (ret != RET_OK) {
    MS_LOGE("LoadModels failed: %d", ret);
    return ret;
  }
  ret = SetModelIOTensor(newModels);
  if (ret != RET_OK) {
    return ret;
  }

  return RET_OK;
}

void NpuModelMgr::DeleteClient(Unique_ptr<AiModelMngerClient> managerClient) {
  if (managerClient == nullptr) {
    return;
  }
  auto ret = UnLoadModels(managerClient);
  if (ret != RET_OK) {
    MS_LOGW("UnLoadModels failed: %d", ret);
  }
  auto modesIter = clientModels.find(managerClient);
  if (modesIter == clientModels.end()) {
    MS_LOGE("not found managerClient");
    return;
  }
  for (auto subGraphModel : modesIter->second) {
    models.erase(subGraphModel->modelName_);
  }
  modesIter->second.clear();

  clientModels.erase(modesIter);

  for (auto it = clients.begin(); it != clients.end();) {
    if (*it == managerClient) {
      it = clients.erase(it);
    } else {
      ++it;
    }
  }
}
String NpuModelMgr::GenerateModelName(const String &preName) { return preName + ".om"; }

bool CheckNPUDevice() {
  String modelPath = GetAndroidPackagePath() + "mspredict_npusubmodel/testnpu.om";
  std::ifstream ifs(modelPath);
  if (ifs.good() && ifs.is_open()) {
    ifs.close();
    return true;
  }

  bool isSupport = false;
  std::ifstream cpuinfoFs("/proc/cpuinfo");
  // TODO: only support Kirin990
  if (cpuinfoFs.good() && cpuinfoFs.is_open()) {
    String line;
    while (!cpuinfoFs.eof()) {
      getline(cpuinfoFs, line);
      if (line.find("Hardware") == string::npos) {
        continue;
      }
      auto index = line.find("Kirin");
      if (index == string::npos) {
        continue;
      }
      auto kirinNumStr = line.substr(index + 5);
      auto kirinNum = atoi(kirinNumStr.c_str());
      if (kirinNum >= 990) {
        isSupport = true;
        break;
      }
    }
    cpuinfoFs.close();
  }
  if (!isSupport) {
    return false;
  }

  Unique_ptr<ge::op::Add> op(new ge::op::Add("test"));
  ge::TensorDesc tensorDesc(ge::Shape({1}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  Unique_ptr<ge::op::Data> data = std::make_shared<ge::op::Data>("data");
  data->update_input_desc_x(tensorDesc);
  op->set_input_x1(*data);
  op->set_input_x2(*data);
  domi::HiaiIrBuild irBuild;
  ge::Graph irGraph("graph");
  Vector<ge::Operator> inputGeNodes{*data, *data};
  Vector<ge::Operator> outputGeNodes{*op};
  irGraph.SetInputs(inputGeNodes).SetOutputs(outputGeNodes);
  ge::Model omModel("model", "model_v00001");
  omModel.SetGraph(irGraph);

  auto *omModelBuf = new domi::ModelBufferData;
  if (!irBuild.CreateModelBuff(omModel, *omModelBuf)) {
    MS_LOGI("test createModelBuff failed!");
    return false;
  }

  if (!irBuild.BuildIRModel(omModel, *omModelBuf)) {
    MS_LOGI("test buildIRModel failed!");
    return false;
  }

  remove(modelPath.c_str());
  std::ofstream output(modelPath, std::ofstream::binary);
  if (!output.is_open()) {
    MS_LOGI("ofstream open failed, %s", modelPath.c_str());
    irBuild.ReleaseModelBuff(*omModelBuf);
    return true;
  }
  PredictOMModelHeader modelHeader;
  modelHeader.modelIDLen = 0;
  modelHeader.modelBufLen = 0;
  output.write((const char *)&modelHeader, sizeof(PredictOMModelHeader));
  output.close();

  irBuild.ReleaseModelBuff(*omModelBuf);
  return true;
}
}  // namespace predict_c
}  // namespace mindspore

#endif
