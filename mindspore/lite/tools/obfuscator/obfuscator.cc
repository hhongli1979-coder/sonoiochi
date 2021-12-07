/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "obfuscator.h"
#include "tools/common/meta_graph_serializer.h"

namespace mindspore {
namespace lite {
static const char *DELIM_SLASH = "/";
Obfuscator::Obfuscator() = default;
Obfuscator::~Obfuscator() {
  junkNodesIndexes.clear();
  junkTensorsIndexes.clear();
  tensor_indices_mapping.clear();
  masking.clear();
  randStrList.clear();
}

int Obfuscator::ReadRandomBytes(unsigned char *buf, size_t len) {
  int fd = open(RANDOM_PATH, O_RDONLY);
  if (fd < 0)
    return RET_ERROR;
  else {
    unsigned int count;
    int i;
    for (count = 0; count < len; count += i)
      if ((i = read(fd, buf + count, len - count)) < 0) {
        close(fd);
        return RET_ERROR;
      }
    close(fd);
  }
  return RET_OK;
}

std::string Obfuscator::GetRandStr(size_t strLen) {
  const char CCH[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\0";
  while (1) {
    char *rand_array = new char[strLen + 1];
    for (size_t i = 0; i < strLen; ++i) {
      size_t rand_int = 0;
      if (ReadRandomBytes((unsigned char *)&rand_int, sizeof(rand_int)) != RET_OK) {
        MS_LOG(INFO) << "Read Random Bytes fail!";
        break;
      }
      rand_int = rand_int % strlen(CCH);
      rand_array[i] = CCH[rand_int];
    }
    std::string rand_str(rand_array);
    std::vector<std::string>::iterator iter;
    iter = find(randStrList.begin(), randStrList.end(), rand_str);
    if (iter == randStrList.end()) {
      randStrList.push_back(rand_str);
      delete[](rand_array);
      return rand_str;
    }
    delete[](rand_array);
  }
}

int Obfuscator::ObfuscateIndex(uint32_t &obf_index, uint32_t modulus, uint32_t &masking) {
  uint32_t randNum = 0;
  if (ReadRandomBytes((unsigned char *)&randNum, sizeof(randNum)) == RET_OK) {
    obf_index = (obf_index + randNum) % modulus;
  } else {
    MS_LOG(ERROR) << "Read Random Bytes failed.";
    return RET_ERROR;
  }
  masking = randNum;
  return RET_OK;
}

int Obfuscator::ObfuscateNodeIndex(schema::CNodeT *obf_node, uint32_t tensors_num, bool isJunkNode) {
  auto inputIndex = obf_node->inputIndex;
  std::vector<uint32_t> obf_inputIndex;

  // add random input index to node
  uint32_t num = 0;
  uint32_t randInputNum = 0;
  if (ReadRandomBytes((unsigned char *)&num, sizeof(num)) != RET_OK) {
    MS_LOG(INFO) << "Read Random Bytes failed.";
    num = 1;
  }
  randInputNum = num % (MAX_RANDOM_INPUT_NUM + 1);
#ifdef Debug
  MS_LOG(INFO) << "Add Random input Index num: " << randInputNum;
#endif
  for (uint32_t i = 0; i < randInputNum; i++) {
    uint32_t randIdx = 0;
    if (ReadRandomBytes((unsigned char *)&num, sizeof(num)) != RET_OK) {
      MS_LOG(INFO) << "Read Random Bytes failed.";
      return RET_ERROR;
    }
    if (!isJunkNode) {
      randIdx = num % junkTensorsIndexes.size();
      obf_inputIndex.emplace_back(junkTensorsIndexes[randIdx]);
    } else {
      randIdx = num % tensors_num;
      obf_inputIndex.emplace_back(randIdx);
    }
  }

  for (size_t i = 0; i < obf_inputIndex.size(); i++) {
    uint32_t randNum = 0;
    uint32_t obfIdx = obf_inputIndex[i];
    if (ObfuscateIndex(obfIdx, tensors_num, randNum) != RET_OK) {
      MS_LOG(ERROR) << "Obfuscate Index failed.";
      return RET_ERROR;
    }
    obf_inputIndex[i] = obfIdx;
    if (!isJunkNode) masking.emplace_back(randNum);
  }

  // masking input and output index of node
  for (size_t i = 0; i < inputIndex.size(); i++) {
    uint32_t randNum = 0;
    uint32_t obfIdx = inputIndex[i];
    if (ObfuscateIndex(obfIdx, tensors_num, randNum) != RET_OK) {
      MS_LOG(ERROR) << "Obfuscate Index failed.";
      return RET_ERROR;
    }
    obf_inputIndex.emplace_back(obfIdx);
    if (!isJunkNode) masking.emplace_back(randNum);
  }
  obf_node->inputIndex = obf_inputIndex;
  auto outputIndex = obf_node->outputIndex;
  std::vector<uint32_t> obf_outputIndex;
  for (size_t i = 0; i < outputIndex.size(); i++) {
    uint32_t randNum = 0;
    uint32_t obfIdx = outputIndex[i];
    if (ObfuscateIndex(obfIdx, tensors_num, randNum) != RET_OK) {
      MS_LOG(ERROR) << "Obfuscate Index failed.";
      return RET_ERROR;
    }
    obf_outputIndex.emplace_back(obfIdx);
    if (!isJunkNode) masking.emplace_back(randNum);
  }
  obf_node->outputIndex = obf_outputIndex;
  return RET_OK;
}

int Obfuscator::ObfuscatePrimitive(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  MS_ASSERT(primitive != nullptr);
  auto op_type = primitive->value.type;
  PrimitiveObfuscator *prim_obf;
  switch (op_type) {
    case schema::PrimitiveType_Concat:
      prim_obf = new ConcatObfuscator();
      break;
    case schema::PrimitiveType_Softmax:
      prim_obf = new SoftMaxObfuscator();
      break;
    case schema::PrimitiveType_Activation:
      prim_obf = new ActivationObfuscator();
      break;
    case schema::PrimitiveType_Conv2DFusion:
      prim_obf = new Conv2DObfuscator();
      break;
    case schema::PrimitiveType_MaxPoolFusion:
      prim_obf = new PoolingObfuscator();
      break;
    case schema::PrimitiveType_FullConnection:
      prim_obf = new FullConnectionObfuscator();
      break;
    case schema::PrimitiveType_MulFusion:
      prim_obf = new MulObfuscator();
      break;
    case schema::PrimitiveType_AddFusion:
      prim_obf = new AddObfuscator();
      break;
    case schema::PrimitiveType_Reshape:
      prim_obf = new ReshapeObfuscator();
      break;
    case schema::PrimitiveType_ScaleFusion:
      prim_obf = new ScaleObfuscator();
      break;
    case schema::PrimitiveType_Eltwise:
      prim_obf = new EltwiseObfuscator();
      break;
    case schema::PrimitiveType_PReLUFusion:
      prim_obf = new PReLUObfuscator();
      break;
    case schema::PrimitiveType_MatMul:
      prim_obf = new MatMulObfuscator();
      break;
    case schema::PrimitiveType_Transpose:
      prim_obf = new TransposeObfuscator();
      break;
    case schema::PrimitiveType_BiasAdd:
      prim_obf = new BiasAddObfuscator();
      break;
    case schema::PrimitiveType_DeConv2DGradFilter:
      prim_obf = new DeConv2DObfuscator();
      break;
    case schema::PrimitiveType_FusedBatchNorm:
      prim_obf = new FusedBatchNormObfuscator();
      break;
    case schema::PrimitiveType_BatchNormGrad:
      prim_obf = new BatchNormObfuscator();
      break;
    case schema::PrimitiveType_ReduceFusion:
      prim_obf = new ReduceFusionObfuscator();
      break;
    default:
      MS_LOG(INFO) << "Unsupported primitive type in Obfuscate : " << schema::EnumNamePrimitiveType(op_type);
      return RET_OK;
  }
  if (prim_obf == nullptr) return RET_ERROR;
  int ret = prim_obf->TransformToGenOP(primitive);
  delete prim_obf;
  return ret;
}

bool Obfuscator::ObfuscateNodes(const schema::MetaGraph *meta_graph,
                                std::unique_ptr<schema::MetaGraphT> &obf_meta_graph,
                                std::unique_ptr<schema::ObfMetaDataT> &obf_meta_data) {
  size_t orig_nodes_size = obf_meta_graph->nodes.size();
  size_t obf_nodes_num = orig_nodes_size * obfDegree + 1;
  // add junk nodes
  for (size_t i = 0; i < obf_nodes_num; i++) {
    uint32_t num = 0;
    size_t randIdx = 0;
    if (ReadRandomBytes((unsigned char *)&num, sizeof(num)) == RET_OK) {
      randIdx = num % orig_nodes_size;
    } else {
      MS_LOG(ERROR) << "Read Random Bytes failed.";
      return false;
    }
    auto nodeT = std::make_unique<schema::CNodeT>();
    nodeT->inputIndex = obf_meta_graph->nodes[randIdx]->inputIndex;
    nodeT->outputIndex = obf_meta_graph->nodes[randIdx]->outputIndex;
    // nodeT->nodeType = obf_meta_graph->nodes[randIdx]->nodeType;
    auto c_node = meta_graph->nodes()->template GetAs<schema::CNode>(randIdx);
    auto src_prim = reinterpret_cast<const schema::Primitive *>(c_node->primitive());
    nodeT->primitive = std::unique_ptr<schema::PrimitiveT>(src_prim->UnPack());
#ifdef Debug
    nodeT->name = "junk_" + std::to_string(i) + "_copy_from_node_" + std::to_string(randIdx);
#endif
    obf_meta_graph->nodes.push_back(std::move(nodeT));
    junkNodesIndexes.push_back(orig_nodes_size + i);
  }
  // add junk nodes to subgraph
  if (meta_graph->subGraph() != nullptr && meta_graph->subGraph()->size() > 0) {
    auto sub_graph_size = meta_graph->subGraph()->size();
    for (size_t i = 0; i < this->junkNodesIndexes.size(); i++) {
      uint32_t randNum = 0;
      if (ReadRandomBytes((unsigned char *)&randNum, sizeof(randNum)) == RET_OK) {
        randNum = randNum % sub_graph_size;
      } else {
        MS_LOG(INFO) << "Read Random Bytes failed.";
      }
      MS_ASSERT(randNum < sub_graph_size);
      obf_meta_graph->subGraph[randNum]->nodeIndices.push_back(junkNodesIndexes[i]);
    }
  }
  this->all_nodes_num = obf_meta_graph->nodes.size();

  // obfuscate node index and primitive
  for (size_t i = 0; i < obf_meta_graph->nodes.size(); ++i) {
    auto obf_node = obf_meta_graph->nodes[i].get();
    auto orig_op_type = obf_node->primitive->value.type;
    std::vector<size_t>::iterator iter;
    iter = find(junkNodesIndexes.begin(), junkNodesIndexes.end(), i);
    bool isJunkNode = (iter != junkNodesIndexes.end()) ? true : false;
#ifdef Debug
    auto name = (obf_node->name.size() != 0) ? obf_node->name.c_str() : "none";
    MS_LOG(INFO) << "#" << i << ", Node name:" << name
                 << ", Prim type: " << schema::EnumNamePrimitiveType(obf_node->primitive->value.type)
                 << ", input size: " << obf_node->inputIndex.size() << ", output size: " << obf_node->outputIndex.size()
                 << ", QuantType: " << schema::EnumNameQuantType(obf_node->quantType) << ", isJunk: " << isJunkNode;
#endif
    if (ObfuscateNodeIndex(obf_node, obf_meta_graph->allTensors.size(), isJunkNode) != RET_OK) {
      MS_LOG(ERROR) << "ObfuscateNodeIndex failed.";
      return false;
    }
    if (isJunkNode)
      obf_meta_data->nodeTypes.emplace_back(schema::NodeStat_JUNK);
    else {
      obf_meta_data->nodeTypes.emplace_back(schema::NodeStat_OBF);
    }
    obf_meta_data->primTypes.emplace_back(orig_op_type);
    if (ObfuscatePrimitive(obf_node->primitive) != RET_OK) {
      MS_LOG(ERROR) << "ObfuscatePrimitive failed.";
      return false;
    }
    // obfuscate node name
    obf_node->name = GetRandStr(RANDOM_STR_LEN);
#ifdef Debug
    MS_LOG(INFO) << "#" << i << ", Node name:" << name
                 << ", Prim type: " << schema::EnumNamePrimitiveType(obf_node->primitive->value.type)
                 << ", input size: " << obf_node->inputIndex.size() << ", output size: " << obf_node->outputIndex.size()
                 << ", QuantType: " << schema::EnumNameQuantType(obf_node->quantType) << ", isJunk: " << isJunkNode;
#endif
  }
  return true;
}

bool Obfuscator::ObfuscateTensors(const schema::MetaGraph *meta_graph,
                                  std::unique_ptr<schema::MetaGraphT> &obf_meta_graph,
                                  std::unique_ptr<schema::ObfMetaDataT> &obf_meta_data) {
  size_t orig_tensors_size = obf_meta_graph->allTensors.size();
  size_t obf_tensors_num = orig_tensors_size * obfDegree + 1;
  // add junk tensors
  for (size_t i = 0; i < obf_tensors_num; i++) {
    uint32_t num = 0;
    size_t randIdx = 0;
    if (ReadRandomBytes((unsigned char *)&num, sizeof(num)) == RET_OK) {
      randIdx = num % orig_tensors_size;
    } else {
      MS_LOG(ERROR) << "Get random bytes failed";
      return false;
    }
    auto tensor = std::make_unique<schema::TensorT>();
    tensor->nodeType = obf_meta_graph->allTensors[randIdx]->nodeType;
    tensor->format = obf_meta_graph->allTensors[randIdx]->format;
    tensor->dataType = obf_meta_graph->allTensors[randIdx]->dataType;
    tensor->dims = obf_meta_graph->allTensors[randIdx]->dims;
    tensor->offset = obf_meta_graph->allTensors[randIdx]->offset;
    tensor->name = "tensor_" + std::to_string(i) + "_" + std::to_string(randIdx);
    junkTensorsIndexes.emplace_back(obf_meta_graph->allTensors.size());
    obf_meta_graph->allTensors.emplace_back(std::move(tensor));
  }

  // add junk tensors to subgraph
  if (meta_graph->subGraph() != nullptr) {
    auto sub_graph_size = meta_graph->subGraph()->size();
    for (size_t i = 0; i < this->junkTensorsIndexes.size(); i++) {
      uint32_t randNum = 0;
      if (ReadRandomBytes((unsigned char *)&randNum, sizeof(randNum)) == RET_OK) {
        randNum = randNum % sub_graph_size;
      } else {
        MS_LOG(INFO) << "Read Random Bytes failed.";
      }
      MS_ASSERT(randNum < sub_graph_size);
      obf_meta_graph->subGraph[randNum]->tensorIndices.push_back(junkTensorsIndexes[i]);
    }
  }
  all_tensors_num = obf_meta_graph->allTensors.size();

  for (size_t i = 0; i < obf_meta_graph->allTensors.size(); ++i) {
    std::vector<size_t>::iterator iter;
    iter = find(junkTensorsIndexes.begin(), junkTensorsIndexes.end(), i);
    if (iter != junkTensorsIndexes.end())
      obf_meta_data->tensorTypes.emplace_back(schema::TensorStat_JUNK);
    else {
      obf_meta_data->tensorTypes.emplace_back(schema::TensorStat_NOBF);
    }
    auto tensor = obf_meta_graph->allTensors[i].get();
    bool isInputTensor = false;
    bool isOutputTensor = false;
    for (size_t j = 0; j < obf_meta_graph->inputIndex.size(); ++j) {
      if (i == obf_meta_graph->inputIndex[j]) {
        isInputTensor = true;
        break;
      }
    }
    for (size_t j = 0; j < obf_meta_graph->outputIndex.size(); ++j) {
      if (i == obf_meta_graph->outputIndex[j]) {
        isOutputTensor = true;
        break;
      }
    }
    if (!isInputTensor && !isOutputTensor) {
      tensor->name = GetRandStr(RANDOM_STR_LEN);
    }
#ifdef Debug
    MS_LOG(INFO) << "#" << i << ", Tensor name: " << tensor->name << ", refCount:" << tensor->refCount
                 << ", format:" << schema::EnumNameFormat(tensor->format) << ", dim sizes: " << tensor->dims.size()
                 << ", data size: " << tensor->data.size() << ", data type: " << tensor->dataType
                 << ", tensor stat: " << obf_meta_data->tensorTypes[i];
#endif
  }
  return true;
}

int Obfuscator::ReMappingMetaGraphIndices(std::unique_ptr<schema::MetaGraphT> &obf_meta_graph) {
  if (this->tensor_indices_mapping.size() == 0) {
    MS_LOG(ERROR) << "tensor_indices_mapping is null.";
    return RET_ERROR;
  }

  // remapping metagraph indices
  for (size_t i = 0; i < obf_meta_graph->inputIndex.size(); ++i) {
    auto origIdx = obf_meta_graph->inputIndex[i];
    obf_meta_graph->inputIndex[i] = this->tensor_indices_mapping[origIdx];
  }
  for (size_t i = 0; i < obf_meta_graph->outputIndex.size(); ++i) {
    auto origIdx = obf_meta_graph->outputIndex[i];
    obf_meta_graph->outputIndex[i] = this->tensor_indices_mapping[origIdx];
  }
  // remapping node indices
  for (auto &node : obf_meta_graph->nodes) {
    for (size_t i = 0; i < static_cast<size_t>(node->inputIndex.size()); i++) {
      auto origIdx = node->inputIndex[i];
      node->inputIndex[i] = this->tensor_indices_mapping[origIdx];
    }
    for (size_t i = 0; i < static_cast<size_t>(node->outputIndex.size()); i++) {
      auto origIdx = node->outputIndex[i];
      node->outputIndex[i] = this->tensor_indices_mapping[origIdx];
    }
  }
  // remapping subgraph indices
  for (auto &sub_graph : obf_meta_graph->subGraph) {
    for (size_t i = 0; i < static_cast<size_t>(sub_graph->inputIndices.size()); i++) {
      auto origIdx = sub_graph->inputIndices[i];
      sub_graph->inputIndices[i] = this->tensor_indices_mapping[origIdx];
    }
    for (size_t i = 0; i < static_cast<size_t>(sub_graph->outputIndices.size()); i++) {
      auto origIdx = sub_graph->outputIndices[i];
      sub_graph->outputIndices[i] = this->tensor_indices_mapping[origIdx];
    }
    for (size_t i = 0; i < static_cast<size_t>(sub_graph->tensorIndices.size()); i++) {
      auto origIdx = sub_graph->tensorIndices[i];
      sub_graph->tensorIndices[i] = this->tensor_indices_mapping[origIdx];
    }
  }
  return RET_OK;
}

int Obfuscator::ObfuscateSubGraph(const schema::SubGraph *sub_graph,
                                  std::unique_ptr<schema::SubGraphT> &obf_sub_graph) {
  if (sub_graph->name() == nullptr || sub_graph->inputIndices() == nullptr || sub_graph->outputIndices() == nullptr ||
      sub_graph->nodeIndices() == nullptr || sub_graph->tensorIndices() == nullptr) {
    MS_LOG(ERROR) << "sub_graph is invalid.";
    return RET_ERROR;
  }

  if (sub_graph->name() != nullptr) {
    obf_sub_graph->name = GetRandStr(RANDOM_STR_LEN);
  }
  // obfuscate inputIndices
  auto inputIndices = sub_graph->inputIndices();
  if (inputIndices != nullptr) {
    obf_sub_graph->inputIndices.clear();
    for (size_t i = 0; i < inputIndices->size(); i++) {
      uint32_t randNum = 0;
      uint32_t obfIdx = (*inputIndices)[i];
      if (ObfuscateIndex(obfIdx, this->all_tensors_num, randNum) != RET_OK) {
        MS_LOG(ERROR) << "Obfuscate Index failed.";
        return RET_ERROR;
      }
      obf_sub_graph->inputIndices.push_back(obfIdx);
      this->masking.emplace_back(randNum);
    }
  }
  // obfuscate outputIndices
  auto outputIndices = sub_graph->outputIndices();
  if (outputIndices != nullptr) {
    obf_sub_graph->outputIndices.clear();
    for (size_t i = 0; i < outputIndices->size(); i++) {
      uint32_t randNum = 0;
      uint32_t obfIdx = (*outputIndices)[i];
      if (ObfuscateIndex(obfIdx, this->all_tensors_num, randNum) != RET_OK) {
        MS_LOG(ERROR) << "Obfuscate Index failed.";
        return RET_ERROR;
      }
      obf_sub_graph->outputIndices.push_back(obfIdx);
      this->masking.emplace_back(randNum);
    }
  }
  // remapping nodeIndices
  for (size_t i = 0; i < obf_sub_graph->nodeIndices.size(); i++) {
    uint32_t randNum = 0;
    uint32_t obfIdx = obf_sub_graph->nodeIndices[i];
    if (ObfuscateIndex(obfIdx, this->all_nodes_num, randNum) != RET_OK) {
      MS_LOG(ERROR) << "Obfuscate Index failed.";
      return RET_ERROR;
    }
    obf_sub_graph->nodeIndices[i] = obfIdx;
    masking.emplace_back(randNum);
  }
  // remapping tensorIndices
  for (size_t i = 0; i < obf_sub_graph->tensorIndices.size(); i++) {
    uint32_t randNum = 0;
    uint32_t obfIdx = obf_sub_graph->tensorIndices[i];
    if (ObfuscateIndex(obfIdx, this->all_tensors_num, randNum) != RET_OK) {
      MS_LOG(ERROR) << "Obfuscate Index failed.";
      return RET_ERROR;
    }
    obf_sub_graph->tensorIndices[i] = obfIdx;
  }
  return RET_OK;
}

int Obfuscator::VersionVerify(flatbuffers::Verifier *verify) {
  if (verify == nullptr) {
    MS_LOG(ERROR) << "verify is null.";
    return RET_ERROR;
  }
  if (schema::VerifyMetaGraphBuffer(*verify)) {
    return SCHEMA_VERSION::SCHEMA_CUR;
  }
#ifdef ENABLE_V0
  if (schema::v0::VerifyMetaGraphBuffer(*verify)) {
    return SCHEMA_VERSION::SCHEMA_V0;
  }
#endif
  return SCHEMA_VERSION::SCHEMA_INVALID;
}

schema::MetaGraphT *Obfuscator::ObfuscateMetaGraph(std::unique_ptr<obfuscator::Flags> &flags, char *buf) {
  auto obfMetaData = std::make_unique<schema::ObfMetaDataT>();
  auto nodeObfMode = std::make_unique<schema::NodeObfModeT>();
  nodeObfMode->dimMasking = false;
  nodeObfMode->inputOutputRandomAdd = true;
  nodeObfMode->inputOutputRandomPerm = true;
  obfMetaData->nodeObf = std::move(nodeObfMode);

  auto tensorObfMode = std::make_unique<schema::TensorObfModeT>();
  tensorObfMode->weightMasking = false;
  obfMetaData->tensorObf = std::move(tensorObfMode);
  obfDegree = flags->obfDegree;

  const schema::MetaGraph *meta_graph = reinterpret_cast<const schema::MetaGraph *>(schema::GetMetaGraph(buf));
  if (meta_graph == nullptr) {
    MS_LOG(ERROR) << "meta_graph is nullptr!";
    return nullptr;
  }

  auto obf_meta_graphT = mindspore::schema::UnPackMetaGraph(buf);
  if (meta_graph->name() != nullptr) {
    obf_meta_graphT->name = GetRandStr(RANDOM_STR_LEN);
    MS_LOG(INFO) << obf_meta_graphT->name.c_str();
  }

  if (!ObfuscateTensors(meta_graph, obf_meta_graphT, obfMetaData)) {
    MS_LOG(ERROR) << "obfuscate tensors failed";
    obf_meta_graphT = nullptr;
    return nullptr;
  }
  if (!ObfuscateNodes(meta_graph, obf_meta_graphT, obfMetaData)) {
    MS_LOG(ERROR) << "obfuscate nodes failed";
    obf_meta_graphT = nullptr;
    return nullptr;
  }

  if (meta_graph->subGraph() != nullptr) {
    auto sub_graphs = meta_graph->subGraph();
    for (size_t i = 0; i < sub_graphs->size(); i++) {
      auto sub_graph = sub_graphs->template GetAs<schema::SubGraph>(i);
      if (ObfuscateSubGraph(sub_graph, obf_meta_graphT->subGraph[i]) != RET_OK) {
        MS_LOG(ERROR) << "obfuscate subgraph failed";
        obf_meta_graphT = nullptr;
        return nullptr;
      }
    }
  }

  std::string encrypt_file = flags->encryptFile;
  std::string decrypt_file = flags->decryptFile;
  int ret = SetObfuscateMetaData(obf_meta_graphT, obfMetaData, flags->encryptMetaData, encrypt_file, decrypt_file);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Set Obfuscate MetaData failed!";
    obf_meta_graphT = nullptr;
    return nullptr;
  }
  return obf_meta_graphT.release();
}

int Obfuscator::SetObfuscateMetaData(std::unique_ptr<schema::MetaGraphT> &obf_meta_graphT,
                                     std::unique_ptr<schema::ObfMetaDataT> &obf_meta_dataT, bool encryptMetaData,
                                     const std::string &encrypt_file, const std::string &decrypt_file) {
  for (size_t i = 0; i < masking.size(); i++) {
    obf_meta_dataT->maskingValue.emplace_back(this->masking[i]);
  }
  auto obf_meta_data = obf_meta_dataT.release();
  flatbuffers::FlatBufferBuilder obf_builder(1024);
  auto obf_offset = mindspore::schema::ObfMetaData::Pack(obf_builder, obf_meta_data);
  obf_builder.Finish(obf_offset);
  size_t size = obf_builder.GetSize();
  auto obf_content = obf_builder.GetBufferPointer();
  MS_LOG(INFO) << "obfMetaData size: " << size;
  delete (obf_meta_data);
  /*
  if (encryptMetaData) {
    wb_aes_ctx *ctx_enc;
    u_int8_t iv[16];
    uint32_t out_len;
    u_int8_t *encryt_content = NULL;

    ctx_enc = ::wb_aes_ctx_new();
    if (ctx_enc == nullptr) {
      MS_LOG(ERROR) << "new wb_aes ctx failed.";
      return RET_ERROR;
    }
    if (::wb_aes_load_table(ctx_enc, encrypt_file.c_str()) != 0) {
      MS_LOG(ERROR) << "Error loading enc_table.";
      wb_aes_ctx_release(ctx_enc);
      return RET_ERROR;
    }
    if (ReadRandomBytes(iv, 16) != RET_OK) {
      MS_LOG(ERROR) << "Get init vector for encryption failed.";
      wb_aes_ctx_release(ctx_enc);
      return RET_ERROR;
    }
    encryt_content = new u_int8_t[size + 32];
    for (int i = 0; i < 16; i++) encryt_content[i] = iv[i];
    if (::wb_aes_encrypt_cbc(ctx_enc, iv, obf_content, size, encryt_content + 16, &out_len)) {
      MS_LOG(ERROR) << "error in cbc_encryption.";
      wb_aes_ctx_release(ctx_enc);
      return RET_ERROR;
    }
    MS_LOG(INFO) << "encrypted obfMetaData size: " << out_len + 16;
    obf_meta_graphT->obfMetaData.assign(encryt_content, encryt_content + out_len + 16);
    obf_meta_graphT->encrypt = true;
    wb_aes_ctx_release(ctx_enc);
    auto decryptTable = mindspore::lite::ReadFile(decrypt_file.c_str(), &size);
    if (decryptTable == nullptr) {
      MS_LOG(ERROR) << "the decrypt table is nullptr";
      return RET_ERROR;
    }
    initKeyMaterial[0] = initKeyMaterial[13] - initKeyMaterial[10];
    initKeyMaterial[1] = initKeyMaterial[8] + initKeyMaterial[7];
    initKeyMaterial[2] = initKeyMaterial[14] + initKeyMaterial[5];
    initKeyMaterial[3] = initKeyMaterial[10] & initKeyMaterial[7];
    initKeyMaterial[4] = initKeyMaterial[15] & initKeyMaterial[10];
    initKeyMaterial[5] = initKeyMaterial[15] << initKeyMaterial[2];
    initKeyMaterial[6] = initKeyMaterial[4] - initKeyMaterial[14];
    initKeyMaterial[7] = initKeyMaterial[6] | initKeyMaterial[4];
    initKeyMaterial[8] = initKeyMaterial[7] | initKeyMaterial[15];
    initKeyMaterial[9] = initKeyMaterial[3] - initKeyMaterial[14];
    initKeyMaterial[10] = initKeyMaterial[11] | initKeyMaterial[8];
    initKeyMaterial[11] = initKeyMaterial[11] | initKeyMaterial[5];
    initKeyMaterial[12] = initKeyMaterial[5] & initKeyMaterial[12];
    initKeyMaterial[13] = initKeyMaterial[12] << initKeyMaterial[7];
    initKeyMaterial[14] = initKeyMaterial[12] ^ initKeyMaterial[0];
    initKeyMaterial[15] = initKeyMaterial[8] | initKeyMaterial[8];
    for (unsigned int i = 0; i < size; i++) {
      int j = i % 16;
      decryptTable[i] ^= initKeyMaterial[j];
    }
    obf_meta_graphT->decryptTable.assign(decryptTable, decryptTable + size);
    delete[](decryptTable);
    delete[](encryt_content);
  }
  else {
    obf_meta_graphT->obfMetaData.assign(obf_content, obf_content + size);
  }
  */
  obf_meta_graphT->obfMetaData.assign(obf_content, obf_content + size);
  obf_meta_graphT->obfuscate = true;
  return RET_OK;
}

int RunObfuscator(int argc, const char **argv) {
  std::unique_ptr<obfuscator::Flags> flags(new (std::nothrow) obfuscator::Flags);
  if (flags == nullptr) {
    MS_LOG(ERROR) << "NEW FLAGS ERROR:" << RET_MEMORY_FAILED << " " << GetErrorInfo(RET_MEMORY_FAILED) << std::endl;
    std::cout << "NEW FLAGS ERROR:" << RET_MEMORY_FAILED << " " << GetErrorInfo(RET_MEMORY_FAILED) << std::endl;
    return RET_MEMORY_FAILED;
  }
  auto status = flags->Init(argc, argv);
  if (status != RET_OK) {
    if (status != RET_SUCCESS_EXIT) {
      MS_LOG(ERROR) << "OBFUSCATOR::FLAGS INIT FAILED:" << status << " " << GetErrorInfo(status) << std::endl;
    }
    std::cout << GetErrorInfo(status) << std::endl;
    return status;
  }
  size_t size = 0;
  auto buf = mindspore::lite::ReadFile(flags->modelFile.c_str(), &size);
  if (buf == nullptr) {
    MS_LOG(ERROR) << "the file buffer is nullptr";
    return RET_ERROR;
  }
  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  int schema_version = Obfuscator::VersionVerify(&verify);
  MS_LOG(INFO) << "schema_version:" << schema_version;
  if (schema_version == SCHEMA_INVALID) {
    MS_LOG(ERROR) << "The buffer is invalid and fail to create graph.";
    status = RET_ERROR;
  }
#ifdef ENABLE_V0
  if (schema_version == SCHEMA_V0) {
    MS_LOG(ERROR) << "SCHEMA_V0 is not supported for Model obfuscation.";
    status = RET_ERROR;
  }
#endif
  if (status != RET_OK) {
    delete[](buf);
    return status;
  }
  schema::MetaGraphT *obf_graph = nullptr;
  Obfuscator msObfuscator;
  obf_graph = msObfuscator.ObfuscateMetaGraph(flags, buf);
  delete[](buf);
  if (obf_graph == nullptr) {
    MS_LOG(ERROR) << "OBFUSCATE MODEL "
                  << flags->modelFile.substr(flags->modelFile.find_last_of(DELIM_SLASH) + 1).c_str() << " FAILED!";
    std::cout << "OBFUSCATE MODEL " << flags->modelFile.substr(flags->modelFile.find_last_of(DELIM_SLASH) + 1).c_str()
              << " FAILED!" << std::endl;
    return RET_ERROR;
  }
  status = MetaGraphSerializer::Save(*obf_graph, flags->outputFile);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "SAVE GRAPH FAILED:" << status << " " << GetErrorInfo(status);
    std::cout << "SAVE GRAPH FAILED:" << status << " " << GetErrorInfo(status) << std::endl;
    delete obf_graph;
    return status;
  }

  delete obf_graph;
  MS_LOG(INFO) << "OBFUSCATE MODEL " << flags->modelFile.substr(flags->modelFile.find_last_of(DELIM_SLASH) + 1).c_str()
               << " SUCCESS!";
  std::cout << "OBFUSCATE MODEL " << flags->modelFile.substr(flags->modelFile.find_last_of(DELIM_SLASH) + 1).c_str()
            << " SUCCESS!" << std::endl;
  return status;
}
}  // namespace lite
}  // namespace mindspore
