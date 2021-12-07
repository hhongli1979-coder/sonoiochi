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

#include "schema/inner/model_generated.h"
#include "include/deobfuscator.h"
#include "wb_aes/wb_aes_decrypt.h"
#include "schema/obf_metadata_generated.h"
#include "securec/include/securec.h"
#include "include/errorcode.h"
#include "src/common/log_adapter.h"
#include "primitive/primitive_obfuscator.h"
#include "primitive/conv2d_obfuscator.h"
#include "primitive/pooling_obfuscator.h"
#include "primitive/reshape_obfuscator.h"
#include "primitive/softmax_obfuscator.h"
#include "primitive/add_obfuscator.h"
#include "primitive/mul_obfuscator.h"
#include "primitive/eltwise_obfuscator.h"
#include "primitive/activation_obfuscator.h"
#include "primitive/scale_obfuscator.h"
#include "primitive/prelu_obfuscator.h"
#include "primitive/fullconnection_obfuscator.h"
#include "primitive/concat_obfuscator.h"
#include "primitive/matmul_obfuscator.h"
#include "primitive/transpose_obfuscator.h"
#include "primitive/bias_add_obfuscator.h"
#include "primitive/deconv2d_obfuscator.h"
#include "primitive/fused_batchnorm_obfuscator.h"
#include "primitive/batch_norm_obfuscator.h"
#include "primitive/reduce_fusion_obfuscator.h"

#ifdef ENABLE_V0
#include "schema/model_v0_generated.h"
#endif

namespace mindspore::lite {

void DeObfuscator::Free() {
  if (this->obf_meta_data_ != nullptr) {
    free(this->obf_meta_data_);
    this->obf_meta_data_ = nullptr;
  }
}

bool InitModelDeObfuscator(Model *model, DeObfuscator *model_deobf, const flatbuffers::Vector<uint8_t> *meta_data,
                           const flatbuffers::Vector<uint8_t> *decrypt_table, size_t node_num) {
  unsigned char *obf_meta_buf;
  uint32_t size;

  auto src_buf_size = meta_data->size();
  if (src_buf_size == 0) {
    MS_LOG(ERROR) << "obfMetaData is empty.";
    return false;
  }
  auto src_buf = meta_data->data();

  obf_meta_buf = reinterpret_cast<unsigned char *>(malloc(src_buf_size));
  if (obf_meta_buf == nullptr) {
    MS_LOG(ERROR) << "new obfMetaData buf failed.";
    return false;
  }
  if (decrypt_table != nullptr) {
    if (decrypt_table->size() == 0) {
      MS_LOG(ERROR) << "decrypt table is empty.";
      free(obf_meta_buf);
      return false;
    }
    unsigned char keyMaterial[16] = {0};
    memcpy_s(keyMaterial, 16, initKeyMaterial, 16);
    keyMaterial[0] = keyMaterial[13] - keyMaterial[10];
    keyMaterial[1] = keyMaterial[8] + keyMaterial[7];
    keyMaterial[2] = keyMaterial[14] + keyMaterial[5];
    keyMaterial[3] = keyMaterial[10] & keyMaterial[7];
    keyMaterial[4] = keyMaterial[15] & keyMaterial[10];
    keyMaterial[5] = keyMaterial[15] << keyMaterial[2];
    keyMaterial[6] = keyMaterial[4] - keyMaterial[14];
    keyMaterial[7] = keyMaterial[6] | keyMaterial[4];
    keyMaterial[8] = keyMaterial[7] | keyMaterial[15];
    keyMaterial[9] = keyMaterial[3] - keyMaterial[14];
    keyMaterial[10] = keyMaterial[11] | keyMaterial[8];
    keyMaterial[11] = keyMaterial[11] | keyMaterial[5];
    keyMaterial[12] = keyMaterial[5] & keyMaterial[12];
    keyMaterial[13] = keyMaterial[12] << keyMaterial[7];
    keyMaterial[14] = keyMaterial[12] ^ keyMaterial[0];
    keyMaterial[15] = keyMaterial[8];
    unsigned char decryptTable[decrypt_table->size()];
    memcpy_s(decryptTable, decrypt_table->size(), decrypt_table->data(), decrypt_table->size());
    for (unsigned int i = 0; i < decrypt_table->size(); i++) {
      int j = i % 16;
      decryptTable[i] ^= keyMaterial[j];
    }
    MS_ASSERT(src_buf_size - IV_SIZE > 0);
    uint32_t plain_len = src_buf_size - IV_SIZE;
    uint8_t iv[IV_SIZE];
    wb_aes_ctx *ctx_dec;
    ctx_dec = wb_aes_ctx_new();
    if (ctx_dec == nullptr) {
      MS_LOG(ERROR) << "new wb_aes ctx failed.";
      free(obf_meta_buf);
      return false;
    }
    // load wb_aes table
    if (::wb_aes_load_table_from_memory(ctx_dec, decryptTable, decrypt_table->size()) != 0) {
      MS_LOG(ERROR) << "wb_aes load table failed.";
      wb_aes_ctx_release(ctx_dec);
      free(obf_meta_buf);
      return false;
    }
    for (int i = 0; i < 16; i++) iv[i] = *(src_buf + i);
    if (::wb_aes_decrypt_cbc(ctx_dec, iv, src_buf + IV_SIZE, plain_len, obf_meta_buf, &size) != 0) {
      MS_LOG(ERROR) << "wb_aes cbc decryption failed.";
      wb_aes_ctx_release(ctx_dec);
      free(obf_meta_buf);
      return false;
    }
    obf_meta_buf[size] = '\0';
    wb_aes_ctx_release(ctx_dec);
  } else {
    memcpy_s(obf_meta_buf, src_buf_size, src_buf, src_buf_size);
    size = src_buf_size;
  }

  flatbuffers::Verifier verify((const uint8_t *)obf_meta_buf, size);
  if (!schema::VerifyObfMetaDataBuffer(verify)) {
    MS_LOG(ERROR) << "Invalid obfMetaData!";
    free(obf_meta_buf);
    return false;
  }

  model_deobf->obf_meta_data_ = obf_meta_buf;

  const schema::ObfMetaData *obf_meta_data =
    reinterpret_cast<const schema::ObfMetaData *>(schema::GetObfMetaData(model_deobf->obf_meta_data_));

  auto primTypes = obf_meta_data->primTypes();
  auto nodeStats = obf_meta_data->nodeTypes();

  MS_ASSERT(node_num == nodeStats->size());
  MS_ASSERT(node_num == primTypes->size());

  for (size_t i = 0; i < obf_meta_data->primTypes()->size(); i++) {
    model->all_prims_type_.push_back((*primTypes)[i]);
  }

  for (size_t i = 0; i < nodeStats->size(); i++) {
    model->all_nodes_stat_.push_back((*nodeStats)[i]);
  }

  return true;
}

int DeObfuscateModel(Model *model, DeObfuscator *model_deobf) {
  if (model == nullptr || model_deobf == nullptr) {
    MS_LOG(ERROR) << "model or model deobfuscator is null.";
    return RET_ERROR;
  }
  if (model_deobf->obf_meta_data_ == nullptr) {
    MS_LOG(ERROR) << "obf meta data is null.";
    return RET_ERROR;
  }
  if (!DeObfuscateTensors(model, model_deobf)) {
    MS_LOG(ERROR) << "deobfuscate tensors failed.";
    return RET_ERROR;
  }
  if (!DeObfuscateNodes(model, model_deobf)) {
    MS_LOG(ERROR) << "deobfuscate nodes failed.";
    return RET_ERROR;
  }
  for (size_t i = 0; i < model->sub_graphs_.size(); i++) {
    auto subGraph = model->sub_graphs_[i];
    int ret = DeObfuscateSubGraph(subGraph, model, model_deobf);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "deobfuscate subgraph wrong.";
      return ret;
    }
  }
  return RET_OK;
}

bool DeObfuscateTensors(Model *model, DeObfuscator *model_deobf) {
  const schema::ObfMetaData *obf_meta_data =
    reinterpret_cast<const schema::ObfMetaData *>(schema::GetObfMetaData(model_deobf->obf_meta_data_));

  MS_ASSERT(model->all_tensors_.size() == obf_meta_data->tensorTypes()->size());
  std::vector<mindspore::schema::Tensor *> all_tensors;
  auto tensorTypes = obf_meta_data->tensorTypes();
  for (size_t i = 0; i < model->all_tensors_.size(); ++i) {
    auto tensorType = (schema::TensorStat)(*tensorTypes)[i];
    if (tensorType != schema::TensorStat_JUNK) {
      all_tensors.push_back(model->all_tensors_[i]);
    } else {
      model_deobf->junk_tensor_Indices_.push_back(i);
    }
  }
  model->all_tensors_.clear();
  for (auto &tensor : all_tensors) {
    model->all_tensors_.push_back(tensor);
  }
  all_tensors.clear();
#ifdef Debug
  for (size_t i = 0; i < model->all_tensors_.size(); ++i) {
    auto tensor = model->all_tensors_[i];
    auto name = (tensor->name() != nullptr) ? tensor->name()->c_str() : "none";
    MS_LOG(INFO) << "#" << i << ", Tensor name: " << name << ", refCount:" << tensor->refCount()
                 << ", format:" << schema::EnumNameFormat(tensor->format());
  }
#endif
  return true;
}

int DeObfuscateIndex(uint32_t &orig_index, uint32_t modulus, DeObfuscator *model_deobf) {
  if (model_deobf->masking_values_.empty()) {
    MS_LOG(ERROR) << "masking values is empty!";
    return RET_ERROR;
  } else {
    uint32_t randNum = model_deobf->masking_values_[0];
    orig_index = (orig_index - randNum % modulus + modulus) % modulus;
    model_deobf->masking_values_.erase(model_deobf->masking_values_.begin());
  }
  return RET_OK;
}

bool DeObfuscateNodes(Model *model, DeObfuscator *model_deobf) {
  std::vector<Model::Node *> all_nodes;
  std::vector<Model::Node *> junk_nodes;
  const schema::ObfMetaData *obf_meta_data =
    reinterpret_cast<const schema::ObfMetaData *>(schema::GetObfMetaData(model_deobf->obf_meta_data_));
  MS_ASSERT(model->all_nodes_.size() == obf_meta_data->nodeTypes()->size());
  MS_ASSERT(model->all_nodes_.size() == obf_meta_data->primTypes()->size());

  auto masking_values = obf_meta_data->maskingValue();
  for (size_t i = 0; i < masking_values->size(); i++) {
    model_deobf->masking_values_.push_back((*masking_values)[i]);
  }

  // remove junk nodes
  // unmasking input/output indexes
  // remove junk input/out indexes
  auto all_nodes_type = obf_meta_data->nodeTypes();
  for (size_t i = 0; i < model->all_nodes_.size(); ++i) {
    auto obf_node = model->all_nodes_[i];
    auto node_type = (schema::NodeStat)(*all_nodes_type)[i];
    bool isJunkNode = (node_type == schema::NodeStat_JUNK) ? true : false;
    if (!isJunkNode && node_type == schema::NodeStat_OBF) {
      if (DeObfuscateNodeIndex(obf_node, model_deobf, model_deobf->all_tensor_size_) != RET_OK) {
        MS_LOG(ERROR) << "DeObfuscate Node Index failed.";
        return false;
      }
#ifdef Debug
      auto prim_type = (schema::PrimitiveType)(*obf_meta_data->primTypes())[i];
      auto name = (obf_node->name_.size() != 0) ? obf_node->name_.c_str() : "none";
      MS_LOG(INFO) << "#" << i << ", Node name:" << name << ", Prim type: " << schema::EnumNamePrimitiveType(prim_type)
                   << ", input size: " << obf_node->input_indices_.size()
                   << ", output size: " << obf_node->output_indices_.size();
#endif
      all_nodes.push_back(obf_node);
    } else {
      junk_nodes.push_back(obf_node);
      model_deobf->junk_node_Indices_.push_back(i);
    }
  }
  model->all_nodes_.clear();
  for (auto &node : all_nodes) {
    model->all_nodes_.push_back(node);
  }
  all_nodes.clear();
  for (auto &node : junk_nodes) {
    delete node;
  }
  junk_nodes.clear();
  return true;
}

int DeObfuscateNodeIndex(Model::Node *node, DeObfuscator *model_deobf, uint32_t all_tensors_num) {
  auto obf_input_indices = node->input_indices_;
  std::vector<uint32_t> input_indices;
  auto obf_output_indices = node->output_indices_;
  std::vector<uint32_t> output_indices;

  // unmasking input and output index of node
  for (size_t i = 0; i < obf_input_indices.size(); i++) {
    uint32_t origIdx = obf_input_indices[i];
    if (DeObfuscateIndex(origIdx, all_tensors_num, model_deobf) != RET_OK) {
      MS_LOG(ERROR) << "DeObfuscateIndex failed.";
      return RET_ERROR;
    }
    std::vector<uint32_t>::iterator iter;
    iter = find(model_deobf->junk_tensor_Indices_.begin(), model_deobf->junk_tensor_Indices_.end(), origIdx);
    if (iter == model_deobf->junk_tensor_Indices_.end()) input_indices.push_back(origIdx);
  }
  node->input_indices_.clear();
  for (auto iter = input_indices.begin(); iter != input_indices.end(); ++iter) {
    node->input_indices_.push_back(*iter);
  }
  input_indices.clear();

  for (size_t i = 0; i < obf_output_indices.size(); i++) {
    uint32_t origIdx = obf_output_indices[i];
    if (DeObfuscateIndex(origIdx, all_tensors_num, model_deobf) != RET_OK) {
      MS_LOG(ERROR) << "DeObfuscateIndex failed.";
      return RET_ERROR;
    }
    auto = find(model_deobf->junk_tensor_Indices_.begin(), model_deobf->junk_tensor_Indices_.end(), origIdx);
    if (iter == model_deobf->junk_tensor_Indices_.end()) output_indices.push_back(origIdx);
  }
  node->output_indices_.clear();
  for (iter = output_indices.begin(); iter != output_indices.end(); ++iter) {
    node->output_indices_.push_back(*iter);
  }
  output_indices.clear();
  return RET_OK;
}

int DeObfuscateSubGraph(Model::SubGraph *subGraph, Model *model, DeObfuscator *model_deobf) {
  if (!model_deobf->with_sub_graph_) {
    if (subGraph == nullptr || model == nullptr) {
      MS_LOG(ERROR) << "subGraph or model is nullptr!";
      return RET_ERROR;
    }
    auto node_count = model->all_nodes_.size();
    subGraph->node_indices_.clear();
    for (uint32_t i = 0; i < node_count; ++i) {
      subGraph->node_indices_.push_back(i);
    }
    auto tensor_count = model->all_tensors_.size();
    subGraph->tensor_indices_.clear();
    for (uint32_t i = 0; i < tensor_count; ++i) {
      subGraph->tensor_indices_.push_back(i);
    }
  } else {
    uint32_t all_tensor_num = model_deobf->all_tensor_size_;
    uint32_t all_node_num = model_deobf->all_node_size_;
    // unmasking inputIndices and outputIndices of subgraph
    for (size_t i = 0; i < subGraph->input_indices_.size(); i++) {
      uint32_t origIdx = subGraph->input_indices_[i];
      if (DeObfuscateIndex(origIdx, all_tensor_num, model_deobf) != RET_OK) {
        MS_LOG(ERROR) << "DeObfuscateIndex failed.";
        return RET_ERROR;
      }
      subGraph->input_indices_[i] = origIdx;
    }
    for (size_t i = 0; i < subGraph->output_indices_.size(); i++) {
      uint32_t origIdx = subGraph->output_indices_[i];
      if (DeObfuscateIndex(origIdx, all_tensor_num, model_deobf) != RET_OK) {
        MS_LOG(ERROR) << "DeObfuscateIndex failed.";
        return RET_ERROR;
      }
      subGraph->output_indices_[i] = origIdx;
    }

    // unmasking nodeIndices of subgraph
    std::vector<uint32_t> node_indices;
    for (size_t i = 0; i < subGraph->node_indices_.size(); i++) {
      uint32_t origIdx = subGraph->node_indices_[i];
      if (DeObfuscateIndex(origIdx, all_node_num, model_deobf) != RET_OK) {
        MS_LOG(ERROR) << "DeObfuscateIndex failed.";
        return RET_ERROR;
      }
      std::vector<uint32_t>::iterator iter =
        find(model_deobf->junk_node_Indices_.begin(), model_deobf->junk_node_Indices_.end(), origIdx);
      if (iter == model_deobf->junk_node_Indices_.end()) node_indices.push_back(origIdx);
    }
    subGraph->node_indices_.clear();
    for (auto iter = node_indices.begin(); iter != node_indices.end(); ++iter) {
      subGraph->node_indices_.push_back(*iter);
    }
    node_indices.clear();

    // unmasking tensorIndices of subgraph
    std::set<uint32_t> tensor_indices;
    for (size_t i = 0; i < subGraph->node_indices_.size(); i++) {
      auto node_index = subGraph->node_indices_[i];
      auto node = model->all_nodes_[node_index];
      for (size_t j = 0; j < node->input_indices_.size(); j++) tensor_indices.insert(node->input_indices_[j]);
      for (size_t j = 0; j < node->output_indices_.size(); j++) tensor_indices.insert(node->output_indices_[j]);
    }
    subGraph->tensor_indices_.clear();
    for (std::set<uint32_t>::iterator iter = tensor_indices.begin(); iter != tensor_indices.end(); ++iter) {
      subGraph->tensor_indices_.push_back(*iter);
    }
    tensor_indices.clear();
  }
  return RET_OK;
}

bool DeObfuscatePrimitive(const schema::Primitive *src_prim, uint32_t src_node_stat, unsigned char **dst_prim,
                          schema::PrimitiveType dst_prim_type) {
  bool is_junk_node = (src_node_stat == schema::NodeStat_JUNK) ? true : false;
  if (is_junk_node) {
    *dst_prim = nullptr;
    return true;
  }
  auto op_type = dst_prim_type;
  PrimitiveObfuscator *prim_obf = nullptr;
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
      MS_LOG(ERROR) << "Unsupported primitive type in Obfuscate : " << schema::EnumNamePrimitiveType(op_type);
      return false;
  }
  if (prim_obf == nullptr) return false;
  schema::PrimitiveT *primT = src_prim->UnPack();
  if (primT == nullptr) {
    MS_LOG(ERROR) << "unpack primitive failed";
    delete prim_obf;
    return false;
  }
  primT->value.type = dst_prim_type;
  int ret = prim_obf->TransformFromGenOP(*primT);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TransformFromGenOP failed.";
    delete primT;
    delete prim_obf;
    return false;
  }
  // pack primT
  flatbuffers::FlatBufferBuilder prim_builder(1024);
  auto prim_offset = mindspore::schema::Primitive::Pack(prim_builder, primT);
  prim_builder.Finish(prim_offset);
  *dst_prim = reinterpret_cast<unsigned char *>(malloc(prim_builder.GetSize()));
  if (*dst_prim == nullptr) {
    MS_LOG(ERROR) << "malloc memory failed. ";
    delete primT;
    delete prim_obf;
    return false;
  }
  ret = memcpy_s(*dst_prim, prim_builder.GetSize(), prim_builder.GetBufferPointer(), prim_builder.GetSize());
  if (ret != 0) {
    MS_LOG(ERROR) << "copy memory failed. ";
    delete primT;
    delete prim_obf;
    return false;
  }
  delete primT;
  delete prim_obf;
  return true;
}
}  // namespace mindspore::lite
