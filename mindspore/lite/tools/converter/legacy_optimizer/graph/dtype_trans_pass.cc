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

#include "tools/converter/legacy_optimizer/graph/dtype_trans_pass.h"
#include <string>
#include <set>
#include <vector>
#include <unordered_map>
#include "tools/common/node_util.h"
#include "tools/converter/converter_context.h"
#include "src/common/common.h"
#include "src/common/utils.h"
#include "src/ops/primitive_c.h"

namespace mindspore {
namespace lite {
#define kMinInputNum 1
#define kOutputNum 1

namespace {
std::unordered_map<int, schema::CNodeT *> pre_nodes;
schema::CNodeT *GetPreCNode(schema::MetaGraphT *graph, uint32_t index) {
  MS_ASSERT(graph != nullptr);
  if (pre_nodes.find(index) != pre_nodes.end()) {
    return pre_nodes[index];
  }
  for (auto iter = graph->nodes.begin(); iter != graph->nodes.end(); iter++) {
    for (size_t i = 0; i < (*iter)->outputIndex.size(); ++i) {
      if ((*iter)->outputIndex.at(i) == index) {
        pre_nodes.emplace(index, (*iter).get());
        break;
      }
    }
  }
  return pre_nodes[index];
}

void FreeTensors(std::vector<Tensor *> in_tensors, std::vector<Tensor *> out_tensors) {
  for (auto tensor : in_tensors) {
    delete tensor;
  }
  for (auto tensor : out_tensors) {
    delete tensor;
  }
}

STATUS InferDataType(schema::MetaGraphT *graph, schema::CNodeT *cnode) {
  MS_ASSERT(cnode != nullptr);
  auto prim_copy = std::make_unique<PrimitiveT>(*cnode->primitive);
  if (prim_copy == nullptr) {
    MS_LOG(ERROR) << "copy primitiveT error";
    return RET_ERROR;
  }
  std::vector<Tensor *> input_tensors;
  for (auto index : cnode->inputIndex) {
    auto &tensor = graph->allTensors.at(index);
    auto in_tensor = std::make_unique<Tensor>(
      TypeId(tensor->dataType), tensor->dims, tensor->format,
      TensorCategory(tensor->nodeType, tensor->dims.size(), TypeId(tensor->dataType), tensor->data.size()));
    input_tensors.emplace_back(in_tensor.release());
  }
  std::vector<Tensor *> output_tensors;
  for (auto index : cnode->outputIndex) {
    auto &tensor = graph->allTensors.at(index);
    auto out_tensor = std::make_unique<Tensor>(
      TypeId(tensor->dataType), tensor->dims, tensor->format,
      TensorCategory(tensor->nodeType, tensor->dims.size(), TypeId(tensor->dataType), tensor->data.size()));
    output_tensors.emplace_back(out_tensor.release());
  }
  auto primitiveC = std::shared_ptr<PrimitiveC>(PrimitiveC::Create(prim_copy.release()));
  if (primitiveC == nullptr) {
    FreeTensors(input_tensors, output_tensors);
    MS_LOG(ERROR) << "unpack primitiveT error";
    return RET_ERROR;
  }
  primitiveC->set_infer_flag(false);
  auto ret = primitiveC->InferShape(input_tensors, output_tensors);
  if (ret != RET_OK && ret != RET_INFER_INVALID) {
    FreeTensors(input_tensors, output_tensors);
    MS_LOG(ERROR) << "infer dataType failed.";
    return ret;
  }
  for (size_t i = 0; i < output_tensors.size(); ++i) {
    graph->allTensors.at(cnode->outputIndex.at(i))->dataType = output_tensors.at(i)->data_type();
  }
  FreeTensors(input_tensors, output_tensors);
  return RET_OK;
}

std::set<schema::PrimitiveType> dis_depand_input = {
  schema::PrimitiveType_Equal,          schema::PrimitiveType_Greater, schema::PrimitiveType_GreaterEqual,
  schema::PrimitiveType_NotEqual,       schema::PrimitiveType_Less,    schema::PrimitiveType_LessEqual,
  schema::PrimitiveType_QuantDTypeCast, schema::PrimitiveType_Cast};
}  // namespace

STATUS DTypeTransPass::Run(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);

  auto status = DoModelInputDTypeTrans(graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "DoModelInputDTypeTrans error: " << status;
    return status;
  }

  status = DoNodeInoutDTypeTrans(graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "DoNodeInoutDTypeTrans error: " << status;
    return status;
  }

  status = DoModelOutputDTypeTrans(graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "DoModelOutputDTypeTrans error: " << status;
    return status;
  }

  return RET_OK;
}

STATUS DTypeTransPass::DoModelInputDTypeTrans(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);
  auto &graphInIdxes = graph->inputIndex;
  if (this->inputDataDType != TypeId::kNumberTypeFloat32 && this->inputDataDType != TypeId::kNumberTypeUInt8 &&
      this->inputDataDType != TypeId::kNumberTypeInt8 && this->inputDataDType != TypeId::kTypeUnknown) {
    MS_LOG(ERROR) << "Invalid inputDataType: " << this->inputDataDType;
    return RET_ERROR;
  }
  for (auto graphInIdx : graphInIdxes) {
    MS_ASSERT(graphInIdx < graph->allTensors.size());
    auto &tensor = graph->allTensors.at(graphInIdx);
    if (tensor->quantParams.empty() || !tensor->quantParams.front()->inited) {
      continue;
    }
    int32_t tensorDataType = this->inputDataDType != TypeId::kTypeUnknown
                               ? this->inputDataDType
                               : TensorDataType::GetInstance()->GetTensorType(graphInIdx);
    for (auto iter = graph->nodes.begin(); iter != graph->nodes.end(); iter++) {
      auto nodeName = (*iter)->name;
      for (size_t inputIndexIdx = 0; inputIndexIdx < (*iter)->inputIndex.size(); inputIndexIdx++) {
        if ((*iter)->inputIndex.at(inputIndexIdx) == graphInIdx) {
          STATUS status = RET_OK;

          // insert dtype cast node between input tensor and input node
          if (tensorDataType != tensor->dataType && tensorDataType != kTypeUnknown) {
            iter = InsertDTypeTransNode(graph, iter, kBefore, inputIndexIdx, tensorDataType, tensor->dataType, &status);
          }

          if (status != RET_OK) {
            MS_LOG(ERROR) << "InsertDTypeTransNode before " << nodeName.c_str() << " failed";
            return status;
          }
        }
      }
    }
  }
  return RET_OK;
}

STATUS DTypeTransPass::DoModelOutputDTypeTrans(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);
  if (this->outputDataDType != TypeId::kNumberTypeFloat32 && this->outputDataDType != TypeId::kNumberTypeUInt8 &&
      this->outputDataDType != TypeId::kNumberTypeInt8 && this->outputDataDType != TypeId::kTypeUnknown) {
    MS_LOG(ERROR) << "Invalid outputDataType: " << this->outputDataDType;
    return RET_ERROR;
  }
  auto &graphOutIdxes = graph->outputIndex;
  for (auto graphOutIdx : graphOutIdxes) {
    MS_ASSERT(graphOutIdx < graph->allTensors.size());
    auto &tensor = graph->allTensors.at(graphOutIdx);
    if (tensor->quantParams.empty() || !tensor->quantParams.front()->inited) {
      continue;
    }
    int32_t tensorDataType = this->outputDataDType != TypeId::kTypeUnknown
                               ? this->outputDataDType
                               : TensorDataType::GetInstance()->GetTensorType(graphOutIdx);
    for (auto iter = graph->nodes.begin(); iter != graph->nodes.end(); iter++) {
      auto nodeName = (*iter)->name;
      MS_ASSERT(node != nullptr);
      for (size_t outputIndexIdx = 0; outputIndexIdx < (*iter)->outputIndex.size(); outputIndexIdx++) {
        if ((*iter)->outputIndex.at(outputIndexIdx) == graphOutIdx) {
          // insert transNode
          STATUS status = RET_OK;
          if (tensorDataType != tensor->dataType && tensorDataType != kTypeUnknown) {
            iter = InsertDTypeTransNode(graph, iter, kAfter, outputIndexIdx, tensor->dataType, tensorDataType, &status);
          }
          if (status != RET_OK) {
            MS_LOG(ERROR) << "InsertDTypeTransNode after " << nodeName.c_str() << " failed";
            return status;
          }
          break;
        }
      }
    }
  }
  return RET_OK;
}

STATUS DTypeTransPass::DoNodeInoutDTypeTrans(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);
  // insert transNode before and after existNode
  if (quant_type_ == QuantType_PostTraining) {
    return RET_OK;
  }

  schema::CNodeT *pre_cnode = nullptr;
  for (auto iter = graph->nodes.begin(); iter != graph->nodes.end(); iter++) {
    auto nodeName = (*iter)->name;
    if ((*iter)->inputIndex.empty()) {
      MS_LOG(ERROR) << "Op " << nodeName.c_str() << " should have " << kMinInputNum << " input tensor at least";
      return RET_ERROR;
    }
    auto type = GetCNodeTType(**iter);
    if (dis_depand_input.find(type) != dis_depand_input.end()) {
      continue;
    }
    //    if ((*iter)->quantType != QuantType_AwareTraining) {
    //      auto &out_tensor = graph->allTensors.at((*iter)->outputIndex.at(0));
    //      if ((out_tensor->quantParams.empty() || !out_tensor->quantParams.at(0)->inited) && out_tensor->dataType ==
    //      kNumberTypeFloat32) {
    //        for (size_t i = 0; i < (*iter)->inputIndex.size(); ++i) {
    //          auto &preTensor = graph->allTensors.at((*iter)->inputIndex.at(i));
    //          if (preTensor->dataType == kNumberTypeInt8 && preTensor->data.empty() &&
    //          preTensor->quantParams.at(0)->inited) {
    //
    //          }
    //        }
    //      }
    //    }
    STATUS status = RET_OK;
    if (IsContain(GetInt8OpList(), GetCNodeTType(**iter)) && (*iter)->quantType == QuantType_AwareTraining) {
      for (size_t i = 0; i < (*iter)->inputIndex.size(); ++i) {
        MS_ASSERT(graph->allTensors.size() > (*iter)->inputIndex.at(i));
        auto &preTensor = graph->allTensors.at((*iter)->inputIndex.at(i));
        if (preTensor->dataType == kNumberTypeInt8) {
          continue;
        }
        pre_cnode = GetPreCNode(graph, (*iter)->inputIndex.at(i));
        if (pre_cnode == nullptr || pre_cnode->quantType == QuantType_AwareTraining ||
            GetCNodeTType(*pre_cnode) == schema::PrimitiveType_Cast ||
            GetCNodeTType(*pre_cnode) == schema::PrimitiveType_QuantDTypeCast) {
          continue;
        }
        if (preTensor->dataType == kNumberTypeFloat32) {
          iter = InsertDTypeTransNode(graph, iter, kBefore, i, kNumberTypeFloat32, kNumberTypeInt8, &status);
        }
        if (status != RET_OK) {
          MS_LOG(ERROR) << "InsertFloat32ToInt8Node before " << nodeName.c_str() << " failed";
          return RET_ERROR;
        }
      }
      if (InferDataType(graph, (*iter).get()) != RET_OK) {
        MS_LOG(ERROR) << "infer dataType failed.";
        return RET_ERROR;
      }
    } else {
      // insert pre
      for (size_t i = 0; i < (*iter)->inputIndex.size(); ++i) {
        MS_ASSERT(graph->allTensors.size() > (*iter)->inputIndex.at(i));
        auto &preTensor = graph->allTensors.at((*iter)->inputIndex.at(i));
        if (preTensor->dataType == kNumberTypeInt8 && preTensor->data.empty() && !preTensor->quantParams.empty() &&
            preTensor->quantParams.at(0)->inited) {
          iter = InsertDTypeTransNode(graph, iter, kBefore, i, kNumberTypeInt8, kNumberTypeFloat32, &status);
        }
        if (status != RET_OK) {
          MS_LOG(ERROR) << "InsertInt8ToFloat32Node before " << nodeName.c_str() << " failed";
          return RET_ERROR;
        }
      }

      // insert post
      for (size_t i = 0; i < (*iter)->outputIndex.size(); i++) {
        auto &postTensor = graph->allTensors.at((*iter)->outputIndex.at(i));
        if (postTensor->dataType != TypeId::kNumberTypeInt8) {
          continue;
        }
        iter = InsertDTypeTransNode(graph, iter, kAfter, i, kNumberTypeFloat32, kNumberTypeInt8, &status);
        if (status != RET_OK) {
          MS_LOG(ERROR) << "InsertFloat32ToUint8Node after " << nodeName.c_str() << " failed";
          return RET_ERROR;
        }
      }
      (*iter)->quantType = QuantType_QUANT_NONE;
    }
  }
  return RET_OK;
}

NodeIter DTypeTransPass::InsertDTypeTransNode(schema::MetaGraphT *graph, NodeIter existNodeIter, InsertPlace place,
                                              size_t inoutIdx, int32_t inputDataType, int32_t outputDataType,
                                              STATUS *errorCode) {
  MS_ASSERT((*existNodeIter) != nullptr);
  auto existNodeName = (*existNodeIter)->name;
  std::string tileName;
  if (place == kBefore) {
    tileName = existNodeName + "_pre";
  } else {
    tileName = existNodeName + "_post";
  }
  auto transNode = std::unique_ptr<CNodeT>(new (std::nothrow) CNodeT);
  if (transNode == nullptr) {
    MS_LOG(ERROR) << "new TransNode failed";
    *errorCode = RET_ERROR;
    return graph->nodes.end();
  }
  auto quantDTypeCastParam = new (std::nothrow) QuantDTypeCastT;
  if (quantDTypeCastParam == nullptr) {
    MS_LOG(ERROR) << "new quantDTypeCastParam failed";
    *errorCode = RET_ERROR;
    return graph->nodes.end();
  }
  transNode->primitive = std::make_unique<schema::PrimitiveT>();
  transNode->primitive->value.value = quantDTypeCastParam;
  transNode->primitive->value.type = PrimitiveType_QuantDTypeCast;
  transNode->quantType = QuantType_AwareTraining;
  quantDTypeCastParam->srcT = inputDataType;
  quantDTypeCastParam->dstT = outputDataType;
  if (inputDataType == TypeId::kNumberTypeInt8 && outputDataType == TypeId::kNumberTypeFloat32) {
    transNode->name = "int8toft32_" + tileName + std::to_string(id++);
  } else if (inputDataType == TypeId::kNumberTypeFloat32 && outputDataType == TypeId::kNumberTypeInt8) {
    transNode->name = "ft32toint8_" + tileName + std::to_string(id++);
  } else if (inputDataType == TypeId::kNumberTypeUInt8 && outputDataType == TypeId::kNumberTypeInt8) {
    transNode->name = "uint8toint8_" + tileName + std::to_string(id++);
  } else if (inputDataType == TypeId::kNumberTypeInt8 && outputDataType == TypeId::kNumberTypeUInt8) {
    transNode->name = "int8touint8_" + tileName + std::to_string(id++);
  }
  transNode->primitive->value.value = quantDTypeCastParam;
  return InsertNode(graph, existNodeIter, place, inoutIdx, std::move(transNode), errorCode, castOpCopyer);
}

void DTypeTransPass::SetInputDataDType(TypeId dataType) { this->inputDataDType = dataType; }

void DTypeTransPass::SetOutputDataDType(TypeId dataType) { this->outputDataDType = dataType; }

}  // namespace lite
}  // namespace mindspore
