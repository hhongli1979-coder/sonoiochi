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

#include "tools/converter/quantizer/calc_quant_param.h"

#include <cfloat>
#include "tools/common/graph_util.h"
#include "tools/common/tensor_util.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "schema/inner/ops_generated.h"

namespace mindspore::lite {
STATUS QuantParamCalcer::ComputeConstQuantParam(schema::TensorT &tensor, QuantParamT *quantParam) {
  MS_ASSERT(quantParam != nullptr);
  // int32 weight no need to quant
  if (tensor.dataType == TypeId::kNumberTypeInt32) {
    return RET_OK;
  }
  if (tensor.dataType != TypeId::kNumberTypeFloat) {
    //MS_LOGW("Const Tensor without quantParam should has float dataType, in fact: %d", tensor.dataType);
    return RET_ERROR;
  }
  const auto *constData = reinterpret_cast<const float *>(tensor.data.data());
  size_t constTensorShapeSize = GetShapeSize(tensor);
  float min = 0.0f;
  float max = 0.0f;
  // find min and max
  for (size_t i = 0; i < constTensorShapeSize; i++) {
    min = std::min(min, constData[i]);
    max = std::max(max, constData[i]);
  }
  if (min == 0.0f && max == 0.0f) {
    max = 1.0f;
  }
  bool isQuantExact = true;
  for (size_t i = 0; i < constTensorShapeSize; i++) {
    isQuantExact &= (constData[i] == min || constData[i] == max);
  }
  if (!isQuantExact) {
//    //MS_LOGD("compute quantParam for const tensor may be a cause of poor inference accuracy");
  }
  return quant::CalQuantizationParams(quantParam, min, max);
}

// init inTensor quantParam from preNode if possable
// init outTensor quantParam from postNode if possable
int QuantParamCalcer::Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) {
  MS_ASSERT(node.inputIndex.size() > 0);
  MS_ASSERT(node.quantParam.size() == node.inputIndex.size() + node.outputIndex.size());
  inputParamDone = 0;
  auto inputTensorSize = node.inputIndex.size();
  for (size_t i = 0; i < inputTensorSize; i++) {
    MS_ASSERT(node.quantParam.at(i) != nullptr);
    MS_ASSERT(node.quantParam.at(i)->param.size() == 1);         // only support perlayer now
    if (node.quantParam.at(i)->param.front()->min != FLT_MAX) {  // inited
      inputParamDone++;
      continue;
    }
    MS_ASSERT(subGraph.allTensors.size() > node.inputIndex.at(i));
    auto &tensor = subGraph.allTensors.at(node.inputIndex.at(i));
    MS_ASSERT(tensor != nullptr);
    if (tensor->refCount == MSCONST_WEIGHT_REFCOUNT && !IsContain(subGraph.inputIndex, node.inputIndex.at(i))) {
      MS_ASSERT(node.quantParam.at(i) != nullptr);
      MS_ASSERT(node.quantParam.at(i)->param.size() == 1);
      auto quantParam = node.quantParam.at(i)->param.front().get();
      if (quantParam->min == FLT_MAX) {
        auto status = ComputeConstQuantParam((*tensor.get()), quantParam);
        if (status != RET_OK) {
          //MS_LOGW("ComputeConstQuantParam failed: %d", status);
          return status;
        }
      }
      inputParamDone++;
      continue;
    }
    auto quantParamArray = GetInTensorQuantParamArray(subGraph, node.inputIndex.at(i));
    if (quantParamArray != nullptr) {
      node.quantParam.at(i) = std::move(quantParamArray);
      inputParamDone++;
    }
  }
  outputParamDone = 0;
  for (size_t i = 0; i < node.outputIndex.size(); i++) {
    MS_ASSERT(node.quantParam.at(inputTensorSize + i) != nullptr);
    MS_ASSERT(node.quantParam.at(inputTensorSize + i)->param.size() == 1);         // only support perlayer now
    if (node.quantParam.at(inputTensorSize + i)->param.front()->min != FLT_MAX) {  // inited
      outputParamDone++;
      continue;
    }
    MS_ASSERT(subGraph.allTensors.size() > node.outputIndex.at(i));
    auto &tensor = subGraph.allTensors.at(node.outputIndex.at(i));
    MS_ASSERT(tensor != nullptr);
    if (tensor->refCount == MSCONST_WEIGHT_REFCOUNT) {
      MS_ASSERT(false);
    }
    auto quantParamArray = GetOutTensorQuantParamArray(subGraph, node.outputIndex.at(i));
    if (quantParamArray != nullptr) {
      node.quantParam.at(inputTensorSize + i) = std::move(quantParamArray);
      outputParamDone++;
    }
  }
  return RET_OK;
}

int CommonCalcer::Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) {
  auto status = QuantParamCalcer::Calc(subGraph, node);
  if (status != RET_OK) {
    //MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
    return status;
  }
  if (inputParamDone != node.inputIndex.size()) {
    //MS_LOGW("Can not determine inputTensor quantParam, node %s", node.name.c_str());
    return RET_ERROR;
  }
  if (outputParamDone != node.outputIndex.size()) {
    //MS_LOGW("Can not determine outputTensor quantParam, node %s", node.name.c_str());
    return RET_ERROR;
  }
  return RET_OK;
}

int LinearCalcer::Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) {
  auto status = QuantParamCalcer::Calc(subGraph, node);
  if (status != RET_OK) {
    //MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
    return status;
  }
  if (inputParamDone != node.inputIndex.size()) {
    auto &outputQuantParam = node.quantParam.back();
    MS_ASSERT(outputQuantParam != nullptr);
    MS_ASSERT(outputQuantParam->param.size() == 1);
    MS_ASSERT(outputQuantParam->param.front() != nullptr);
    if (outputQuantParam->param.front()->min == FLT_MAX) {
      //MS_LOGW("Can not determine inputTensor quantParam from outputTensor for node %s", node.name.c_str());
      return RET_ERROR;
    }
    for (size_t i = 0; i < node.outputIndex.size(); i++) {
      if (node.quantParam.at(node.inputIndex.size() + i)->param.front()->min == FLT_MAX) {
        continue;
      }
      auto inQuantParamArray = CopyQuantParamArrayT(outputQuantParam);
      if (inQuantParamArray == nullptr) {
        //MS_LOGW("new CopyQuantParamArrayT failed");
        return RET_ERROR;
      }
      node.quantParam.at(i) = std::move(inQuantParamArray);
    }
  }
  if (outputParamDone != node.outputIndex.size()) {
    auto &inputQuantParam = node.quantParam.front();
    MS_ASSERT(inputQuantParam != nullptr);
    MS_ASSERT(inputQuantParam->param.size() == 1);
    MS_ASSERT(inputQuantParam->param.front() != nullptr);
    if (inputQuantParam->param.front()->min == FLT_MAX) {
      //MS_LOGW("Can not determine outputTensor quantParam from inputTensor for node %s", node.name.c_str());
      return RET_ERROR;
    }
    for (size_t i = 0; i < node.outputIndex.size(); i++) {
      if (node.quantParam.at(node.inputIndex.size() + i)->param.front()->min != FLT_MAX) {
        continue;
      }
      auto outQuantParamArray = CopyQuantParamArrayT(inputQuantParam);
      if (outQuantParamArray == nullptr) {
        //MS_LOGW("new CopyQuantParamArrayT failed");
        return RET_ERROR;
      }
      node.quantParam.at(node.inputIndex.size() + i) = std::move(outQuantParamArray);
    }
  }
  return RET_OK;
}

class CalcConcat : public QuantParamCalcer {
 public:
  CalcConcat() = default;

  int Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) override {
    MS_ASSERT(node.outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      //MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }

    if (inputParamDone != node.inputIndex.size()) {
      //MS_LOGW("Can not determine concat inputTensor quantParam, node %s", node.name.c_str());
      return RET_ERROR;
    }

    if (outputParamDone != 1) {
      MS_ASSERT(outputParamDone == 0);
      float minMin = FLT_MAX;
      float maxMax = FLT_MIN;
      bool narrowRange = false;
      int numBits = -1;
      for (size_t i = 0; i < node.inputIndex.size(); i++) {
        auto &quantParamArray = node.quantParam.at(i);
        MS_ASSERT(quantParamArray != nullptr);
        MS_ASSERT(quantParamArray->param.size() == 1);  // only support perlayer now
        auto &quantParam = quantParamArray->param.front();
        MS_ASSERT(quantParam != nullptr);
        MS_ASSERT(quantParam->min != FLT_MAX);
        if (numBits == -1) {
          narrowRange = quantParam->narrowRange;
          numBits = quantParam->numBits;
        } else {
          MS_ASSERT(narrowRange == quantParam->narrowRange);
          MS_ASSERT(numBits == quantParam->numBits);
        }
        if (minMin > quantParam->min) {
          minMin = quantParam->min;
        }
        if (maxMax < quantParam->max) {
          maxMax = quantParam->max;
        }
      }

      auto &outQuantParamArray = node.quantParam.back();
      MS_ASSERT(outQuantParamArray != nullptr);
      MS_ASSERT(outQuantParamArray->param.size() == 1);  // only support perlayer now
      auto &outQuantParam = outQuantParamArray->param.front();

      auto status = CalQuantizationParams(outQuantParam.get(), minMin, maxMax, narrowRange, numBits);
      if (status != RET_OK) {
        //MS_LOGW("in aware quantization run CalQuantizationParams failed!");
        return RET_ERROR;
      }
      outputParamDone++;
    }

    return RET_OK;
  }
};

class CalcAdd : public QuantParamCalcer {
 public:
  CalcAdd() = default;

  int Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) override {
    MS_ASSERT(node.inputIndex.size() == 2);
    MS_ASSERT(node.outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      //MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }

    if (inputParamDone != 2) {
      //MS_LOGW("Can not determine add inputTensor quantParam, node %s", node.name.c_str());
      return RET_ERROR;
    }
    if (outputParamDone != 1) {
      MS_ASSERT(outputParamDone == 0);
      auto &outQuantParamArray = node.quantParam.back();
      MS_ASSERT(outQuantParamArray != nullptr);
      MS_ASSERT(outQuantParamArray->param.size() == 1);  // only support perlayer now
      auto &outQuantParam = outQuantParamArray->param.front();

      MS_ASSERT(subGraph.allTensors.size() > node.inputIndex.at(0));
      auto &tensor0 = subGraph.allTensors.at(node.inputIndex.at(0));
      MS_ASSERT(tensor0 != nullptr);
      MS_ASSERT(subGraph.allTensors.size() > node.inputIndex.at(1));
      auto &tensor1 = subGraph.allTensors.at(node.inputIndex.at(1));
      MS_ASSERT(tensor1 != nullptr);
      auto biasTensor = &tensor0;
      size_t paramIndex;
      if (tensor0->refCount == MSCONST_WEIGHT_REFCOUNT && (tensor0->dims.empty() || tensor0->dims.size() == 1)) {
        biasTensor = &tensor0;
        paramIndex = 1;
      } else if (tensor1->refCount == MSCONST_WEIGHT_REFCOUNT && (tensor1->dims.empty() || tensor1->dims.size() == 1)) {
        biasTensor = &tensor1;
        paramIndex = 0;
      } else {
        //MS_LOGW("Can not determine add outputTensor quantParam, node %s", node.name.c_str());
        return RET_ERROR;
      }
      MS_ASSERT(node.quantParam.at(paramIndex) != nullptr);
      MS_ASSERT(node.quantParam.at(paramIndex)->param.size() == 1);
      MS_ASSERT(node.quantParam.at(paramIndex)->param.front() != nullptr);
      MS_ASSERT(node.quantParam.at(paramIndex)->param.front()->min != FLT_MAX);
      auto min = node.quantParam.at(paramIndex)->param.front()->min;
      auto max = node.quantParam.at(paramIndex)->param.front()->max;
      {
        if ((*biasTensor)->dataType == TypeId::kNumberTypeFloat) {
          MS_ASSERT((*biasTensor)->data.size() == sizeof(float) / sizeof(uint8_t));
          void *oriTensorData = (*biasTensor)->data.data();
          auto *bias = static_cast<float *>(oriTensorData);
          MS_ASSERT(bias != nullptr);
          auto status = CalQuantizationParams(outQuantParam.get(), min + (*bias), max + (*bias));
          if (status != RET_OK) {
            //MS_LOGW("in aware quantization run CalQuantizationParams failed!");
            return RET_ERROR;
          }
        } else if ((*biasTensor)->dataType == TypeId::kNumberTypeUInt8) {
          MS_ASSERT((*biasTensor)->data.size() == 1);
          void *oriTensorData = (*biasTensor)->data.data();
          auto *bias = static_cast<uint8_t *>(oriTensorData);
          MS_ASSERT(bias != nullptr);
          auto status = CalQuantizationParams(outQuantParam.get(), min + (*bias), max + (*bias));
          if (status != RET_OK) {
            //MS_LOGW("in aware quantization run CalQuantizationParams failed!");
            return RET_ERROR;
          }
        } else {
          //MS_LOGW("Unsupported tensor dataType: %d", (*biasTensor)->dataType);
          return RET_ERROR;
        }
      }
    }
    return RET_OK;
  }
};

class CalcRealDiv : public QuantParamCalcer {
 public:
  CalcRealDiv() = default;

  int Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) override {
    MS_ASSERT(node.inputIndex.size() == 2);
    MS_ASSERT(node.outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      //MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }

    if (inputParamDone != 2) {
      //MS_LOGW("Can not determine realdiv inputTensor quantParam, node %s", node.name.c_str());
      return RET_ERROR;
    }
    if (outputParamDone != 1) {
      MS_ASSERT(outputParamDone == 0);
      auto &outQuantParamArray = node.quantParam.back();
      MS_ASSERT(outQuantParamArray != nullptr);
      MS_ASSERT(outQuantParamArray->param.size() == 1);  // only support perlayer now
      auto &outQuantParam = outQuantParamArray->param.front();

      MS_ASSERT(subGraph.allTensors.size() > node.inputIndex.at(0));
      auto &tensor0 = subGraph.allTensors.at(node.inputIndex.at(0));
      MS_ASSERT(tensor0 != nullptr);
      MS_ASSERT(subGraph.allTensors.size() > node.inputIndex.at(1));
      auto &tensor1 = subGraph.allTensors.at(node.inputIndex.at(1));
      MS_ASSERT(tensor1 != nullptr);
      if (tensor1->refCount == MSCONST_WEIGHT_REFCOUNT && (tensor1->dims.empty() || tensor1->dims.size() == 1)) {
        MS_ASSERT(node.quantParam.at(0) != nullptr);
        MS_ASSERT(node.quantParam.at(0)->param.size() == 1);
        MS_ASSERT(node.quantParam.at(0)->param.front() != nullptr);
        MS_ASSERT(node.quantParam.at(0)->param.front()->min != FLT_MAX);
        auto min = node.quantParam.at(0)->param.front()->min;
        auto max = node.quantParam.at(0)->param.front()->max;
        {
          if (tensor1->dataType == TypeId::kNumberTypeFloat) {
            MS_ASSERT(tensor1->data.size() == sizeof(float) / sizeof(uint8_t));
            void *oriTensorData = tensor1->data.data();
            auto *div = static_cast<float *>(oriTensorData);
            MS_ASSERT(div != nullptr);
            MS_ASSERT(*div != 0);
            auto status = CalQuantizationParams(outQuantParam.get(), min / (*div), max / (*div));
            if (status != RET_OK) {
              //MS_LOGW("in aware quantization run CalQuantizationParams failed!");
              return RET_ERROR;
            }
          } else if (tensor1->dataType == TypeId::kNumberTypeUInt8) {
            MS_ASSERT(tensor1->data.size() == 1);
            void *oriTensorData = tensor1->data.data();
            auto *div = static_cast<uint8_t *>(oriTensorData);
            MS_ASSERT(div != nullptr);
            auto status = CalQuantizationParams(outQuantParam.get(), min / (*div), max + (*div));
            if (status != RET_OK) {
              //MS_LOGW("in aware quantization run CalQuantizationParams failed!");
              return RET_ERROR;
            }
          } else {
            //MS_LOGW("Unsupported tensor dataType: %d", tensor1->dataType);
            return RET_ERROR;
          }
        }
      } else {
        //MS_LOGW("Can not determine realDiv outputTensor quantParam, node %s", node.name.c_str());
        return RET_ERROR;
      }
    }
    return RET_OK;
  }
};

class CalcToSet : public QuantParamCalcer {
 public:
  CalcToSet(float min, float max) : min(min), max(max){};

  int Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) override {
    MS_ASSERT(node.inputIndex.size() == 1);
    MS_ASSERT(node.outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      //MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }
    // input
    if (inputParamDone != node.inputIndex.size()) {
      //MS_LOGW("Can not determine inputTensor quantParam, node %s", node.name.c_str());
      return RET_ERROR;
    }
    // output
    MS_ASSERT(node.quantParam.size() == node.inputIndex.size() + node.outputIndex.size());
    std::unique_ptr<QuantParamArrayT> quantParamArray(new (std::nothrow) QuantParamArrayT());
    if (quantParamArray == nullptr) {
      //MS_LOGW("new QuantParamArrayT failed");
      return RET_ERROR;
    }
    std::unique_ptr<QuantParamT> quantParam(new (std::nothrow) QuantParamT());
    if (quantParam == nullptr) {
      //MS_LOGW("new QuantParamT failed");
      return RET_ERROR;
    }
    quantParam->scale = (max - min) / 256;
    MS_ASSERT(quantParam->scale != 0);
    quantParam->zeroPoint = int32_t(std::round(256 - max / quantParam->scale));
    quantParam->min = min;
    quantParam->max = max;
    quantParamArray->param.emplace_back(std::move(quantParam));
    node.quantParam.back() = std::move(quantParamArray);
    return RET_OK;
  }

 protected:
  float min;
  float max;
};

class CalcActivation : public QuantParamCalcer {
 public:
  CalcActivation() = default;

  int Calc(schema::MetaGraphT &subGraph, schema::CNodeT &node) override {
    MS_ASSERT(node.inputIndex.size() == 1);
    MS_ASSERT(node.outputIndex.size() == 1);
    MS_ASSERT(node.attr.AsActivation() != nullptr);
    if (node.primitive->value.AsActivation()->type == schema::ActivationType_SIGMOID) {
      auto calcToSet = CalcToSet(0, 1);
      return calcToSet.Calc(subGraph, node);
    } else {
      auto calCommon = CommonCalcer();
      return calCommon.Calc(subGraph, node);
    }
  }
};

QuantParamCalcRegister::QuantParamCalcRegister() {
  bool hasError = false;
  auto baseCalcer = new (std::nothrow) QuantParamCalcer();
  if (baseCalcer == nullptr) {
    //MS_LOGW("new QuantParamCalcer failed");
    hasError = true;
  }
  auto commonCalcer = new (std::nothrow) CommonCalcer();
  if (commonCalcer == nullptr) {
    //MS_LOGW("new commonCalcer failed");
    hasError = true;
  }
  auto linearCalcer = new (std::nothrow) LinearCalcer();
  if (linearCalcer == nullptr) {
    //MS_LOGW("new linearCalcer failed");
    hasError = true;
  }
  if (!hasError) {
    _registerMap[schema::PrimitiveType_Concat] = new CalcConcat();
    _registerMap[schema::PrimitiveType_Activation] = new CalcActivation();
    _registerMap[schema::PrimitiveType_Add] = new CalcAdd();
    _registerMap[schema::PrimitiveType_Mul] = commonCalcer;
    _registerMap[schema::PrimitiveType_Conv2D] = commonCalcer;
    _registerMap[schema::PrimitiveType_DepthwiseConv2D] = commonCalcer;
    _registerMap[schema::PrimitiveType_Pooling] = linearCalcer;
    _registerMap[schema::PrimitiveType_Resize] = linearCalcer;
    _registerMap[schema::PrimitiveType_Reshape] = linearCalcer;
    _registerMap[schema::PrimitiveType_Shape] = linearCalcer;  // todo if shape influence postNode's output quantParam
    _registerMap[schema::PrimitiveType_SoftMax] = new CalcToSet(0, 1);
    _registerMap[schema::PrimitiveType_Squeeze] = linearCalcer;
    _registerMap[schema::PrimitiveType_RealDiv] = new CalcRealDiv();
    _registerMap[schema::PrimitiveType_Reduce] = commonCalcer;
    _registerMap[schema::PrimitiveType_BiasAdd] = commonCalcer;
    _registerMap[schema::PrimitiveType_Mean] = linearCalcer;
    _registerMap[schema::PrimitiveType_Transpose] = linearCalcer;
    _registerMap[schema::PrimitiveType_MatMul] = commonCalcer;
    _registerMap[schema::PrimitiveType_FullConnection] = commonCalcer;
    _registerMap[schema::PrimitiveType_Nchw2Nhwc] = linearCalcer;
    _registerMap[schema::PrimitiveType_Nhwc2Nchw] = linearCalcer;
    // todo
    // detection_postprocess op's quant param will not infer only fetch from preNode or postNode
    // because we will not insert quantTransNode after this node in tflite_graph_8bit model if input data is float.
    // if quantTransNode is inserted after detection_postprocess node, there will be some errors
    _registerMap[schema::PrimitiveType_DetectionPostProcess] = baseCalcer;
  }
}

QuantParamCalcRegister *QuantParamCalcRegister::GetInstance() {
  static QuantParamCalcRegister instance;
  return &instance;
}

QuantParamCalcer *QuantParamCalcRegister::GetQuantParamCalcer(schema::PrimitiveTypeUnion opType) {
  auto it = _registerMap.find(opType);
  if (it != _registerMap.end()) {
    return it->second;
  }
  return nullptr;
}
}  // namespace mindspore
