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

#include "calc_quant_param.h"

#include <cfloat>
#include "common/mslog.h"
#include "converter/common/graph_util.h"
#include "converter/common/tensor_util.h"
#include "converter/quantizer/quantize_util.h"

namespace mindspore {
namespace predict {
STATUS QuantParamCalcer::ComputeConstQuantParam(std::unique_ptr<TensorDefT> &tensor,
                                                std::unique_ptr<QuantParamT> &quantParam) {
  MS_ASSERT(tensor != nullptr);
  MS_ASSERT(quantParam != nullptr);
  // int32 weight no need to quant
  if (tensor->dataType == DataType_DT_INT32) {
    return RET_OK;
  }
  if (tensor->dataType != DataType_DT_FLOAT) {
    MS_LOGW("Const Tensor without quantParam should has float dataType, in fact: %d", tensor->dataType);
    return RET_ERROR;
  }
  const auto *constData = reinterpret_cast<const float *>(tensor->data.data());
  size_t constTensorShapeSize = GetShapeSize(*tensor);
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
    isQuantExact &= (bool)(constData[i] == min || constData[i] == max);
  }
  if (!isQuantExact) {
    MS_LOGD("compute quantParam for const tensor may be a cause of poor inference accuracy");
  }
  return CalQuantizationParams(quantParam, min, max);
}

int QuantParamCalcer::Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  MS_ASSERT(node->inputIndex.size() > 0);
  inputParamDone = 0;
  auto inputTensorSize = node->inputIndex.size();
  for (size_t i = 0; i < inputTensorSize; i++) {
    MS_ASSERT(subGraph->allTensors.size() > node->inputIndex.at(i));
    auto &tensor = subGraph->allTensors.at(node->inputIndex.at(i));
    MS_ASSERT(tensor != nullptr);
    auto quantParam = GetTensorQuantParams(tensor);
    MS_ASSERT(quantParam != nullptr);  // because GenerateDefaultQuantParam is called before
    if (quantParam->inited) {
      inputParamDone++;
      continue;
    }
    // if constTensor, try to find min/max and calculate quantParams
    if (tensor->refCount == MSCONST_WEIGHT_REFCOUNT && !IsContain(subGraph->inputIndex, node->inputIndex.at(i))) {
      auto status = ComputeConstQuantParam(tensor, quantParam);
      if (status != RET_OK) {
        MS_LOGW("ComputeConstQuantParam failed: %d", status);
        return status;
      }
      tensor->quantParams.front() = std::move(quantParam);
      inputParamDone++;
      continue;
    }
  }
  outputParamDone = 0;
  for (size_t i = 0; i < node->outputIndex.size(); i++) {
    MS_ASSERT(subGraph->allTensors.size() > node->outputIndex.at(i));
    auto &tensor = subGraph->allTensors.at(node->outputIndex.at(i));
    MS_ASSERT(tensor != nullptr);
    auto quantParam = GetTensorQuantParams(tensor);
    MS_ASSERT(quantParam != nullptr);  // because GenerateDefaultQuantParam is called before
    if (quantParam->inited) {
      outputParamDone++;
      continue;
    }
    if (tensor->refCount == MSCONST_WEIGHT_REFCOUNT) {
      MS_ASSERT(false);
    }
  }
  return RET_OK;
}

int CommonCalcer::Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  auto status = QuantParamCalcer::Calc(subGraph, node);
  if (status != RET_OK) {
    MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
    return status;
  }
  if (inputParamDone != node->inputIndex.size()) {
    MS_LOGW("Can not determine inputTensor quantParam, node %s", node->name.c_str());
    return RET_ERROR;
  }
  if (outputParamDone != node->outputIndex.size()) {
    MS_LOGW("Can not determine outputTensor quantParam, node %s", node->name.c_str());
    return RET_ERROR;
  }
  return RET_OK;
}

int LinearCalcer::Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  auto status = QuantParamCalcer::Calc(subGraph, node);
  if (status != RET_OK) {
    MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
    return status;
  }
  if (node->inputIndex.empty() || node->outputIndex.empty()) {
    MS_LOGE("node should have at lease one input and one output in LinearCalcer, node: %s", node->name.c_str());
    return RET_ERROR;
  }
  if (inputParamDone != node->inputIndex.size()) {
    MS_ASSERT(subGraph->allTensors.size() > node->outputIndex.front());
    auto &outTensor = subGraph->allTensors.at(node->outputIndex.front());
    MS_ASSERT(outTensor != nullptr);
    auto outQuantParam = GetTensorQuantParams(outTensor);
    MS_ASSERT(outQuantParam != nullptr);
    if (!outQuantParam->inited) {
      MS_LOGW("Can not determine inputTensor quantParam from outputTensor for node %s", node->name.c_str());
      return RET_ERROR;
    }
    for (size_t i = 0; i < node->inputIndex.size(); i++) {
      MS_ASSERT(subGraph->allTensors.size() > node->inputIndex.at(i));
      auto &inTensor = subGraph->allTensors.at(node->inputIndex.at(i));
      MS_ASSERT(inTensor != nullptr);
      auto inQuantParam = GetTensorQuantParams(inTensor);
      MS_ASSERT(inQuantParam != nullptr);
      if (inQuantParam->inited) {
        continue;
      }
      inTensor->quantParams.front() = std::move(inQuantParam);
    }
  }
  if (outputParamDone != node->outputIndex.size()) {
    MS_ASSERT(subGraph->allTensors.size() > node->inputIndex.front());
    auto &inTensor = subGraph->allTensors.at(node->inputIndex.front());
    MS_ASSERT(inTensor != nullptr);
    auto inQuantParam = GetTensorQuantParams(inTensor);
    MS_ASSERT(inQuantParam != nullptr);
    if (!inQuantParam->inited) {
      MS_LOGW("Can not determine outputTensor quantParam from inputTensor for node %s", node->name.c_str());
      return RET_ERROR;
    }
    for (size_t i = 0; i < node->outputIndex.size(); i++) {
      MS_ASSERT(subGraph->allTensors.size() > node->outputIndex.at(i));
      auto &outTensor = subGraph->allTensors.at(node->outputIndex.at(i));
      MS_ASSERT(outTensor != nullptr);
      auto outQuantParam = GetTensorQuantParams(outTensor);
      MS_ASSERT(outQuantParam != nullptr);
      if (outQuantParam->inited) {
        continue;
      }
      outTensor->quantParams.front() = std::move(CopyQuantParamT(inQuantParam));
    }
  }
  return RET_OK;
}

class CalcConcat : public QuantParamCalcer {
 public:
  CalcConcat() = default;
  ~CalcConcat() override = default;
  int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) override {
    MS_ASSERT(subGraph != nullptr);
    MS_ASSERT(node != nullptr);
    MS_ASSERT(node->outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }
    if (inputParamDone != node->inputIndex.size()) {
      MS_LOGW("Can not determine concat inputTensor quantParam, node %s", node->name.c_str());
      return RET_ERROR;
    }

    if (outputParamDone != 1) {
      MS_ASSERT(outputParamDone == 0);
      double minMin = FLT_MAX;
      double maxMax = FLT_MIN;
      bool narrowRange = false;
      int numBits = -1;
      for (auto &inTensorIdx : node->inputIndex) {
        MS_ASSERT(subGraph->allTensors.size() > inTensorIdx);
        auto &inTensor = subGraph->allTensors.at(inTensorIdx);
        MS_ASSERT(inTensor != nullptr);
        auto inQuantParam = GetTensorQuantParams(inTensor);
        MS_ASSERT(inQuantParam != nullptr);
        if (!inQuantParam->inited) {
          MS_LOGE("concat op need all inTensor's quantParam been inited");
          return RET_ERROR;
        }
        if (numBits == -1) {
          narrowRange = inQuantParam->narrowRange;
          numBits = inQuantParam->numBits;
        } else {
          MS_ASSERT(narrowRange == inQuantParam->narrowRange);
          MS_ASSERT(numBits == inQuantParam->numBits);
        }
        minMin = std::min(minMin, inQuantParam->min);
        maxMax = std::max(maxMax, inQuantParam->max);
      }
      auto quantParam = std::unique_ptr<QuantParamT>(new QuantParamT);
      auto status = CalQuantizationParams(quantParam, minMin, maxMax, narrowRange, numBits);
      if (status != RET_OK) {
        MS_LOGW("in aware quantization run CalQuantizationParams failed!");
        return RET_ERROR;
      }
      MS_ASSERT(node->outputIndex.size() == 1);
      MS_ASSERT(subGraph->allTensors.size() > node->outputIndex.front());
      auto &outTensor = subGraph->allTensors.at(node->outputIndex.front());
      MS_ASSERT(outTensor != nullptr);
      outTensor->quantParams.front() = std::move(quantParam);
      outputParamDone++;
    }

    return RET_OK;
  }
};

class CalcAdd : public QuantParamCalcer {
 public:
  CalcAdd() = default;
  ~CalcAdd() override = default;

  int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) override {
    MS_ASSERT(subGraph != nullptr);
    MS_ASSERT(node != nullptr);
    MS_ASSERT(node->inputIndex.size() == 2);
    MS_ASSERT(node->outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }

    if (inputParamDone != 2) {
      MS_LOGW("Can not determine add inputTensor quantParam, node %s", node->name.c_str());
      return RET_ERROR;
    }
    if (outputParamDone != 1) {
      MS_ASSERT(outputParamDone == 0);
      MS_ASSERT(subGraph->allTensors.size() > node->outputIndex.front());
      auto &outTensor = subGraph->allTensors.at(node->outputIndex.front());
      if (outTensor == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }

      MS_ASSERT(subGraph->allTensors.size() > node->inputIndex.at(0));
      auto &tensor0 = subGraph->allTensors.at(node->inputIndex.at(0));
      if (tensor0 == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }
      MS_ASSERT(subGraph->allTensors.size() > node->inputIndex.at(1));
      auto &tensor1 = subGraph->allTensors.at(node->inputIndex.at(1));
      if (tensor1 == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }
      auto biasTensor = &tensor0;
      auto paramTensor = &tensor1;
      size_t paramIndex;
      if (tensor0->refCount == MSCONST_WEIGHT_REFCOUNT && (tensor0->dims.empty() || tensor0->dims.size() == 1)) {
        biasTensor = &tensor0;
        paramTensor = &tensor1;
      } else if (tensor1->refCount == MSCONST_WEIGHT_REFCOUNT && (tensor1->dims.empty() || tensor1->dims.size() == 1)) {
        biasTensor = &tensor1;
        paramTensor = &tensor0;
      } else {
        MS_LOGW("Can not determine add outputTensor quantParam, node %s", node->name.c_str());
        return RET_ERROR;
      }

      auto quantParam = GetTensorQuantParams(*paramTensor);
      MS_ASSERT(quantParam != nullptr);
      MS_ASSERT(quantParam->inited);  // because QuantParamCalcer::Calc is called before
      auto min = quantParam->min;
      auto max = quantParam->max;
      {
        if ((*biasTensor)->dataType == DataType_DT_FLOAT) {
          MS_ASSERT((*biasTensor)->data.size() == sizeof(float) / sizeof(uint8_t));
          void *oriTensorData = (*biasTensor)->data.data();
          auto *bias = static_cast<float *>(oriTensorData);
          if (bias == nullptr) {
            MS_LOGE("null pointer dereferencing.");
            return RET_NULL_PTR;
          }
          auto status = CalQuantizationParams(quantParam, min + (*bias), max + (*bias));
          if (status != RET_OK) {
            MS_LOGW("in aware quantization run CalQuantizationParams failed!");
            return RET_ERROR;
          }
          outTensor->quantParams.front() = std::move(quantParam);
        } else if ((*biasTensor)->dataType == DataType_DT_UINT8) {
          MS_ASSERT((*biasTensor)->data.size() == 1);
          void *oriTensorData = (*biasTensor)->data.data();
          auto *bias = static_cast<uint8_t *>(oriTensorData);
          if (bias == nullptr) {
            return RET_NULL_PTR;
          }
          auto status = CalQuantizationParams(quantParam, min + (*bias), max + (*bias));
          if (status != RET_OK) {
            MS_LOGW("in aware quantization run CalQuantizationParams failed!");
            return RET_ERROR;
          }
          outTensor->quantParams.front() = std::move(quantParam);
        } else {
          MS_LOGW("Unsupported tensor dataType: %d", (*biasTensor)->dataType);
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
  ~CalcRealDiv() override = default;
  int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) override {
    if (subGraph == nullptr || node == nullptr) {
      MS_LOGE("null pointer dereferencing.");
      return RET_NULL_PTR;
    }
    MS_ASSERT(node->inputIndex.size() == 2);
    MS_ASSERT(node->outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }

    if (inputParamDone != 2) {
      MS_LOGW("Can not determine realdiv inputTensor quantParam, node %s", node->name.c_str());
      return RET_ERROR;
    }
    if (outputParamDone != 1) {
      MS_ASSERT(outputParamDone == 0);
      MS_ASSERT(subGraph->allTensors.size() > node->outputIndex.front());
      auto &outTensor = subGraph->allTensors.at(node->outputIndex.front());

      if (outTensor == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }

      MS_ASSERT(subGraph->allTensors.size() > node->inputIndex.at(0));
      auto &tensor0 = subGraph->allTensors.at(node->inputIndex.at(0));

      if (tensor0 == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }

      MS_ASSERT(subGraph->allTensors.size() > node->inputIndex.at(1));
      auto &tensor1 = subGraph->allTensors.at(node->inputIndex.at(1));

      if (tensor1 == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }

      if (tensor1->refCount == MSCONST_WEIGHT_REFCOUNT && (tensor1->dims.empty() || tensor1->dims.size() == 1)) {
        auto quantParam = GetTensorQuantParams(tensor1);
        if (quantParam == nullptr) {
          MS_LOGE("null pointer dereferencing.");
          return RET_NULL_PTR;
        }
        MS_ASSERT(quantParam->inited);  // because QuantParamCalcer::Calc is called before
        auto min = quantParam->min;
        auto max = quantParam->max;
        {
          if (tensor1->dataType == DataType_DT_FLOAT) {
            MS_ASSERT(tensor1->data.size() == sizeof(float) / sizeof(uint8_t));
            void *oriTensorData = tensor1->data.data();
            auto *div = static_cast<float *>(oriTensorData);
            if (div == nullptr) {
              MS_LOGE("null pointer dereferencing.");
              return RET_NULL_PTR;
            }
            MS_ASSERT(*div != 0);
            auto status = CalQuantizationParams(quantParam, min / (*div), max / (*div));
            if (status != RET_OK) {
              MS_LOGW("in aware quantization run CalQuantizationParams failed!");
              return RET_ERROR;
            }
            outTensor->quantParams.front() = std::move(quantParam);
          } else if (tensor1->dataType == DataType_DT_UINT8) {
            MS_ASSERT(tensor1->data.size() == 1);
            void *oriTensorData = tensor1->data.data();
            auto *div = static_cast<uint8_t *>(oriTensorData);
            if (div == nullptr) {
              MS_LOGE("null pointer dereferencing.");
              return RET_NULL_PTR;
            }
            auto status = CalQuantizationParams(quantParam, min / (*div), max + (*div));
            if (status != RET_OK) {
              MS_LOGW("in aware quantization run CalQuantizationParams failed!");
              return RET_ERROR;
            }
            outTensor->quantParams.front() = std::move(quantParam);
          } else {
            MS_LOGW("Unsupported tensor dataType: %d", tensor1->dataType);
            return RET_ERROR;
          }
        }
      } else {
        MS_LOGW("Can not determine realDiv outputTensor quantParam, node %s", node->name.c_str());
        return RET_ERROR;
      }
    }
    return RET_OK;
  }
};

class CalcToSet : public QuantParamCalcer {
 public:
  CalcToSet(float min, float max) : min(min), max(max){};
  ~CalcToSet() override = default;
  int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) override {
    MS_ASSERT(subGraph != nullptr);
    MS_ASSERT(node != nullptr);
    MS_ASSERT(node->inputIndex.size() == 1);
    MS_ASSERT(node->outputIndex.size() == 1);
    auto status = QuantParamCalcer::Calc(subGraph, node);
    if (status != RET_OK) {
      MS_LOGW("Call QuantParamCalcer::Calc failed: %d", status);
      return status;
    }
    // input
    if (inputParamDone != node->inputIndex.size()) {
      MS_LOGW("Can not determine inputTensor quantParam, node %s", node->name.c_str());
      return RET_ERROR;
    }
    // output
    std::unique_ptr<QuantParamT> quantParam(new QuantParamT());
    quantParam->scale = (max - min) / 256;
    MS_ASSERT(quantParam->scale != 0);
    quantParam->zeroPoint = int32_t(std::round(256 - max / quantParam->scale));
    quantParam->min = min;
    quantParam->max = max;
    quantParam->inited = true;
    MS_ASSERT(subGraph->allTensors.size() > node->outputIndex.front());
    auto &outTensor = subGraph->allTensors.at(node->outputIndex.front());
    MS_ASSERT(outTensor != nullptr);
    outTensor->quantParams.front() = std::move(quantParam);
    return RET_OK;
  }

 protected:
  float min;
  float max;
};

class CalcActivation : public QuantParamCalcer {
 public:
  CalcActivation() = default;
  ~CalcActivation() override = default;

  int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) override {
    MS_ASSERT(subGraph != nullptr);
    MS_ASSERT(node != nullptr);
    MS_ASSERT(node->inputIndex.size() == 1);
    MS_ASSERT(node->outputIndex.size() == 1);
    MS_ASSERT(node->attr.AsActivation() != nullptr);
    if (node->attr.AsActivation()->type == ActivationType_SIGMOID) {
      auto calcToSet = CalcToSet(0, 1);
      return calcToSet.Calc(subGraph, node);
    } else {
      auto calCommon = CommonCalcer();
      return calCommon.Calc(subGraph, node);
    }
  }
};

QuantParamCalcRegister::QuantParamCalcRegister() {
  _registerMap[OpT_Concat] = new CalcConcat();
  _registerMap[OpT_Activation] = new CalcActivation();
  _registerMap[OpT_Add] = new CalcAdd();
  _registerMap[OpT_Mul] = new CommonCalcer();
  _registerMap[OpT_Conv2D] = new CommonCalcer();
  _registerMap[OpT_DepthwiseConv2D] = new CommonCalcer();
  _registerMap[OpT_Pooling] = new LinearCalcer();
  _registerMap[OpT_Resize] = new LinearCalcer();
  _registerMap[OpT_Reshape] = new LinearCalcer();
  _registerMap[OpT_Shape] = new LinearCalcer();  // todo if shape influence postNode's output quantParam
  _registerMap[OpT_Reduce] = new LinearCalcer();
  _registerMap[OpT_SoftMax] = new CalcToSet(0, 1);
  _registerMap[OpT_Squeeze] = new LinearCalcer();
  _registerMap[OpT_RealDiv] = new CalcRealDiv();
  _registerMap[OpT_BiasAdd] = new CommonCalcer();
  _registerMap[OpT_Reduce] = new LinearCalcer();
  _registerMap[OpT_Transpose] = new LinearCalcer();
  _registerMap[OpT_MatMul] = new CommonCalcer();
  _registerMap[OpT_FullConnection] = new CommonCalcer();
  _registerMap[OpT_Nchw2Nhwc] = new LinearCalcer();
  _registerMap[OpT_Nhwc2Nchw] = new LinearCalcer();
  // todo
  // detection_postprocess op's quant param will not infer only fetch from preNode or postNode
  // because we will not insert quantTransNode after this node in tflite_graph_8bit model if input data is float.
  // if quantTransNode is inserted after detection_postprocess node, there will be some errors
  _registerMap[OpT_DetectionPostProcess] = new CommonCalcer();
}

QuantParamCalcRegister *QuantParamCalcRegister::GetInstance() {
  static QuantParamCalcRegister instance;
  return &instance;
}

QuantParamCalcer *QuantParamCalcRegister::GetQuantParamCalcer(const OpT opType) {
  auto it = _registerMap.find(opType);
  if (it != _registerMap.end()) {
    return it->second;
  }
  return nullptr;
}

QuantParamCalcRegister::~QuantParamCalcRegister() {
  for (auto &item : _registerMap) {
    delete item.second;
    item.second = nullptr;
  }
  _registerMap.clear();
}
}  // namespace predict
}  // namespace mindspore
