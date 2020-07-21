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

#include "weight_quantizer.h"
#include "converter/common/converter_op_utils.h"
#include "common/mslog.h"
#include "common/common.h"

using std::string;
using std::vector;

namespace mindspore {
namespace predict {
inline namespace quant {

WeightQuantizer::WeightQuantizer(GraphDefT *graph, const string &weightSize,
                                 const std::string &convWeightChannelThreshold, const std::string &bitNum)
    : Quantizer(graph) {
  auto quantSize = static_cast<size_t>(std::stoull(weightSize));
  this->bitNum = static_cast<size_t>(std::stoull(bitNum));
  auto convQuantWeightChannelThreshold = static_cast<size_t>(std::stoull(convWeightChannelThreshold));
  mStrategy.reset(new QuantStrategy(quantSize, convQuantWeightChannelThreshold));
}

uint32_t GetConvChannel(TensorDefT *weight) {
  uint32_t channel = 0;
  const vector<int> dims = weight->dims;

  switch (weight->format) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_NC4HW4:
      channel = static_cast<uint32_t>(dims[NCHW_N]);
      break;
    case Format_NHWC:
    case Format_HWKC:
      channel = static_cast<uint32_t>(dims[NHWC_N]);
      break;
    case Format_HWCK:
      channel = static_cast<uint32_t>(dims[HWCK_K]);
      break;
    case Format_CKHW:
      channel = static_cast<uint32_t>(dims[CKHW_K]);
      break;
    default:
      MS_LOGE("Unsupported format: %d", weight->format);
      return 0;
  }
  return channel;
}

STATUS WeightQuantizer::DoConvQuantize() {
  for (auto &subGraph : graphDefT->subgraphs) {
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      OpDefT *node = (*iter).get();
      if (!mStrategy->CanConvOpQuantized(*(subGraph.get()), *node)) {
        continue;
      }
      auto inputIndexVec = node->inputIndex;
      if (inputIndexVec.size() < 2) {
        MS_LOGE("invalid conv's input tensors count!");
        return RET_ERROR;
      }
      TensorDefT *weight = subGraph->allTensors.at(inputIndexVec[1]).get();
      // do float data quantizion
      if (weight->dataType != DataType_DT_FLOAT) {
        MS_LOGW("not float conv!");
        continue;
      }
      // generate perchannel quant params
      uint32_t channels = GetConvChannel(weight);

      if (channels == 0) {
        MS_LOGE("invalid shape channels!");
        return RET_PARAM_INVALID;
      }
      auto status = QuantFilter(channels, weight, QuantType_WeightQuant, bitNum);
      if (status != RET_OK) {
        MS_LOGE("QuantFilter failed: %d", status);
        return status;
      }
      node->quantType = QuantType_WeightQuant;
    }
  }
  return RET_OK;
}

STATUS WeightQuantizer::DoMulQuantize() {
  for (auto &subGraph : graphDefT->subgraphs) {
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      OpDefT *node = (*iter).get();
      if (!mStrategy->CanMulOpQuantized(*(subGraph.get()), *node)) {
        continue;
      }
      auto inputIndexVec = node->inputIndex;
      if (inputIndexVec.size() < 2) {
        MS_LOGE("invalid conv's input tensors count!");
        return RET_ERROR;
      }

      TensorDefT *weight = nullptr;
      auto input0 = subGraph->allTensors.at(inputIndexVec[0]).get();
      auto input1 = subGraph->allTensors.at(inputIndexVec[1]).get();

      if (input0->data.data() != nullptr) {
        weight = input0;
      } else if (input1->data.data() != nullptr) {
        weight = input1;
      }

      if (weight == nullptr) {
        return RET_NULL_PTR;
      }
      // do float data quantizion
      if (weight->dataType != DataType_DT_FLOAT) {
        MS_LOGW("not float input!");
        continue;
      }
      // generate perchannel quant params
      auto status = QuantFilter(1, weight);
      if (status != RET_OK) {
        MS_LOGE("QuantFilter failed: %d", status);
        return status;
      }
      node->quantType = QuantType_WeightQuant;
    }
  }
  return RET_OK;
}

STATUS WeightQuantizer::DoQuantize() {
  auto ret = RET_OK;
  ret = DoConvQuantize();
  if (ret != RET_OK) {
    MS_LOGE("DoConvQuantize failed, ret: %d", ret);
    return ret;
  }
  ret = DoMulQuantize();
  if (ret != RET_OK) {
    MS_LOGE("DoMulQuantize failed, ret: %d", ret);
    return ret;
  }
  return ret;
}
}  // namespace quant
}  // namespace predict
}  // namespace mindspore
