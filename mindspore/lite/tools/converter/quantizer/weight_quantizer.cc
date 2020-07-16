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

#include "weight_quantizer.h"
#include "common/common.h"

using std::string;
using std::vector;

namespace mindspore {
namespace lite {
inline namespace quant {

WeightQuantizer::WeightQuantizer(FuncGraphPtr graph, const string &weightSize,
                                 const std::string &convWeightChannelThreshold, const std::string &bitNum)
    : Quantizer(graph) {
  auto quantSize = static_cast<size_t>(std::stoull(weightSize));
  this->bitNum = static_cast<size_t>(std::stoull(bitNum));
  auto convQuantWeightChannelThreshold = static_cast<size_t>(std::stoull(convWeightChannelThreshold));
  //TODO update stractory
  mStrategy.reset(new QuantStrategy(quantSize, convQuantWeightChannelThreshold));
}

// uint32_t GetConvChannel(TensorDefT *weight) {
//   uint32_t channel = 0;
//   const vector<int> dims = weight->dims;

//   switch (weight->format) {
//     case Format_NCHW:
//     case Format_KCHW:
//     case Format_NC4HW4:
//       channel = static_cast<uint32_t>(dims[NCHW_N]);
//       break;
//     case Format_NHWC:
//     case Format_HWKC:
//       channel = static_cast<uint32_t>(dims[NHWC_N]);
//       break;
//     case Format_HWCK:
//       channel = static_cast<uint32_t>(dims[HWCK_K]);
//       break;
//     case Format_CKHW:
//       channel = static_cast<uint32_t>(dims[CKHW_K]);
//       break;
//     default:
//       MS_LOGE("Unsupported format: %d", weight->format);
//       return 0;
//   }
//   return channel;
// }

STATUS WeightQuantizer::DoConvQuantize(std::vector<AnfNodePtr> &nodes) {
  for (auto &node : nodes) {
      if (!mStrategy->CanConvOpQuantized(node)) {
        continue;
      } 

      auto cnode = dyn_cast<mindspore::CNode>(node);
      // get perchannel quant params
      auto weightShape = dyn_cast<mindspore::abstract::Shape>(cnode->input(1)->Shape());
      uint32_t channels = weightShape->shape()[1];
      if (channels == 0) {
        MS_LOG(ERROR) << "invalid shape channels!";
        return RET_PARAM_INVALID;
      }  

      if (!node->isa<Parameter>()) {
        return RET_ERROR;
      }

      // get weight param
      auto ite = paramMap.find(node->ToString());
      if (ite == paramMap.end()) {
        return RET_ERROR;
      }

      // start quant
      ParamValueLitePtr paramValue = std::static_pointer_cast<ParamValueLite>(ite->second->default_param());
      auto status = QuantFilter(paramValue, QuantType_WeightQuant, bitNum);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "QuantFilter failed :" << status;
        return status;
      }         
  }

  return RET_OK;
}

STATUS WeightQuantizer::DoMulQuantize(std::vector<AnfNodePtr> &nodes) {
  for (auto &node : nodes) {
      if (!mStrategy->CanMulOpQuantized(node)) {
        continue;
      } 

      size_t i = 1;
      auto cnode = node->cast<CNodePtr>();
      for (i = 1; i < cnode->size(); i++) {
        AnfNodePtr input = cnode->input(i);
        if(input->isa<Parameter>()) {
          break;
        }
      }
      if (i == 2) {
        return RET_ERROR;
      }

      // get weight param
      auto ite = paramMap.find(node->ToString());
      if (ite == paramMap.end()) {
        return RET_ERROR;
      }
      /*TODO typ judge*/
      ParamValueLitePtr paramValue = std::static_pointer_cast<ParamValueLite>(ite->second->default_param());
      auto status = QuantFilter(paramValue, QuantType_WeightQuant, bitNum);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "QuantFilter failed :" << status;
        return status;
      }          
  }

  return RET_OK;
}

STATUS WeightQuantizer::DoQuantize() {
  auto ret = RET_OK;
  std::vector<AnfNodePtr> nodes = TopoSort(funcGraph->get_return(), SuccIncoming, AlwaysInclude);
  ret = DoConvQuantize(nodes);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "DoConvQuantize failed :" << ret;
    return ret;
  }
  ret = DoMulQuantize(nodes);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "DoMulQuantize failed :" << ret;
    return ret;
  }
  return ret;
}
}  // namespace quant
}  // namespace lite
}  // namespace mindspore
