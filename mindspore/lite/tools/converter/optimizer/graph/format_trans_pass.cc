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

#include "mindspore/lite/tools/converter/optimizer/graph/format_trans_pass.h"
#include "mindspore/lite/tools/converter/common/converter_op_utils.h"
#include "mindspore/lite/tools/converter/common/node_util.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/tools/common/common.h"
#include "mindspore/lite/tools/common/utils.h"

namespace mindspore {
namespace lite {
#define kMinInputNum 1
#define kOutputNum 1

STATUS FormatTransPass::Run(schema::MetaGraphT *graph) {
  if (fmkType == converter::FmkType_TF) {
    return RET_OK;
  }
  MS_ASSERT(graph != nullptr);
  auto status = DoModelInputFormatTrans(graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "DoModelInputFormatTrans failed : " << status;
    return status;
  }
  status = DoNodeInoutFormatTrans(graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "DoNodeInoutFormatTrans failed : " << status;
    return status;
  }
  return RET_OK;
}

STATUS FormatTransPass::DoModelInputFormatTrans(schema::MetaGraphT *graph) {
  if (fmkType == converter::FmkType_TF || fmkType == FmkType_TFLITE) {
    return RET_OK;
  }
  MS_ASSERT(graph != nullptr);
  // insert trans node in model input tensor
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    if (subGraph->nodes.empty()) {
      continue;
    }
    auto graphInputIdxes = subGraph->inputIndex;
    for (size_t i = 0; i < graphInputIdxes.size(); i++) {
      auto inputIdx = graphInputIdxes.at(i);
      MS_ASSERT(inputIdx < subGraph->allTensors.size());
      auto &tensor = subGraph->allTensors.at(inputIdx);
      if (tensor->dims.size() != kNCHWDimNumber) {
        continue;
      }

      for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
        auto &node = *iter;
        for (size_t inputIndexIdx = 0; inputIndexIdx < node->inputIndex.size(); inputIndexIdx++) {
          if (node->inputIndex.at(inputIndexIdx) == inputIdx) {
            STATUS status = RET_OK;
            iter = InsertFormatTransNode(subGraph, iter, kBefore, inputIndexIdx, kNHWC2NCHW, status);
            if (status != RET_OK) {
               MS_LOG(ERROR) << "InsertNchw2NhwcNode before " << (*iter)->name << " failed";
              return status;
            }
            // set first tensor format to nchw
            auto &transNode = *(iter - 1);
            MS_ASSERT(transNode != nullptr);
            MS_ASSERT(transNode->inputIndex.size() == 1);
            MS_ASSERT(subGraph->allTensors.size() > transNode->inputIndex.front());
            auto &graphInTensor = subGraph->allTensors.at(transNode->inputIndex.front());
            graphInTensor->format = Format_NHWC;
            // assume parser not reformat shape
            auto oldDims = graphInTensor->dims;
            graphInTensor->dims = {oldDims[NCHW_N], oldDims[NCHW_H], oldDims[NCHW_W], oldDims[NCHW_C]};
            break;
          }
        }
      }
    }
  }
  return RET_OK;
}

// inference needed inputFormat:
//           conv     deconv     depth     dedepth
// fp32      NCHW     NCHW       NCHW      NCHW
// uint8     NCHW      ?         NCHW        ?
STATUS FormatTransPass::DoNodeInoutFormatTrans(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);
  // insert before and after the op cal by nchw/nc4hw4
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      FormatTransNodeType beforeNodeType, afterNodeType;
      if (fmkType == converter::FmkType_TF || fmkType == FmkType_TFLITE) {      // inference by nhwc
        if (quantType == QuantType_AwareTrainning) {                 // awaretrainning op use nhwc
          if (IsContain(GetUint8NhwcOpList(), GetOpType(**iter))) {  // uint8NhwcOp only support nhwc
            continue;
          }
          if (!IsContain(GetNhwcOpList(), GetOpType(**iter))) {
            continue;
          }
        } else {
          if (!IsContain(GetNhwcOpList(), GetOpType(**iter))) {
            continue;
          }
        }
        beforeNodeType = kNHWC2NCHW;
        afterNodeType = kNCHW2NHWC;
      } else if (fmkType == FmkType_CAFFE || fmkType == FmkType_ONNX) {  // inference by nchw
        if (quantType == QuantType_AwareTrainning) {                     // awaretrainning op use nhwc
          if (!IsContain(GetUint8NhwcOpList(), GetOpType(**iter))) {     // uint8NhwcOp only support nhwc
            continue;
          }
        } else {
          continue;
        }
        beforeNodeType = kNCHW2NHWC;
        afterNodeType = kNHWC2NCHW;
      } else if (fmkType == FmkType_MS) {
        if (!IsContain(GetNhwcOpList(), GetOpType(**iter))) {
          continue;
        }
        beforeNodeType = kNCHW2NHWC;
        afterNodeType =  kNHWC2NCHW;
      } else {
        MS_LOG(ERROR) << "Unsupported fmk: " << fmkType;
        return RET_ERROR;
      }
      auto &node = *iter;
      auto nodeName = node->name;
      if (node->inputIndex.size() < kMinInputNum) {
        MS_LOG(ERROR) << "Op should have " << kMinInputNum << " input tensor at least";
        return RET_ERROR;
      }
      if (node->outputIndex.size() != kOutputNum) {
        MS_LOG(ERROR) << "Op should have " << kOutputNum << " output tensor";
        return RET_ERROR;
      }
      STATUS status;
      iter = InsertFormatTransNode(subGraph, iter, kBefore, 0, beforeNodeType, status);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "InsertNhwc2NchwNode before " << nodeName << "failed";
        return RET_ERROR;
      }

      iter = InsertFormatTransNode(subGraph, iter, kAfter, 0, afterNodeType, status);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "InsertNhwc2NchwNode after " << nodeName << "failed";
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

NodeIter FormatTransPass::InsertFormatTransNode(std::unique_ptr<schema::MetaGraphT> &subGraph, NodeIter existNodeIter,
                                                InsertPlace place, size_t inoutIdx, FormatTransNodeType nodeType,
                                                STATUS &errorCode) {
  MS_ASSERT((*existNodeIter) != nullptr);
  auto existNodeName = (*existNodeIter)->name;
  std::string tileName;
  if (place == kBefore) {
    tileName = existNodeName + "_pre";
  } else {
    tileName = existNodeName + "_post";
  }
  auto transNode = std::unique_ptr<schema::CNodeT>(new (std::nothrow) schema::CNodeT);
  if (transNode == nullptr) {
    // MS_LOGE("new TransNode failed");
    errorCode = RET_ERROR;
    return subGraph->nodes.end();
  }
  transNode->fmkType = fmkType;

  if (nodeType == kNCHW2NHWC) {
    transNode->name = "nchw2nhwc_" + tileName + std::to_string(id++);
    transNode->attr.type = OpT_Nchw2Nhwc;
  } else {
    transNode->name = "nhwc2nchw_" + tileName + std::to_string(id++);
    transNode->attr.type = OpT_Nhwc2Nchw;
  }
  return InsertNode(subGraph, existNodeIter, place, inoutIdx, std::move(transNode), errorCode);
}

// void FormatTransPass::SetQuantType(QuantType quantType) { this->quantType = quantType; }

void FormatTransPass::SetFmk(converter::FmkType fmkType) { this->fmkType = fmkType; }

}  // namespace lite
}  // namespace mindspore
