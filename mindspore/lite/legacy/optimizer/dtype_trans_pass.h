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

#ifndef MINDSPORE_PREDICT_DTYPE_TRANS_PASS_H
#define MINDSPORE_PREDICT_DTYPE_TRANS_PASS_H

#include "tools/converter/optimizer.h"
#include "tools/converter/common/graph_util.h"
#include "tools/converter/common/node_util.h"
#include "tools/converter/common/tensor_util.h"
#include "ir/dtype/type_id.h"

namespace mindspore {
namespace lite {
enum DTypeTransNodeType { kUint8ToFP32, kFP32ToUint8 };

class DTypeTransPass : public GraphPass {
 public:
  DTypeTransPass() : id(0){};

  ~DTypeTransPass() override = default;

  STATUS Run(MetaGraphT *graph) override;

  void SetInputDataDType(TypeId dataType);

 private:
  STATUS DoModelInputDTypeTrans(MetaGraphT *graph);

  STATUS DoModelOutputDTypeTrans(MetaGraphT *graph);

  STATUS DoNodeInoutDTypeTrans(MetaGraphT *graph);

  NodeIter InsertDTypeTransNode(std::unique_ptr<MetaGraphT> &graph, NodeIter existNodeIter, InsertPlace place,
                                size_t inoutIdx, DTypeTransNodeType nodeType, STATUS &errorCode);

//  std::unique_ptr<QuantParamArrayT> GetQuantParam(std::unique_ptr<MetaGraphT> &subGraph, NodeIter existNodeIter,
//                                                  InsertPlace place, size_t inoutIdx);

 private:
  size_t id;
  TypeId inputDataDType = kNumberTypeFloat;

  OpDefCopyer castOpCopyer = [](std::unique_ptr<CNodeT> &inOpDef) -> std::unique_ptr<CNodeT> {
    std::unique_ptr<CNodeT> newOpDef(new (std::nothrow) CNodeT);
    if (newOpDef == nullptr) {
      MS_LOG(ERROR) << "new OpDefT failed";
      return nullptr;
    }
    newOpDef->name = inOpDef->name;
    newOpDef->quantType = inOpDef->quantType;
    newOpDef->primitive->value.type = inOpDef->primitive->value.type;

    auto oldQuantDTypeCastParam = inOpDef->attr.AsQuantDTypeCast();
    auto QuantDTypeCastParam = new (std::nothrow) QuantDTypeCastT;
    if (QuantDTypeCastParam == nullptr) {
      MS_LOGE("new QuantDTypeCast failed");
      return nullptr;
    }
    QuantDTypeCastParam->srcT = oldQuantDTypeCastParam->srcT;
    QuantDTypeCastParam->dstT = oldQuantDTypeCastParam->dstT;
    newOpDef->attr.value = QuantDTypeCastParam;

    newOpDef->quantParam.clear();
    for (size_t i = 0; i < inOpDef->quantParam.size(); i++) {
      auto &quantParam = inOpDef->quantParam.at(i);
      newOpDef->quantParam.emplace_back(std::move(CopyQuantParamArrayT(quantParam)));
    }

    return std::move(newOpDef);
  };
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_DTYPE_TRANS_PASS_H
