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

#ifndef MINDSPORE_PREDICT_MATMUL_BIASADD_FUSION_PASS_H
#define MINDSPORE_PREDICT_MATMUL_BIASADD_FUSION_PASS_H

#include "fusion_pass.h"
#include "converter/common/graph_util.h"

namespace mindspore {
namespace predict {
constexpr const char *MATMUL_NAME = "MATMUL";

class MatMulBiasAddFusionPass : public FusionPass {
 public:
  MatMulBiasAddFusionPass() = default;

  ~MatMulBiasAddFusionPass() override;

  STATUS DefinePattern() override;

  STATUS DoFusion(GraphDefT *graph, std::string patternName,
                  std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) override;

  STATUS Run(GraphDefT *graph) override;

 protected:
  STATUS AddFullConnectionBiasTensor(std::shared_ptr<Path> matMulPath, std::shared_ptr<Path> dstPath,
                                     SubGraphDefT *subGraph);
  STATUS InsertTransposeNode(std::unique_ptr<SubGraphDefT> &subGraph, std::shared_ptr<Path> matMulPath);

 protected:
  bool transA = false;
  bool transB = false;
  size_t id = 0;

  OpDefCopyer TransposeOpCopyer = [](std::unique_ptr<OpDefT> &inOpDef) -> std::unique_ptr<OpDefT> {
    std::unique_ptr<OpDefT> newOpDef(new (std::nothrow) OpDefT);
    if (newOpDef == nullptr) {
      MS_LOGE("new OpDefT failed");
      return nullptr;
    }
    newOpDef->name = inOpDef->name;
    newOpDef->quantType = inOpDef->quantType;
    newOpDef->fmkType = inOpDef->fmkType;
    newOpDef->attr.type = OpT_Transpose;
    auto transposeParam = new (std::nothrow) TransposeT;
    if (transposeParam == nullptr) {
      MS_LOGE("new transposeParam failed");
      return nullptr;
    }
    auto inParam = inOpDef->attr.AsTranspose();
    MS_ASSERT(inParam != nullptr);
    transposeParam->conjugate = inParam->conjugate;
    transposeParam->perm.resize(inParam->perm.size());
    std::transform(inParam->perm.begin(), inParam->perm.end(), transposeParam->perm.begin(),
                   [](const int32_t ele) { return ele; });
    newOpDef->attr.value = transposeParam;
    return std::move(newOpDef);
  };
};
}  // namespace predict
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_MATMUL_BIASADD_FUSION_PASS_H
