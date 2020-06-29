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

#include "anf_transform.h"
#include "utils/log_adapter.h"
#include "tools/lite/common/op_utils.h"
#include "tools/lite/converter/converter_flags.h"
#include <iostream>

#include "mindspore/ccsrc/pre_activate/ascend/ir_fusion/matmul_biasadd_fusion.h"
#include "mindspore/ccsrc/pre_activate/ascend/lite/conv_bn_relu_fusion.h"

//#include "aware_quantizer.h"
//#include "weight_quantizer.h"
//#include "post_training.h"

#include "converter.h"

using std::string;
namespace mindspore {
namespace lite {
AnfTransform::AnfTransform() = default;

AnfTransform::~AnfTransform() = default;

void AnfTransform::SetGraphDef(mindspore::lite::GraphDefT *_dstDef) { graphDefT = _dstDef; }

FuncGraphPtr AnfTransform::Transform(const FuncGraphPtr old_graph) {
  auto optimizer = std::make_shared<opt::GraphOptimizer>();
  auto pm = std::make_shared<opt::PassManager>();
  //auto pass1 = std::make_shared<opt::MatmulBiasaddFusion>();
  //pm->AddPass(pass1);
  auto pass2 = std::make_shared<opt::ConvBnReluFusion>();
  pm->AddPass(pass2);
  optimizer->AddPassManager(pm);
  FuncGraphPtr new_graph = optimizer->Optimize(old_graph);
  return new_graph;
}
}  // namespace lite
}  // namespace mindspore
