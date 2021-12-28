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

#include "src/expression/exports/exportBatchNorm.h"
#include "nnacl/batchnorm_parameter.h"
namespace mindspore {
namespace lite {

std::unique_ptr<mindspore::schema::CNodeT> ExportBatchnorm::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                        std::vector<uint32_t> outputIndex) {

  auto bn_param = reinterpret_cast<const BatchNormParameter *>(node->OpParam());
  auto bn_node = Export::CreateNode(node,inputIndex,outputIndex);
  auto prim = new schema::BatchNormT;
  prim->epsilon = bn_param->epsilon_;
  bn_node->primitive->value.value = prim;
  return bn_node;
}

static ExportRegister<ExportBatchnorm> reg(schema::PrimitiveType_BatchNorm);

}  // namespace lite
}  // namespace mindspore
