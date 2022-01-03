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

#include "expression/exports/exportReduce.h"
#include "nnacl/reduce_parameter.h"

namespace mindspore {
namespace lite {

std::unique_ptr<mindspore::schema::CNodeT> ExportReduce::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                        std::vector<uint32_t> outputIndex) {

auto reduce_param = reinterpret_cast<const ReduceParameter *>(node->OpParam());
auto reduce_node = Export::CreateNode(node,inputIndex,outputIndex);
auto prim = new schema::ReduceFusionT;
prim->keep_dims= reduce_param->keep_dims_;
prim->mode = static_cast<schema::ReduceMode>(reduce_param->mode_);
prim->coeff = reduce_param->coeff;
prim->reduce_to_end = reduce_param->reduce_to_end_;
reduce_node->primitive->value.value = prim;
return reduce_node;
}


static ExportRegister<ExportReduce> reg(schema::PrimitiveType_ReduceFusion);

}
}

