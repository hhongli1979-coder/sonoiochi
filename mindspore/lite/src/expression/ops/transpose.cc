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

#include "src/expression/ops/transpose.h"
#include "nnacl/transpose.h"
#include "inner/model_generated.h"
#include "src/expression/import.h"

namespace mindspore {
namespace lite {

TransposeM::TransposeM(const std::vector<int> &vector) {
    auto param = malloc(sizeof(TransposeParameter));
    memset(param,0,sizeof(TransposeParameter));
    SetOpParam(param);
    expr()->SetSize(2);
    set_primitive(schema::PrimitiveType_Transpose);
    std::vector<int>dims = {static_cast<int>(vector.size())};
    set_name(UniqueName("Transpose"));
    CreateConstTensor(1, dims, kNumberTypeInt32, KHWC, "axis",vector.data());
}

int TransposeM::UnPopulate(const std::unique_ptr<schema::CNodeT> &cnode) {
  auto prim = new schema::TransposeT;
  cnode->primitive->value.value = prim;
  return RET_OK;
}


static ImportReg reg(schema::PrimitiveType_Transpose,ReturnNode<TransposeM>);

namespace NN { 
}

}
}
