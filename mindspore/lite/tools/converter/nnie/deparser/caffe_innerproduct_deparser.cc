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

#include "deparser/caffe_innerproduct_deparser.h"
#include <memory>
#include <vector>
#include <string>
#include "ops/op_utils.h"
#include "common/utils.h"
#include "checker/op_checker.h"
#include "ops/fusion/full_connection.h"

namespace mindspore {
namespace lite {
namespace {
constexpr size_t kWeightIndex = 2;
}  // namespace
STATUS CaffeInnerProductDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param,
                                          const PrimitivePtr &prim, const CNodePtrList &output_cnodes) {
  auto fc_prim = utils::cast<std::shared_ptr<mindspore::ops::FullConnection>>(prim);
  MS_ASSERT(fc_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("InnerProduct");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto fc_param = layer_param->mutable_inner_product_param();

  if (fc_prim->GetAttr(mindspore::ops::kAxis)) {
    fc_param->set_axis(fc_prim->get_axis());
  }
  if (fc_prim->GetAttr(mindspore::ops::kHasBias)) {
    fc_param->set_bias_term(fc_prim->get_has_bias());
  }
  if (AddBlob(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "add blob failed.";
    return RET_ERROR;
  }

  std::string op_type_name;
  if (nnie::GetPrimitiveType(cnode, &op_type_name) != RET_OK) {
    MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode->fullname_with_scope();
    return RET_ERROR;
  }

  std::vector<int64_t> output_shape;
  if (GetAnfNodeShape(cnode, &output_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return RET_ERROR;
  }
  if (fc_prim->GetAttr("num_output") != nullptr) {
    auto num_output = GetValue<uint32_t>(fc_prim->GetAttr("num_output"));
    if (output_shape.back() != num_output) {
      MS_LOG(ERROR) << "num is error ";
      return RET_ERROR;
    }
    fc_param->set_num_output(num_output);
  } else {
    fc_param->set_num_output(output_shape.back());
  }

  ShapeVector shape_vector;
  MS_ASSERT(cnode->input(kWeightIndex) != nullptr);
  auto status = nnie::GetShapeVectorFromParameter(cnode->input(kWeightIndex), &shape_vector);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  if (shape_vector.front() != output_shape.back() && shape_vector.back() == output_shape.back()) {
    fc_param->set_transpose(true);
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeInnerProductDeparser("FullConnection", new CaffeInnerProductDeparser());
CaffeNodeDeparserRegistrar g_caffeMatMulProductDeparser("MatMul", new CaffeInnerProductDeparser());
CaffeNodeDeparserRegistrar g_caffeGemmProductDeparser("Gemm", new CaffeInnerProductDeparser());
}  // namespace lite
}  // namespace mindspore
