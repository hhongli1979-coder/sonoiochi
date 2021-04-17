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

#include "tools/converter/nnie/deparser/caffe_reduce_deparser.h"
#include <vector>
#include <string>
#include <memory>
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/op_utils.h"
#include "ops/fusion/reduce_fusion.h"

namespace mindspore {
namespace lite {
STATUS CaffeReduceDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim) {
  auto reduce_prim = utils::cast<std::shared_ptr<mindspore::ops::ReduceFusion>>(prim);
  MS_ASSERT(reduce_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Reduction");

  if (SetBottomTopLayer(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto reduce_param = layer_param->mutable_reduction_param();
  auto reduce_mode = reduce_prim->get_mode();
  switch (reduce_mode) {
    case mindspore::ReduceMode::Reduce_Mean:
      reduce_param->set_operation(caffe::ReductionParameter_ReductionOp_MEAN);
      break;
    case mindspore::ReduceMode::Reduce_Sum:
      reduce_param->set_operation(caffe::ReductionParameter_ReductionOp_SUM);
      break;
    case mindspore::ReduceMode::Reduce_Sum_Square:
      reduce_param->set_operation(caffe::ReductionParameter_ReductionOp_SUMSQ);
      break;
    case mindspore::ReduceMode::Reduce_ASum:
      reduce_param->set_operation(caffe::ReductionParameter_ReductionOp_ASUM);
      break;
    default:
      MS_LOG(ERROR) << "no supported reduce mode: " << reduce_mode;
      return RET_ERROR;
  }

  reduce_param->set_axis(GetValue<std::vector<int>>(reduce_prim->GetAttr(mindspore::ops::kAxes)).at(0));
  reduce_param->set_coeff(reduce_prim->get_coeff());

  return lite::RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeReduceDeparser("ReduceFusion", new CaffeReduceDeparser());
}  // namespace lite
}  // namespace mindspore
