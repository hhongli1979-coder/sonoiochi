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

#include "src/expression/ops/reduce.h"
#include "src/expression/ops/tile.h"
#include "src/expression/ops/reshape.h"
#include "src/expression/ops.h"
#include "src/expression/ops_utils.h"
#include "nnacl/reduce_parameter.h"
#include "src/expression/import.h"


namespace mindspore {
namespace lite {
ReduceM::ReduceM(schema::ReduceMode mode, bool keep_dims, const std::vector<int> &axis) : Node() {
  expr()->SetSize(2);
  ReduceParameter *param = reinterpret_cast<ReduceParameter *>(malloc(sizeof(ReduceParameter)));
  param->mode_ = mode;
  param->keep_dims_ = keep_dims;
  param->reduce_to_end_ = false;  // TODO what is it?
  SetOpParam(param);
  set_name(UniqueName("Reduce"));
  set_primitive(schema::PrimitiveType_ReduceFusion);
  Node::CreateConstTensor(1, {static_cast<int32_t>(axis.size())}, kNumberTypeInt32, KHWC, "axis", axis.data());
}

std::unique_ptr<mindspore::schema::CNodeT> ReduceM::CreateCNode(std::vector<uint32_t> inputIndex,
                                                                std::vector<uint32_t> outputIndex) {
  auto reduce_param = reinterpret_cast<const ReduceParameter *>(OpParam());
  auto reduce_node = Node::CreateCNode(inputIndex, outputIndex);
  auto prim = new schema::ReduceFusionT;
  prim->keep_dims = reduce_param->keep_dims_;
  prim->mode = static_cast<schema::ReduceMode>(reduce_param->mode_);
  prim->coeff = reduce_param->coeff;
  prim->reduce_to_end = reduce_param->reduce_to_end_;
  reduce_node->primitive->value.value = prim;
  return reduce_node;
}
static ImportReg reg(schema::PrimitiveType_ReduceFusion, ReturnNode<ReduceM>);

std::vector<EXPR *> ReduceM::Grad(EXPR *yt) {
  auto shpae_of_x = input(0)->dims();
  auto shpae_of_axis = input(1)->dims();
  // assume no dynamic shape
  ShapeReduce reduce_shape;
  auto output_shape_kept_dims = ShapeReduce()(shpae_of_x, shpae_of_axis);
  auto tile_scaling = VectorDiv()(shpae_of_x, output_shape_kept_dims);
  auto reshape = NN::Reshape(output_shape_kept_dims);
  reshape->set_name(name() + "/reshape");

  auto g = (*reshape)({yt}).front();
  auto tile = NN::Tile(tile_scaling);
  tile->set_name(name() + "/tile");
  auto sum_grad = (*tile)({g}).front();
  auto reduce_param = reinterpret_cast<const ReduceParameter *>(OpParam());
  if (reduce_param->mode_ == schema::ReduceMode_ReduceSum) {
    return {sum_grad};
  } else if (reduce_param->mode_ == schema::ReduceMode_ReduceMean) {
    // auto shpae_of_y = output(0)->dims();
    // auto shape_x_mul = std::accumulate(shpae_of_x.begin(), shpae_of_x.end(), 1, std::multiplies<int>());
    // auto shape_y_mul = std::accumulate(shpae_of_y.begin(), shpae_of_y.end(), 1, std::multiplies<int>());
    // auto div_shape = shape_x_mul / shape_y_mul;
    return {sum_grad};

  } else {
    return {};
  }
}

// @bprop_getters.register(P.ReduceMean)
// def get_bprop_reduce_mean(self):
//     """Grad definition for `ReduceMean` operation."""
//     div_op = P.RealDiv()
//     cast = P.Cast()
//     dtype = P.DType()

//     def bprop(x, axis, out, dout):
//         grad = _sum_grad(x, axis, dout)
//         shape_x = shape_op(x)
//         shape_out = shape_op(out)
//         if -1 in shape_x:
//             shape_x = dyn_shape_op(x)
//             shape_out = dyn_shape_op(out)
//             div_shape = reduce_prod(shape_x) / reduce_prod(shape_out)
//             dx = div_op(grad, cast(div_shape, dtype(grad)))
//         else:
//             div_shape = F.shape_mul(shape_x) / F.shape_mul(shape_out)
//             dx = div_op(grad, cast(F.scalar_to_array(div_shape), dtype(grad)))
//         return dx, zeros_like(axis)

//     return bprop

namespace NN {
Node *ReduceSum(bool keep_dims, const std::vector<int> &axis) {
  auto node = new ReduceM(schema::ReduceMode_ReduceSum, keep_dims, axis);
  node->set_name(Node::UniqueName("ReduceSum"));
  return node;
}
Node *ReduceMean(bool keep_dims, const std::vector<int> &axis) {
  auto node = new ReduceM(schema::ReduceMode_ReduceMean, keep_dims, axis);
  node->set_name(Node::UniqueName("ReduceMean"));
  return node;
}
}

}
}
