/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "mindspore/ops/op_def/other_op_name.h"
#include "frontend/expander/bprop/common_utils.h"
#include "include/common/utils/utils.h"
#include "ir/anf.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "mindspore/ops/common/index_enum.h"

namespace mindspore::expander::bprop {
using namespace mindspore::ops::common;

std::string GetStringFromNode(const NodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  ValuePtr value_ptr = node->BuildValue();
  MS_EXCEPTION_IF_NULL(value_ptr);
  if (!value_ptr->isa<StringImm>()) {
    MS_LOG(EXCEPTION) << "The value of node is not a string, node:" << node->ToString();
  }

  return GetValue<std::string>(value_ptr);
}

REG_BPROP_BUILDERS_BEGIN(GradCommOps)
REG_BPROP_BUILDER("AllReduce").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex0);
  auto out = ib->GetInput(kIndex1);
  auto dout = ib->GetInput(kIndex2);
  auto op = GetValue<std::string>(ib->GetAttr("op"));
  auto dy = dout;
  if (op == "prod") {
    dy = ib->Mul(dout, out);
  }
  auto dx = ib->Emit(kAllReduceOpName, {dy},
                     {{"op", MakeValue("sum")},
                      {"group", ib->GetAttr("group")},
                      {"index", ib->GetAttr("index")},
                      {"fusion", ib->GetAttr("fusion")},
                      {"no_eliminate", ib->GetAttr("no_eliminate")}});
  dx->set_debug_info("grad" + dx->debug_info());
  if (op == "prod") {
    return {ib->RealDiv(dx, x)};
  } else if (op == "sum") {
    return {dx};
  } else {
    auto z = ib->Equal(x, out);
    z = ib->Cast(z, ib->GetDtype(dx));
    return {ib->Mul(dx, z)};
  }
});

REG_BPROP_BUILDER("NeighborExchange").SetBody(BODYFUNC(ib) {
  auto dout = ib->GetInput(kIndex2);
  auto dx = ib->Emit("NeighborExchange", {dout},
                     {{"send_rank_ids", ib->GetAttr("recv_rank_ids")},
                      {"recv_rank_ids", ib->GetAttr("send_rank_ids")},
                      {"recv_shapes", ib->GetAttr("send_shapes")},
                      {"send_shapes", ib->GetAttr("recv_shapes")},
                      {"recv_type", ib->GetAttr("recv_type")},
                      {"group", ib->GetAttr("group")}});
  auto ins_name = ib->GetInstanceName();
  dx->set_debug_info("grad" + ins_name);
  return {dx};
});

REG_BPROP_BUILDER("AllGather").SetUnusedInputs({i0, i1}).SetBody(BODYFUNC(ib) {
  auto dout = ib->GetInput(kIndex2);
  auto dx = ib->Emit(kReduceScatterOpName, {dout},
                     {{"op", MakeValue("sum")},
                      {"rank_size", ib->GetAttr("rank_size")},
                      {"group", ib->GetAttr("group")},
                      {"fusion", ib->GetAttr("fusion")},
                      {"no_eliminate", MakeValue(true)}});
  auto ins_name = ib->GetInstanceName();
  dx->set_debug_info("grad" + ins_name);
  auto rank_size = GetValue<int64_t>(ib->GetAttr("rank_size"));
  if (rank_size == 0) {
    MS_LOG(EXCEPTION) << "The 'rank_size' can not be zero, but got" << rank_size;
  }
  auto mean_flag = GetValue<bool>(ib->GetAttr("mean_flag"));
  if (mean_flag) {
    auto scale = ib->Tensor(1.0 / rank_size, kFloat32);
    dx = ib->Mul(dx, scale);
  }
  return {dx};
});

REG_BPROP_BUILDER("_MirrorOperator").SetUnusedInputs({i0, i1}).SetBody(BODYFUNC(ib) {
  auto dout = ib->GetInput(kIndex2);
  auto dev_num = GetValue<int64_t>(ib->GetAttr("dev_num"));
  bool mean_flag = GetValue<bool>(ib->GetAttr("mean_flag"));
  if (dev_num == 1) {
    return {dout};
  }
  DAttr attrs{{"op", MakeValue("sum")},
              {"group", ib->GetAttr("group")},
              {"fusion", ib->GetAttr("fusion")},
              {"no_eliminate", MakeValue(true)}};
  if (ib->GetAttr("parameter") != nullptr) {
    (void)attrs.emplace_back("parameter", ib->GetAttr("parameter"));
  }
  auto dx = ib->Emit(kAllReduceOpName, {dout}, attrs);
  auto ins_name = ib->GetInstanceName();
  dx->set_debug_info("grad_mirror" + ins_name);
  if (mean_flag) {
    dx = ib->Mul(dx, ib->Tensor(1.0 / dev_num, ib->GetDtype(dx)));
  }
  return {dx};
});

REG_BPROP_BUILDER("InnerCommAllReduce").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex0);
  auto op = ib->GetInput(kIndex1);
  const auto &op_type = GetStringFromNode(op);
  auto group = ib->GetInput(kIndex2);
  auto out = ib->GetInput(kIndex3);
  auto dout = ib->GetInput(kIndex4);

  auto dy = dout;
  if (op_type == "prod") {
    dy = ib->Mul(dout, out);
  }

  auto group_value = group->BuildValue();
  auto dx = ib->Emit(kAllReduceOpName, {dy},
                     {{"op", MakeValue("sum")},
                      {"group", group_value},
                      {"index", MakeValue<int64_t>(0)},
                      {"fusion", MakeValue<int64_t>(0)},
                      {"no_eliminate", MakeValue(true)}});
  dx->set_debug_info("grad" + dx->debug_info());
  if (op_type == "prod") {
    dx = ib->RealDiv(dx, x);
  } else if (op_type != "sum") {
    auto z = ib->Equal(x, out);
    z = ib->Cast(z, ib->GetDtype(dx));
    dx = ib->Mul(dx, z);
  }

  return {dx, ib->OutZeros(op), ib->OutZeros(group)};
});

REG_BPROP_BUILDER("InnerCommAllGather").SetUnusedInputs({i0, i3}).SetBody(BODYFUNC(ib) {
  auto rank_size = ib->GetInput(kIndex1);
  auto group = ib->GetInput(kIndex2);
  auto dout = ib->GetInput(kIndex4);

  auto rank_size_value = rank_size->BuildValue();
  auto group_value = group->BuildValue();
  auto dx = ib->Emit(kReduceScatterOpName, {dout},
                     {{"op", MakeValue("sum")},
                      {"rank_size", rank_size_value},
                      {"group", group_value},
                      {"fusion", MakeValue<int64_t>(0)},
                      {"no_eliminate", MakeValue(true)}});
  auto ins_name = ib->GetInstanceName();
  dx->set_debug_info("grad" + ins_name);

  return {dx, ib->OutZeros(rank_size), ib->OutZeros(group)};
});

REG_BPROP_BUILDER("InnerCommReduceScatter").SetUnusedInputs({i0}).SetBody(BODYFUNC(ib) {
  auto rank_size = ib->GetInput(kIndex1);
  auto op = ib->GetInput(kIndex2);
  auto op_type = GetStringFromNode(op);
  auto group = ib->GetInput(kIndex3);

  if (op_type == "sum") {
    MS_LOG(EXCEPTION) << "The reducescatter bprop only support ReduceOp.SUM until now.";
  }

  auto group_value = group->BuildValue();

  auto dout = ib->GetInput(kIndex5);
  auto dx = ib->Emit(kAllGatherOpName, {dout}, {{"group", group_value}});
  auto ins_name = ib->GetInstanceName();
  dx->set_debug_info("grad" + ins_name);
  return {dx, ib->OutZeros(rank_size), ib->OutZeros(op), ib->OutZeros(group)};
});

REG_BPROP_BUILDER("InnerCommIrecv").SetUnusedInputs({i2, i4, i5}).SetBody(BODYFUNC(ib) {
  auto tag = ib->GetInput(kIndex0);
  auto rank = ib->GetInput(kIndex1);
  auto shape = ib->GetInput(kIndex2);
  auto group = ib->GetInput(kIndex3);
  auto dtype_node = ib->GetInput(kIndex4);
  auto dout = ib->GetInput(kIndex6);

  auto out_tensor = ib->Tensor(0.0, kFloat16);

  auto send_out =
    ib->Emit(kSendOpName, {dout},
             {{"sr_tag", tag->BuildValue()}, {"dest_rank", rank->BuildValue()}, {"group", group->BuildValue()}});
  auto dx = ib->Depend(ib->Cast(out_tensor, dtype_node), send_out);

  return {
    dx, ib->OutZeros(tag), ib->OutZeros(rank), ib->OutZeros(shape), ib->OutZeros(group), ib->OutZeros(dtype_node)};
});

REG_BPROP_BUILDER("InnerCommIsend").SetUnusedInputs({i0, i4, i5}).SetBody(BODYFUNC(ib) {
  auto input = ib->GetInput(kIndex0);
  auto rank = ib->GetInput(kIndex1);
  auto group = ib->GetInput(kIndex2);
  auto tag = ib->GetInput(kIndex3);

  auto shape = ib->GetShape(input);
  auto dtype = ib->GetDtype(input);
  auto virtual_input = ib->Tensor(0.0, dtype);

  auto dx = ib->Emit(kReceiveOpName, {virtual_input},
                     {{"sr_tag", tag->BuildValue()},
                      {"src_rank", rank->BuildValue()},
                      {"shape", MakeValue(shape)},
                      {"dtype", dtype},
                      {"group", group->BuildValue()}});

  return {dx, ib->OutZeros(rank), ib->OutZeros(group), ib->OutZeros(tag)};
});

REG_BPROP_BUILDER("AllGatherMatmul").SetUnusedInputs({i0, i2, i7, i8, i9}).SetBody(BODYFUNC(ib) {
  auto x1 = ib->GetInput(kAllGatherMatmulInputX1Index);
  auto x2 = ib->GetInput(kAllGatherMatmulInputX2Index);
  auto bias = ib->GetInput(kAllGatherMatmulInputBiasIndex);
  auto trans_x1 = ib->GetInput(kAllGatherMatmulInputTransX1Index);
  auto trans_x2 = ib->GetInput(kAllGatherMatmulInputTransX2Index);
  auto group = ib->GetInput(kAllGatherMatmulInputGroupIndex);
  auto rank_size = ib->GetInput(kAllGatherMatmulInputRankSizeIndex);
  auto gather_index = ib->GetInput(kAllGatherMatmulInputGatherIndexIndex);
  auto comm_turn = ib->GetInput(kAllGatherMatmulInputCommTurnIndex);
  auto stream_mode = ib->GetInput(kAllGatherMatmulInputStreamModeIndex);
  auto out = ib->GetInput(kAllGatherMatmulInputNum);
  auto d_out = ib->GetInput(kAllGatherMatmulInputNum + 1);

  auto trans_x1_value = mindspore::GetScalarValue<bool>(trans_x1->BuildValue()).value();
  auto trans_x2_value = mindspore::GetScalarValue<bool>(trans_x2->BuildValue()).value();

  NodePtr d_all_gather_x1;
  if (trans_x1_value) {
    d_all_gather_x1 = ib->MatMul(x2, ib->TupleGetItem(d_out, 0), (trans_x1_value && trans_x2_value), (trans_x1_value || (!trans_x2_value)))
      + ib->TupleGetItem(d_out, 1);
  } else {
    d_all_gather_x1 = ib->MatMul(ib->TupleGetItem(d_out, 0), x2, (trans_x1_value && trans_x2_value), (trans_x1_value || (!trans_x2_value)))
      + ib->TupleGetItem(d_out, 1);
  }
  auto d_x1 = ib->Emit(
    kReduceScatterOpName,
    {d_all_gather_x1},
    {
      {"op", MakeValue("sum")},
      {"rank_size", rank_size->BuildValue()},
      {"group", group->BuildValue()},
      {"fusion", MakeValue<int64_t>(0)},
      {"no_eliminate", MakeValue(true)}
    }
  );
  NodePtr d_x2;
  if (trans_x2_value) {
    d_x2 = ib->MatMul(ib->TupleGetItem(d_out, 0), ib->TupleGetItem(out, 1), (!trans_x1_value) || trans_x2_value, trans_x1_value && trans_x2_value);
  } else {
    d_x2 = ib->MatMul(ib->TupleGetItem(out, 1), ib->TupleGetItem(d_out, 0), (!trans_x1_value) || trans_x2_value, trans_x1_value && trans_x2_value);
  }

  return {
    d_x1,
    d_x2,
    ib->OutZeros(bias),
    ib->OutZeros(trans_x1),
    ib->OutZeros(trans_x2),
    ib->Tensor(0),
    ib->OutZeros(rank_size),
    ib->OutZeros(gather_index),
    ib->OutZeros(comm_turn),
    ib->OutZeros(stream_mode)
  };
});

REG_BPROP_BUILDER("MatmulReduceScatter").SetUnusedInputs({i2, i7, i8, i9}).SetBody(BODYFUNC(ib) {
  auto x1 = ib->GetInput(kMatmulReduceScatterInputX1Index);
  auto x2 = ib->GetInput(kMatmulReduceScatterInputX2Index);
  auto bias = ib->GetInput(kMatmulReduceScatterInputBiasIndex);
  auto trans_x1 = ib->GetInput(kMatmulReduceScatterInputTransX1Index);
  auto trans_x2 = ib->GetInput(kMatmulReduceScatterInputTransX2Index);
  auto group = ib->GetInput(kMatmulReduceScatterInputGroupIndex);
  auto rank_size = ib->GetInput(kMatmulReduceScatterInputRankSizeIndex);
  auto reduce_op = ib->GetInput(kMatmulReduceScatterInputReduceOpIndex);
  auto comm_turn = ib->GetInput(kMatmulReduceScatterInputCommTurnIndex);
  auto stream_mode = ib->GetInput(kMatmulReduceScatterInputStreamModeIndex);
  auto out = ib->GetInput(kMatmulReduceScatterInputNum);
  auto d_out = ib->GetInput(kMatmulReduceScatterInputNum + 1);

  auto trans_x1_value = mindspore::GetScalarValue<bool>(trans_x1->BuildValue()).value();
  auto trans_x2_value = mindspore::GetScalarValue<bool>(trans_x2->BuildValue()).value();

  NodePtr all_gather_matmul_out;
  if (trans_x1_value) {
    all_gather_matmul_out = ib->AllGatherMatmul(
      x2,
      d_out,
      ib->EmitValue(mindspore::kNone),
      ib->Value(trans_x1_value && trans_x2_value),
      ib->Value(trans_x1_value || (!trans_x2_value)),
      group,
      rank_size,
      ib->Value<int64_t>(0),
      comm_turn,
      stream_mode
    );
  } else {
    all_gather_matmul_out = ib->AllGatherMatmul(
      d_out,
      x2,
      ib->EmitValue(mindspore::kNone),
      ib->Value(trans_x1_value && trans_x2_value),
      ib->Value(trans_x1_value || (!trans_x2_value)),
      group,
      rank_size,
      ib->Value<int64_t>(0),
      comm_turn,
      stream_mode
    );
  }
  auto d_x1 = ib->TupleGetItem(all_gather_matmul_out, 0);
  NodePtr d_x2;
  if (trans_x2_value) {
    d_x2 = ib->MatMul(ib->TupleGetItem(all_gather_matmul_out, 1), x1, (!trans_x1_value) || trans_x2_value, trans_x1_value && trans_x2_value);
  } else {
    d_x2 = ib->MatMul(x1, ib->TupleGetItem(all_gather_matmul_out, 1), (!trans_x1_value) || trans_x2_value, trans_x1_value && trans_x2_value);
  }

  return {
    d_x1,
    d_x2,
    ib->OutZeros(bias),
    ib->OutZeros(trans_x1),
    ib->OutZeros(trans_x2),
    ib->Tensor(0),
    ib->OutZeros(rank_size),
    ib->Tensor(0),
    ib->OutZeros(comm_turn),
    ib->OutZeros(stream_mode)
  };
});

REG_BPROP_BUILDERS_END
}  // namespace mindspore::expander::bprop
