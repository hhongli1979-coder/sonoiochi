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
#include "tools/optimizer/fusion/bidirection_lstm_fusion.h"
#include <memory>
#include "src/ops/primitive_c.h"
#include "src/common/utils.h"
#include "src/param_value_lite.h"
#include "schema/inner/model_generated.h"
#include "utils/utils.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "securec/include/securec.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kWhileCommonInputsLength = 3;
constexpr size_t kWhileUniqInputsLength = 14;  // 12 weights + 2 subgraphs
constexpr size_t kSmoothVarsLength = 8;
constexpr size_t kBiLstmNodeNums = 23;
const auto &p1 = std::placeholders::_1;

bool IsParameterNode(const BaseRef &n) { return utils::isa<ParameterPtr>(n); }

bool IsOpType(const BaseRef &n, const schema::PrimitiveType &type) {
  if (utils::isa<CNodePtr>(n) || utils::isa<ValueNodePtr>(n)) {
    return opt::GetCNodeType(n) == type;
  }
  return false;
}
}  // namespace

BiDirectionLstmFusion::BiDirectionLstmFusion(const std::string &name, bool multigraph)
    : PatternProcessPass(name, multigraph) {
  /*
   * vars for while input
   * common:
   * 0:const0 1:init_state 2:check_seq_len
   * fw_while_inputs:
   * 0:cond 1:body 2:i2i 3:i2f 4:i2c 5:i2o 6:c2i 7:c2f 8:c2c 9:c2o 10:i 11:f 12:c 13:o
   * bw_while_inputs:
   * 0:cond 1:body 2:i2i 3:i2f 4:i2c 5:i2o 6:c2i 7:c2f 8:c2c 9:c2o 10:i 11:f 12:c 13:o
   * smooth:
   * 0:fw_cell_old 1:fw_cell_new 2:fw_hidden_old 3:fw_hidden_new 4:bw_cell_old 5:bw_cell_new
   * 6:bw_hidden_old 6:bw_hidden_new
   */
  for (int i = 0; i < kWhileCommonInputsLength; ++i) {
    common_vars_.emplace_back(std::make_shared<Var>());
  }
  for (int i = 0; i < kWhileUniqInputsLength; ++i) {
    fw_vars_.emplace_back(std::make_shared<Var>());
    bw_vars_.emplace_back(std::make_shared<Var>());
  }
  for (int i = 0; i < kSmoothVarsLength; ++i) {
    smooth_vars_.emplace_back(std::make_shared<Var>());
  }
  input_ = std::make_shared<Var>();
  input_length_ = std::make_shared<Var>();
}

const BaseRef BiDirectionLstmFusion::DefinePattern() const {
  auto low_const0 = std::make_shared<CondVar>(IsParameterNode);
  auto low_const1 = std::make_shared<CondVar>(IsParameterNode);
  auto high_const0 = std::make_shared<CondVar>(IsParameterNode);
  auto high_const1 = std::make_shared<CondVar>(IsParameterNode);
  auto in_ele_shape = std::make_shared<CondVar>(IsParameterNode);
  auto out_ele_shape = std::make_shared<CondVar>(IsParameterNode);

  // forward
  auto fw_max1 =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Reduce)), input_length_});
  auto fw_max2 = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Maximum)), high_const1, fw_max1});
  auto fw_shape = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Shape)), input_});
  auto fw_stride =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_StridedSlice)), fw_shape});
  auto fw_min =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Minimum)), fw_stride, fw_max2});
  // -> fw_input7
  auto fw_reserve =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TensorListReserve)),
               out_ele_shape, fw_stride});
  auto fw_from_tensor =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TensorListFromTensor)), input_,
               in_ele_shape});
  auto is_fw_while = std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_While));
  auto fw_while = VectorRef({is_fw_while, fw_vars_[0], fw_vars_[1], common_vars_[0], fw_stride, common_vars_[0],
                             fw_reserve, common_vars_[1], common_vars_[1], fw_min, fw_from_tensor, input_length_});
  fw_while.insert(fw_while.end(), fw_vars_.begin() + 2, fw_vars_.end());
  fw_while.emplace_back(common_vars_[1]);
  auto fw_get_item = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TupleGetItem)),
                                fw_while, std::make_shared<Var>()});
  auto fw_stack = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TensorListStack)),
                             fw_get_item, out_ele_shape});

  // backward
  auto bw_reverse_seq = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_ReverseSequence)), input_, input_length_});
  auto bw_max1 =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Reduce)), input_length_});
  auto bw_max2 = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Maximum)), high_const1, bw_max1});
  auto bw_shape =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Shape)), bw_reverse_seq});
  auto bw_stride =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_StridedSlice)), bw_shape});
  auto bw_min =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Minimum)), bw_stride, bw_max2});
  // -> bw_input7
  auto bw_reserve =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TensorListReserve)),
               out_ele_shape, bw_stride});
  auto bw_from_tensor =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TensorListFromTensor)),
               bw_reverse_seq, in_ele_shape});
  auto is_bw_while = std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_While));
  auto bw_while = VectorRef({is_bw_while, bw_vars_[0], bw_vars_[1], common_vars_[0], bw_stride, common_vars_[0],
                             bw_reserve, common_vars_[1], common_vars_[1], bw_min, bw_from_tensor, input_length_});
  bw_while.insert(bw_while.end(), bw_vars_.begin() + 2, bw_vars_.end());
  bw_while.emplace_back(common_vars_[1]);
  auto bw_get_item = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TupleGetItem)),
                                bw_while, std::make_shared<Var>()});
  auto bw_stack = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_TensorListStack)),
                             bw_get_item, out_ele_shape});
  auto bw_reverse1 =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_ReverseSequence)), bw_stack,
               input_length_});

  auto concat = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, schema::PrimitiveType_Concat)), fw_stack, bw_reverse1});
  return concat;
}

const AnfNodePtr BiDirectionLstmFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                const EquivPtr &equiv) const {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(node != nullptr);
  MS_LOG(DEBUG) << "bidirection lstm fusion pass";
  if (CheckIfFuncGraphIsNull(func_graph) != lite::RET_OK || CheckIfAnfNodeIsNull(node) != lite::RET_OK) {
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
    return nullptr;
  }
  auto nodes = func_graph->GetOrderedCnodes();
  for (auto &node : nodes) {
    if (GetCNodeType(node) == schema::PrimitiveType_While) {
      auto a = 1;
    }
  }

  return nullptr;
}

}  // namespace opt
}  // namespace mindspore
