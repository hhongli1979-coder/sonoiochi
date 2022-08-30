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

#include "tools/converter/decomposer/kronecker_embedding_decomposition.h"
#include "tools/common/node_util.h"
#include "tools/common/tensor_util.h"
#include "tools/converter/decomposer/kp_decomposition.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "include/errorcode.h"
#include "src/common/log_adapter.h"
#include "src/common/log_util.h"
#include "ops/core_ops.h"
#include "ops/kronecker_embedding.h"

namespace mindspore::lite::decomposer {
int KroneckerEmbeddingDecomposition::Decomposition() {
  CHECK_NULL_RETURN(func_graph_);
  auto cnodes = func_graph_->GetOrderedCnodes();
  for (const auto &cnode : cnodes) {
    if (!opt::CheckPrimitiveType(cnode, prim::kPrimGather)) {
      continue;
    }
    auto node_name = cnode->fullname_with_scope();
    MS_LOG(INFO) << "Decomposition gather " << node_name;
    ParameterPtr parameter;
    size_t embedding_index = 1;
    size_t indices_index = 2;
    size_t embedding_shape_size = 2;
    tensor::TensorPtr embedding;
    auto embedding_input = cnode->input(embedding_index);
    quant::GetLiteParameter(embedding_input, &parameter, &embedding);
    if (parameter == nullptr || embedding == nullptr || embedding->data_type() != TypeId::kNumberTypeFloat32 ||
        embedding->shape_c().size() != embedding_shape_size) {
      MS_LOG(INFO) << "This op " << cnode->fullname_with_scope() << " dont support kp decomposition";
      continue;
    }

    auto float_data = reinterpret_cast<float *>(embedding->data().data());
    auto shape = quant::ConvertShapeVectorToInt32(embedding->shape());
    auto kp = KPDecomposition(float_data, embedding->ElementsNum(), shape);
    size_t n = 8;
    std::pair<int, int> pair_m{shape.at(0), 1};
    std::pair<int, int> pair_n{shape.at(1) / n, n};
    auto ret = kp.Decomposition(pair_m, pair_n);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Kp decomposition failed.";
      return ret;
    }

    // UpdateGather
    MS_LOG(INFO) << embedding_input->fullname_with_scope() << " Shape B is " << kp.GetMatShapeB() << " and Shape C is "
                 << kp.GetMatShapeC();

    // Create KroneckerProduct
    auto prim_c = std::make_shared<ops::KroneckerEmbedding>();
    CHECK_NULL_RETURN(prim_c);
    auto prim_ptr = prim_c->GetPrim();
    auto prim_c_value_node = NewValueNode(prim_ptr);
    CHECK_NULL_RETURN(prim_c_value_node);

    auto new_parameter_b = func_graph_->add_parameter();
    CHECK_NULL_RETURN(new_parameter_b);
    new_parameter_b->set_name(embedding_input->fullname_with_scope() + "_B");

    auto tensor_info_b = CreateTensorInfo(kp.GetMatB().data(), kp.GetMatB().size() * sizeof(float),
                                          {kp.GetMatShapeB().at(0), kp.GetMatShapeB().at(1)}, kNumberTypeFloat32);
    CHECK_NULL_RETURN(tensor_info_b);

    ret = InitParameterFromTensorInfo(new_parameter_b, tensor_info_b);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Init parameter from tensor_info.";
      return ret;
    }

    auto new_parameter_c = func_graph_->add_parameter();
    CHECK_NULL_RETURN(new_parameter_c);
    new_parameter_c->set_name(embedding_input->fullname_with_scope() + "_C");

    auto tensor_info_c = CreateTensorInfo(kp.GetMatC().data(), kp.GetMatC().size() * sizeof(float),
                                          {kp.GetMatShapeC().at(0), kp.GetMatShapeC().at(1)}, kNumberTypeFloat32);
    CHECK_NULL_RETURN(tensor_info_c);

    ret = InitParameterFromTensorInfo(new_parameter_c, tensor_info_c);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Init parameter from tensor_info.";
      return ret;
    }

    std::vector<AnfNodePtr> op_inputs = {prim_c_value_node, new_parameter_b, cnode->input(indices_index),
                                         new_parameter_c};
    auto kronecker = func_graph_->NewCNode(op_inputs);
    CHECK_NULL_RETURN(kronecker);
    kronecker->set_fullname_with_scope(embedding_input->fullname_with_scope() + "_kronecker");

    auto manager = Manage(func_graph_);
    CHECK_NULL_RETURN(manager);
    auto bool_ret = manager->Replace(cnode, kronecker);
    if (!bool_ret) {
      MS_LOG(ERROR) << "Replace kronecker node failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite::decomposer