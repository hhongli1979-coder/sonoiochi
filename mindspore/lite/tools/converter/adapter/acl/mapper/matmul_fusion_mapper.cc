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

#include "tools/converter/adapter/acl/mapper/matmul_fusion_mapper.h"
#include <memory>
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "tools/converter/adapter/acl/mapper/tbe_op_def.h"
#include "tools/converter/adapter/acl/common/utils.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quantizer/quant_param_holder.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "ops/batch_matmul.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
namespace {
void TransposeDim2Fp32(const float *in_data, float *out_data, const int *strides, const int *perm,
                       const int *output_shape) {
  const int stride0 = strides[perm[0]];
  const int stride1 = strides[perm[1]];
  const int output0 = output_shape[0];
  const int output1 = output_shape[1];
  for (int i = 0; i < output0; ++i) {
    int out_stride0_i = i * output1;
    int stride0_i = i * 1 * stride0;
    for (int j = 0; j < output1; ++j) {
      out_data[out_stride0_i + j] = in_data[stride0_i + j * stride1];
    }
  }
}
}  // namespace
STATUS MatMulFusionMapper::Mapper(const CNodePtr &cnode) {
  auto quant_holder = GetCNodeQuantHolder(cnode);
  if (quant_holder->quant_type() != quant::QUANT_NONE) {
    return QuantMapper(cnode);
  }
  auto src_prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  auto transpose_a = src_prim->GetAttr(mindspore::ops::kTransposeA);
  auto transpose_b = src_prim->GetAttr(mindspore::ops::kTransposeB);
  std::vector<int64_t> shape_vector;
  if (acl::GetShapeVectorFromCNode(cnode, &shape_vector) != RET_OK) {
    MS_LOG(ERROR) << "Get shape of cnode failed.";
    return RET_ERROR;
  }

  ops::MatMul mat_mul;
  auto dst_prim = mat_mul.GetPrim();
  if (shape_vector.size() != DIMENSION_2D) {
    ops::BatchMatMul batch_mat_mul;
    dst_prim = batch_mat_mul.GetPrim();
  }
  if (transpose_a != nullptr) {
    dst_prim->AddAttr("transpose_x1", transpose_a);
  }
  if (transpose_b != nullptr) {
    dst_prim->AddAttr("transpose_x2", transpose_b);
  }
  if (MoveAttrMap(cnode, dst_prim) != RET_OK) {
    MS_LOG(ERROR) << "MatMulFusion mapper failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS MatMulFusionMapper::QuantMapper(const CNodePtr &cnode) {
  ValueNodePtr value_node = nullptr;
  PrimitivePtr src_prim = nullptr;
  if (GetValueNodeAndPrimFromCnode(cnode, &value_node, &src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Get shape of cnode failed.";
    return RET_ERROR;
  }
  std::vector<int64_t> shape_vector;
  if (acl::GetShapeVectorFromCNode(cnode, &shape_vector) != RET_OK) {
    MS_LOG(ERROR) << "Get shape of cnode failed.";
    return RET_ERROR;
  }

  ops::MatMul mat_mul;
  auto dst_prim = std::make_shared<acl::BatchMatMulV2>();
  auto transpose_a = src_prim->GetAttr(mindspore::ops::kTransposeA);
  auto transpose_b = src_prim->GetAttr(mindspore::ops::kTransposeB);

  if (transpose_a != nullptr) {
    dst_prim->AddAttr("transpose_x1", transpose_a);
  }
  if (transpose_b != nullptr) {
    dst_prim->AddAttr("transpose_x2", transpose_b);
    if (GetValue<bool>(transpose_b)) {
      // TODO BatchMatMul dont support transpose.
      dst_prim->AddAttr("transpose_x2", MakeValue(false));
      if (cnode->input(kWeightIndex)->isa<CNode>()) {
        MS_LOG(ERROR) << cnode->input(kWeightIndex)->fullname_with_scope() << " is Cnode.";
        return RET_ERROR;
      } else {
        ParameterPtr param_node;
        tensor::TensorPtr tensor_info;
        quant::GetParameterAndTensor(cnode->input(kWeightIndex), &param_node, &tensor_info);
        if (tensor_info->shape_c().size() != DIMENSION_2D) {
          MS_LOG(ERROR) << cnode->fullname_with_scope() << " shape is " << tensor_info->shape_c()
                        << " is large than 2.";
          return RET_ERROR;
        }

        if (tensor_info->data_type_c() != kNumberTypeFloat32) {
          MS_LOG(ERROR) << cnode->fullname_with_scope() << " data type is " << tensor_info->data_type_c();
          return RET_ERROR;
        }

        float *out_data = new float[tensor_info->DataSize()];
        CHECK_NULL_RETURN(out_data);

        int strides[2] = {tensor_info->shape_c()[1], 1};
        int perm[2] = {1, 0};

        auto transfer_shape = {tensor_info->shape_c()[1], tensor_info->shape_c()[0]};
        tensor_info->set_shape(transfer_shape);
        auto abstract = param_node->abstract();
        abstract->set_shape(std::make_shared<abstract::Shape>(transfer_shape));
        TransposeDim2Fp32(tensor_info->data_c(), out_data, strides, perm, transfer_shape);
        auto mem_ret = memcpy_s(tensor_info->data_c(), tensor_info->Size(), out_data, tensor_info->DataSize());
        delete out_data;
        if (mem_ret != EOK) {
          MS_LOG(ERROR) << cnode->input(kWeightIndex)->fullname_with_scope() << " memcpy failed.";
          return RET_ERROR;
        }
      }
    }
  }
  value_node->set_value(dst_prim);
  return RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNameMatMulFusion, MatMulFusionMapper)
}  // namespace lite
}  // namespace mindspore
