/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_FUSE_CONV_BN_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_FUSE_CONV_BN_H_

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>
#include <iomanip>

#include "utils/hash_map.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "ir/func_graph.h"
#include "ir/func_graph_cloner.h"
#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/irpass/inline.h"
#include "frontend/optimizer/optimizer.h"
#include "utils/symbolic.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimBatchNormExt, {prim::kPrimConvolution, input, weight, bias, stride, padding, dilation, transposed,
// output_padding, groups}} {prim::kPrimConvolution, input, new_weight, new_bias, stride, padding, dilation, transposed,
// output_padding, groups}
class FuseConvBN : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    is_match_ = false;

    auto fg = node->func_graph();
    MS_EXCEPTION_IF_NULL(fg);

    // check bn+getitem(bn, 0)
    auto IsBatchNormExtCNode = [](const AnfNodePtr &node) -> bool {
      return IsPrimitiveCNode(node, prim::kPrimBatchNormExt);
    };
    AnfVisitor::Match(prim::kPrimTupleGetItem, {IsBatchNormExtCNode, IsVNode})(node);
    if (!is_match_) {
      MS_LOG(ERROR) << "When fuse Conv+BN+Getitem, GetItem not match, node: " << node->DebugString();
      return nullptr;
    }
    is_match_ = false;
    auto getitem_cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(getitem_cnode);
    MS_LOG(DEBUG) << "getitem_cnode: " << getitem_cnode->DebugString();
    auto getitem_idx_node = getitem_cnode->input(2)->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(getitem_idx_node);
    auto getitem_idx = GetValue<int64_t>(getitem_idx_node->value());
    if (getitem_idx != 0) {
      return nullptr;
    }
    // check conv+bn
    auto IsConvCNode = [](const AnfNodePtr &node) -> bool { return IsPrimitiveNode(node, prim::kPrimConvolution); };
    auto bn_cnode = getitem_cnode->input(1)->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(bn_cnode);

    AnfVisitor::Match(prim::kPrimBatchNormExt,
                      {IsConvCNode, IsNode, IsNode, IsNode, IsNode, IsVNode, IsVNode, IsVNode})(bn_cnode);
    if (!is_match_) {
      MS_LOG(ERROR) << "When fuse Conv+BN+Getitem, BatchNorm not match, bn_cnode: " << bn_cnode->DebugString();
      return nullptr;
    }
    MS_LOG(ERROR) << "bn_cnode: " << bn_cnode->DebugString();
    // get conv bn inputs
    // {prim::kPrimBatchNormExt, {prim:kPrimConvolution, ...}, weight, bias, running_mean,
    // running_var, training, momentum, epsilon}
    auto conv_cnode = bn_cnode->input(1)->cast<CNodePtr>();
    MS_LOG(ERROR) << "conv_cnode: " << conv_cnode->DebugString();
    MS_EXCEPTION_IF_NULL(conv_cnode);

    auto bn_weight = bn_cnode->input(2);
    auto bn_bias = bn_cnode->input(3);
    auto bn_running_mean = bn_cnode->input(4);
    auto bn_running_var = bn_cnode->input(5);
    auto bn_training = bn_cnode->input(6);
    auto bn_momentum = bn_cnode->input(7);
    auto bn_epsilon = bn_cnode->input(8);
    // {prim::kPrimConvolution, input, weight, bias, stride, padding, dilation, transposed,
    // output_padding, groups}
    auto conv_input = conv_cnode->input(1);
    auto conv_weight = conv_cnode->input(2);
    auto conv_bias = conv_cnode->input(3);
    auto conv_stride = conv_cnode->input(4);
    auto conv_padding = conv_cnode->input(5);
    auto conv_dilation = conv_cnode->input(6);
    auto conv_transposed = conv_cnode->input(7);
    auto conv_output_padding = conv_cnode->input(8);
    auto conv_groups = conv_cnode->input(9);
    // check input values
    if (!IsNodeParameter(bn_weight) || !IsNodeParameter(bn_bias) || !IsNodeParameter(bn_running_mean) ||
        !IsNodeParameter(bn_running_var)) {
      MS_LOG(ERROR) << "When fuse Conv BatchNorm, BatchNorm's weight, bias, running_mean or "
                       "running_var should be parameter, but got "
                    << bn_weight->DebugString() << ", " << bn_bias->DebugString() << ", "
                    << bn_running_mean->DebugString() << ", " << bn_running_var->DebugString();
      return nullpr;
    }
    bool is_bias_none = (conv_bias->isa<ValueNode>() && conv_bias->cast<ValueNodePtr>()->value()->isa<None>());
    if (!IsNodeParameter(conv_weight) || (!is_bias_none && !IsNodeParameter(conv_bias))) {
      MS_LOG(ERROR) << "When fuse Conv BatchNorm, Convolution's weight and bias should be parameter, but got "
                    << bn_weight->DebugString() << ", " << bn_bias->DebugString();
      return nullptr;
    }
    bool bn_training_value = GetValue<bool>(bn_training->cast<ValueNodePtr>()->value());
    if (bn_training_value) {
      MS_LOG(ERROR) << "When fuse Conv BatchNorm, BatchNorm's training should be false, but got " << bn_training_value;
      return nullptr;
    }
    if (IsMultiOutputTensors(fg, conv_cnode)) {
      MS_LOG(ERROR) << "When fuse Conv BatchNorm, Conv has multi output nodes";
      return nullptr;
    }
    if (IsMultiOutputTensors(fg, bn_cnode)) {
      MS_LOG(ERROR) << "When fuse Conv BatchNorm, BatchNorm has multi output nodes";
      return nullptr;
    }
    // get kernel num(C_out) from conv_weight
    auto conv_weight_tensor = GetParameterValue(conv_weight)->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(conv_weight_tensor);
    int kernel_nums = conv_weight_tensor->shape()[0];
    MS_LOG(DEBUG) << "kernel_nums: " << kernel_nums;
    if (kernel_nums <= 0) {
      MS_LOG(ERROR) << "kernel_nums <= 0 is not supported, but got: " << kernel_nums
                    << ", conv.weight: " << conv_weight->DebugString();
      return nullptr;
    }
    // get bn_weight, bn_bias, bn_running_mean, bn_running_var, bn_epsilon
    auto bn_weight_tensor = GetParameterValue(bn_weight)->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(bn_weight_tensor);
    float *bn_weight_data = reinterpret_cast<float *>(bn_weight_tensor->data_c());
    MS_LOG(DEBUG) << "bn_weight_tensor->shape(): " << bn_weight_tensor->shape()
                  << ", bn_weight_data[0]: " << bn_weight_data[0];

    auto bn_bias_tensor = GetParameterValue(bn_bias)->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(bn_bias_tensor);
    float *bn_bias_data = reinterpret_cast<float *>(bn_bias_tensor->data_c());
    MS_LOG(DEBUG) << "bn_bias_tensor->shape(): " << bn_bias_tensor->shape()
                  << ", bn_bias_data[0]: " << bn_bias_data[0];

    auto bn_mean_tensor = GetParameterValue(bn_running_mean)->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(bn_mean_tensor);
    float *bn_mean_data = reinterpret_cast<float *>(bn_mean_tensor->data_c());
    MS_LOG(DEBUG) << "bn_mean_tensor->shape(): " << bn_mean_tensor->shape()
                  << ", bn_mean_data[0]: " << bn_mean_data[0];

    auto bn_epilson_vnode = bn_epsilon->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(bn_epilson_vnode);
    float *bn_epilson_data = GetValue<float>(bn_epilson_vnode->value());
    MS_LOG(DEBUG) << "bn_epilson_data: " << bn_epilson_data;

    // get conv_weight, conv_bias
    float *conv_weight_data = reinterpret_cast<float *>(conv_weight_tensor->data_c());
    MS_LOG(DEBUG) << "conv_weight_tensor->shape(): " << conv_weight_data->shape()
                  << ", conv_weight_data[0]: " << conv_weight_data[0];
  }
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
