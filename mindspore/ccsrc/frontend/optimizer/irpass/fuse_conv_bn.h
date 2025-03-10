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
    MS_LOG(DEBUG) << "enter FuseConvBN.";
    is_match_ = false;

    auto fg = node->func_graph();
    MS_EXCEPTION_IF_NULL(fg);

    // check bn+getitem(bn, 0)
    auto IsBatchNormExtCNode = [](const AnfNodePtr &node) -> bool {
      return IsPrimitiveCNode(node, prim::kPrimBatchNormExt);
    };
    AnfVisitor::Match(prim::kPrimTupleGetItem, {IsBatchNormExtCNode, IsVNode})(node);
    if (!is_match_) {
      MS_LOG(INFO) << "When fuse Conv+BN+Getitem, GetItem not match, node: " << node->DebugString();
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
    auto IsConvCNode = [](const AnfNodePtr &node) -> bool { return IsPrimitiveCNode(node, prim::kPrimConvolution); };
    auto bn_cnode = getitem_cnode->input(1)->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(bn_cnode);

    AnfVisitor::Match(prim::kPrimBatchNormExt,
                      {IsConvCNode, IsNode, IsNode, IsNode, IsNode, IsVNode, IsVNode, IsVNode})(bn_cnode);
    if (!is_match_) {
      MS_LOG(INFO) << "When fuse Conv+BN+Getitem, BatchNorm not match, bn_cnode: " << bn_cnode->DebugString();
      return nullptr;
    }
    MS_LOG(DEBUG) << "bn_cnode: " << bn_cnode->DebugString();
    // get conv bn inputs
    // {prim::kPrimBatchNormExt, {prim:kPrimConvolution, ...}, weight, bias, running_mean,
    // running_var, training, momentum, epsilon}
    auto conv_cnode = bn_cnode->input(1)->cast<CNodePtr>();
    MS_LOG(DEBUG) << "conv_cnode: " << conv_cnode->DebugString();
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
      return nullptr;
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
                    << ", conv_weight: " << conv_weight->DebugString();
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
    MS_LOG(DEBUG) << "bn_bias_tensor->shape(): " << bn_bias_tensor->shape() << ", bn_bias_data[0]: " << bn_bias_data[0];

    auto bn_var_tensor = GetParameterValue(bn_running_var)->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(bn_var_tensor);
    float *bn_var_data = reinterpret_cast<float *>(bn_var_tensor->data_c());
    MS_LOG(DEBUG) << "bn_var_tensor->shape(): " << bn_var_tensor->shape() << ", bn_var_data[0]: " << bn_var_data[0];

    auto bn_mean_tensor = GetParameterValue(bn_running_mean)->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(bn_mean_tensor);
    float *bn_mean_data = reinterpret_cast<float *>(bn_mean_tensor->data_c());
    MS_LOG(DEBUG) << "bn_mean_tensor->shape(): " << bn_mean_tensor->shape() << ", bn_mean_data[0]: " << bn_mean_data[0];

    auto bn_epilson_vnode = bn_epsilon->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(bn_epilson_vnode);
    float bn_epsilon_data = GetValue<float>(bn_epilson_vnode->value());
    MS_LOG(DEBUG) << "bn_epilson_data: " << bn_epsilon_data;

    // get conv_weight, conv_bias
    float *conv_weight_data = reinterpret_cast<float *>(conv_weight_tensor->data_c());
    MS_LOG(DEBUG) << "conv_weight_tensor->shape(): " << conv_weight_tensor->shape()
                  << ", conv_weight_data[0]: " << conv_weight_data[0];
    float *conv_bias_data = nullptr;
    if (!is_bias_none) {
      auto conv_bias_tensor = GetParameterValue(conv_bias)->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(conv_bias_data);
      conv_bias_data = reinterpret_cast<float *>(conv_bias_tensor->data_c());
      MS_LOG(DEBUG) << "conv_bias_tensor->shape(): " << conv_bias_tensor->shape()
                    << ", conv_bias_data[0]: " << conv_bias_data[0];
    }
    // create new_bn_weight, new_bn_bias
    auto new_bn_weight = new (std::nothrow) float[kernel_nums];
    MS_EXCEPTION_IF_NULL(new_bn_weight);

    auto new_bn_bias = new (std::nothrow) float[kernel_nums];
    MS_EXCEPTION_IF_NULL(new_bn_bias);

    // create new_conv_weight_tensor, new_conv_bias_tensor
    auto new_conv_weight_tensor =
      std::make_shared<tensor::Tensor>(conv_weight_tensor->data_type(), conv_weight_tensor->shape());
    MS_EXCEPTION_IF_NULL(new_conv_weight_tensor);
    float *new_conv_weight = reinterpret_cast<float *>(new_conv_weight_tensor->data_c());
    MS_EXCEPTION_IF_NULL(new_conv_weight);

    auto new_conv_bias_tensor = std::make_shared<tensor::Tensor>(bn_bias_tensor->data_type(), bn_bias_tensor->shape());
    MS_EXCEPTION_IF_NULL(new_conv_bias_tensor);
    float *new_conv_bias = reinterpret_cast<float *>(new_conv_bias_tensor->data_c());
    MS_EXCEPTION_IF_NULL(new_conv_bias);

    // cal new_bn_weight = weight / sqrt(var + epsilon)
    CalcNewBNWeight(new_bn_weight, bn_weight_data, bn_var_data, bn_epsilon_data, kernel_nums);
    // cal new_bn_bias = -mean * weight / sqrt(var + epsilon) + bias
    CalcNewBNBias(new_bn_bias, new_bn_weight, bn_bias_data, bn_mean_data, kernel_nums);
    // cal new_conv_weight = orig_conv_weight * new_bn_weight
    auto conv_weight_size = conv_weight_tensor->DataSize();
    MS_LOG(DEBUG) << "conv_weight_size: " << conv_weight_size;
    CalcNewConvWeight(new_conv_weight, conv_weight_data, new_bn_weight, conv_weight_size, kernel_nums);
    // cal new_conv_bias = orig_conv_bias * new_bn_weight + new_bn_bias
    CalcNewConvBias(new_conv_bias, conv_bias_data, new_bn_weight, new_bn_bias, kernel_nums);

    MS_LOG(DEBUG) << "conv_weight_data[2]: " << std::setprecision(10) << conv_weight_data[2];
    MS_LOG(DEBUG) << "bn_epsilon_data: " << std::setprecision(10) << bn_epsilon_data;

    if (kernel_nums > 2) {
      if (!is_bias_none) {
        MS_LOG(DEBUG) << "conv_bias_data[2]: " << std::setprecision(10) << conv_bias_data[2];
      }
      MS_LOG(DEBUG) << "bn_weight_data[2]: " << std::setprecision(10) << bn_weight_data[2]
                    << ", bn_bias_data[2]: " << std::setprecision(10) << bn_bias_data[2];
      MS_LOG(DEBUG) << "bn_var_data[2]: " << std::setprecision(10) << bn_var_data[2]
                    << ", bn_mean_data[2]: " << std::setprecision(10) << bn_mean_data[2];
      MS_LOG(DEBUG) << "new_bn_weight[2]: " << std::setprecision(10) << new_bn_weight[2]
                    << ", new_bn_bias[2]: " << std::setprecision(10) << new_bn_bias[2];
      MS_LOG(DEBUG) << "new_conv_weight[2]: " << std::setprecision(10) << new_conv_weight[2]
                    << ", new_conv_bias[2]: " << std::setprecision(10) << new_conv_bias[2];
    }
    // create new value node
    auto new_conv_weight_node = NewValueNode(new_conv_weight_tensor);
    MS_EXCEPTION_IF_NULL(new_conv_weight_node);
    auto new_conv_bias_node = NewValueNode(new_conv_bias_tensor);
    MS_EXCEPTION_IF_NULL(new_conv_bias_node);

    // Conv +BN -> new Conv
    auto conv_cnode_new =
      fg->NewCNode({NewValueNode(prim::kPrimConvolution), conv_input, new_conv_weight_node, new_conv_bias_node,
                    conv_stride, conv_padding, conv_dilation, conv_transposed, conv_output_padding, conv_groups});
    conv_cnode_new->set_scope(conv_cnode->scope());
    MS_LOG(DEBUG) << ">>> Conv + BN fusion done";

    delete[] new_bn_weight;
    delete[] new_bn_bias;
    return conv_cnode_new;
  }

  void Visit(const AnfNodePtr &) override { is_match_ = true; }

  bool IsNodeParameter(const AnfNodePtr &node) {
    if (node->isa<Parameter>()) {
      return true;
    }
    if (IsPrimitiveCNode(node, prim::kPrimLoad) && node->cast<CNodePtr>()->input(1)->isa<Parameter>()) {
      return true;
    }
    return false;
  }

  ValuePtr GetParameterValue(const AnfNodePtr &node) {
    MS_EXCEPTION_IF_NULL(node);
    AnfNodePtr node_ = nullptr;
    if (IsPrimitiveCNode(node, prim::kPrimLoad)) {
      node_ = node->cast<CNodePtr>()->input(1);
    } else {
      node_ = node;
    }
    if (!node_->isa<Parameter>() || !node_->cast<ParameterPtr>()->has_default()) {
      MS_EXCEPTION(ValueError) << "Node is not a parameter or has no default value: " << node_->DebugString();
    }
    auto pnode_value = node_->cast<ParameterPtr>()->default_param();
    MS_EXCEPTION_IF_NULL(pnode_value);
    return pnode_value;
  }

  bool IsMultiOutputTensors(const FuncGraphPtr &graph, const AnfNodePtr &node) {
    MS_EXCEPTION_IF_NULL(graph);
    MS_EXCEPTION_IF_NULL(node);

    auto manager = graph->manager();
    MS_EXCEPTION_IF_NULL(manager);
    auto iter = manager->node_users().find(node);
    if (iter == manager->node_users().end()) {
      MS_LOG(DEBUG) << "node has no output in manager.";
      return false;
    }
    auto output_info_list = iter->second;
    if (output_info_list.size() != 1) {
      MS_LOG(DEBUG) << "fusion node has multi output nodes.";
      return true;
    }
    return false;
  }

  void CalcNewBNWeight(float *new_bn_weight, const float *bn_weight, const float *bn_var, float bn_epsilon,
                       int kernel_num) {
    // new_bn_weight = weight / sqrt(var + epsilon)
    for (int32_t i = 0; i < kernel_num; i++) {
      float tmp = bn_var[i] + bn_epsilon;
      tmp = pow(tmp, 0.5f);
      if (tmp <= 0.0f) {
        MS_EXCEPTION(ValueError) << "The divisor cannot be 0.";
      }
      new_bn_weight[i] = bn_weight[i] / tmp;
    }
  }

  void CalcNewBNBias(float *new_bn_bias, const float *new_bn_weight, const float *bn_bias, const float *bn_mean,
                     int kernel_num) {
    // new_bn_bias = -mean * weight / sqrt(var + epsilon) + bias
    //             = -mean * new_bn_weight + bias
    for (int32_t i = 0; i < kernel_num; i++) {
      new_bn_bias[i] = -bn_mean[i] * new_bn_weight[i] + bn_bias[i];
    }
  }

  void CalcNewConvWeight(float *new_conv_weight, const float *orig_conv_weight, const float *bn_weight,
                         size_t weight_shape_size, int kernel_num) {
    MS_EXCEPTION_IF_NULL(new_conv_weight);
    MS_EXCEPTION_IF_NULL(orig_conv_weight);
    MS_EXCEPTION_IF_NULL(bn_weight);
    if (kernel_num <= 0) {
      return;
    }
    auto kernel_size = weight_shape_size / static_cast<size_t>(kernel_num);
    for (size_t i = 0; i < static_cast<size_t>(kernel_num); i++) {
      for (size_t j = 0; j < kernel_size; j++) {
        new_conv_weight[i * kernel_size + j] = orig_conv_weight[i * kernel_size + j] * bn_weight[i];
      }
    }
  }

  void CalcNewConvBias(float *new_conv_bias, const float *orig_conv_bias, const float *bn_weight, const float *bn_bias,
                       int kernel_num) {
    MS_EXCEPTION_IF_NULL(new_conv_bias);
    MS_EXCEPTION_IF_NULL(bn_weight);
    if (kernel_num <= 0) {
      return;
    }
    if (orig_conv_bias == nullptr) {
      for (int i = 0; i < kernel_num; i++) {
        new_conv_bias[i] = bn_bias[i];
      }
    } else {
      for (int i = 0; i < kernel_num; i++) {
        new_conv_bias[i] = orig_conv_bias[i] * bn_weight[i] + bn_bias[i];
      }
    }
  }

 private:
  bool is_match_{false};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_FUSE_CONV_BN_H_
