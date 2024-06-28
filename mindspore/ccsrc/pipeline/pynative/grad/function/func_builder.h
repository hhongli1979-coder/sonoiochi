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

#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_FUNC_BUILDER_H_
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_FUNC_BUILDER_H_

#include <utility>
#include <vector>
#include <string>
#include <memory>
#include "utils/hash_map.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "pipeline/pynative/grad/function/func_pass.h"

namespace mindspore::pynative::autograd {
using NodePtr = expander::NodePtr;
using NodePtrList = expander::NodePtrList;
using BpropBuilder = expander::bprop::BpropBuilder;

class FuncBuilder : public BpropBuilder {
 public:
  FuncBuilder(const std::string &name, std::string device_target, const expander::ExpanderInferPtr &infer = nullptr);
  ~FuncBuilder() override = default;
  NodePtr EmitOp(const PrimitivePtr &prim, const NodePtrList &inputs) override;
  NodePtr EmitValue(const ValuePtr &value) override;
  NodePtrList ShapeCalc(const ShapeCalcBaseFunctorPtr &functor, const NodePtrList &inputs) override;
  NodePtrList ShapeCalc(const ShapeCalcBaseFunctorPtr &functor, const NodePtrList &inputs, const std::vector<int64_t> &value_depend) override;
  // Override Stack to flatten tuple input.
  NodePtr Stack(const NodePtr &x, const ValuePtr &axis) override;
  NodePtr Stack(const NodePtrList &x, int64_t axis) override;
  // Override to optimize performance.
  NodePtr Cast(const NodePtr &node, const TypePtr &type) override;
  NodePtr Reshape(const NodePtr &node, const NodePtr &shape) override;
  NodePtr Transpose(const NodePtr &node, const NodePtr &perm) override;
  NodePtr SumExt(const NodePtr &input, const NodePtr &axis, const NodePtr &keep_dims) override;
  NodePtr MatMul(const NodePtr &a, const NodePtr &b, bool transpose_a, bool transpose_b) override;
  NodePtr MatMulExt(const NodePtr &a, const NodePtr &b) override;
  NodePtr Add(const NodePtr &lhs, const NodePtr &rhs) override;
  NodePtr Sub(const NodePtr &lhs, const NodePtr &rhs) override;
  NodePtr Mul(const NodePtr &lhs, const NodePtr &rhs) override;
  NodePtr Div(const NodePtr &lhs, const NodePtr &rhs) override;
  NodePtr Neg(const NodePtr &node) override;
  NodePtr Reciprocal(const NodePtr &node) override;
  NodePtr Square(const NodePtr &node) override;
  NodePtr Pow(const NodePtr &lhs, const NodePtr &rhs) override;
  NodePtr Exp(const NodePtr &node) override;
  NodePtr Softmax(const NodePtr &input, const NodePtr &axis) override;
  NodePtr SoftmaxBackward(const NodePtr &dout, const NodePtr &out, const NodePtr &dim) override;
  NodePtr SiLUGrad(const NodePtr &dout, const NodePtr &x) override;
  NodePtr ConstantPadND(const NodePtr &input, const NodePtr &padding, const NodePtr &value) override;
  NodePtr Concat(const NodePtr &tensors, const NodePtr &axis) override;
  NodePtr LayerNormGradExt(const NodePtr &dy, const NodePtr &x, const NodePtr &normalized_shape, const NodePtr &mean,
                           const NodePtr &variance, const NodePtr &gamma, const NodePtr &beta) override;
  NodePtr FlashAttentionScoreGrad(const NodePtr &query, const NodePtr &key, const NodePtr &value, const NodePtr &dy,
                                  const NodePtr &pse_shift, const NodePtr &drop_mask, const NodePtr &padding_mask,
                                  const NodePtr &atten_mask, const NodePtr &softmax_max, const NodePtr &softmax_sum,
                                  const NodePtr &softmax_in, const NodePtr &attention_in, const NodePtr &prefix,
                                  const NodePtr &actual_seq_qlen, const NodePtr &actual_seq_kvlen,
                                  const NodePtr &head_num, const NodePtr &keep_prob, const NodePtr &scale_value,
                                  const NodePtr &pre_tokens, const NodePtr &next_tokens, const NodePtr &inner_precise,
                                  const NodePtr &input_layout, const NodePtr &sparse_mode) override;
  NodePtr GroupNormGrad(const NodePtr &dy, const NodePtr &x, const NodePtr &mean, const NodePtr &rstd,
                        const NodePtr &gamma_opt, const NodePtr &num_groups, const NodePtr &dx_is_require,
                        const NodePtr &dgamma_is_require, const NodePtr &dbeta_is_require) override;
  NodePtr ConvolutionGrad(const NodePtr &dout, const NodePtr &input, const NodePtr &weight, const NodePtr &bias,
                          const NodePtr &stride, const NodePtr &padding, const NodePtr &dilation,
                          const NodePtr &transposed, const NodePtr &output_padding, const NodePtr &groups,
                          const NodePtr &output_mask) override;

  NodePtr BatchNormGrad(const NodePtrList &inputs, bool is_scale_or_bias_grad) override;
  NodePtr SparseSoftmaxCrossEntropyWithLogits(const NodePtrList &inputs, const expander::DAttr &attrs,
                                              const NodePtr &out, const NodePtr &dout, bool is_graph_mode) override;
  NodePtr Depend(const NodePtr &value, const NodePtr &expr) override;
  NodePtr TupleGetItem(const NodePtr &input, size_t i) override;
  NodePtr TupleGetItem(const NodePtr &input, const NodePtr &index) override;
  NodePtr MakeTuple(const NodePtrList &inputs) override;
  NodePtr MakeList(const NodePtrList &inputs) override;
  NodePtr Conditional(const NodePtr &cond, const BlockFunc &true_case, const BlockFunc &false_case) override;
  NodePtr ScalarEq(const NodePtr &lhs, const NodePtr &rhs, const TypePtr &dst_type) override;
  NodePtr OutZeros(const NodePtr &node) override;
  ValuePtr Ones(const ValuePtr &value);
  ValuePtr Zeros(const ValuePtr &value);
  ValuePtr Add(const ValuePtr &input, const ValuePtr &other);
  void SetInputs(std::string instance_name, const std::vector<NodePtr> *inputs,
                 mindspore::HashMap<std::string, ValuePtr> *attrs_ptr);
  ValuePtr FillZeros(const ValuePtr &value, const abstract::AbstractBasePtr &abs);

 private:
  NodePtrList FlattenNode(const NodePtr &input);
  std::string device_target_;
  bprop_pass::FuncPassForwardPtr pass_forward_;
};
using FuncBuilderPtr = std::shared_ptr<FuncBuilder>;
}  // namespace mindspore::pynative::autograd

#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_FUNC_BUILDER_H_
