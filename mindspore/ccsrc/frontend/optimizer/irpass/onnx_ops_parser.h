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
#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ONNX_OPS_PARSER_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ONNX_OPS_PARSER_H_

#include <vector>
#include <memory>
#include <algorithm>

#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "ops/conv2d.h"
#include "ops/add.h"
#include "ops/sub.h"
#include "ops/pow.h"
#include "ops/div.h"
#include "ops/mul.h"
#include "ops/mat_mul.h"
#include "ops/batch_matmul.h"
#include "ops/batch_norm.h"
#include "ops/relu.h"
#include "ops/bias_add.h"

namespace mindspore {
namespace opt {
namespace irpass {
class OnnxConvBiasParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimConv2DFusion, {IsNode, IsNode, IsNode})(node);
    AnfVisitor::Match(prim::kPrimMatMulFusion, {IsNode, IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing ConvBias/MatMul Fusion";
    constexpr size_t bias_input_offset = 3;
    auto bias_input = origin_cnode->input(bias_input_offset);
    std::vector<AnfNodePtr> new_biasadd_inputs;
    new_biasadd_inputs.push_back(node);
    new_biasadd_inputs.push_back(bias_input);
    std::vector<AnfNodePtr> new_conv2d_inputs;
    for (size_t i = 0; i < bias_input_offset; i++) {
      new_conv2d_inputs.push_back(origin_cnode->input(i));
    }
    origin_cnode->set_inputs(new_conv2d_inputs);

    auto new_prim = std::make_shared<ops::BiasAdd>();
    new_prim->GetPrim()->set_attr("is_load", MakeValue(true));
    auto new_biasadd_node = node->func_graph()->NewCNode(new_prim->GetPrim(), new_biasadd_inputs);
    auto origin_abstract = origin_cnode->abstract();
    new_biasadd_node->set_abstract(origin_abstract);
    return new_biasadd_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxConvParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimConv2DFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Conv";
    auto origin_prim = GetValueNode<PrimitivePtr>(origin_cnode->input(0));

    auto new_prim = std::make_shared<ops::Conv2D>();
    // out channel
    auto origin_out_channel = GetValue<int64_t>(origin_prim->GetAttr("out_channel"));
    new_prim->set_out_channel(origin_out_channel);
    // format
    new_prim->set_format(mindspore::Format::NCHW);
    // group
    auto origin_group = GetValue<int64_t>(origin_prim->GetAttr("group"));
    new_prim->set_group(origin_group);
    // kernel size
    auto origin_kernel_size = GetValue<std::vector<int64_t>>(origin_prim->GetAttr("kernel_size"));
    new_prim->set_kernel_size(origin_kernel_size);
    // stride
    auto origin_stride = GetValue<std::vector<int64_t>>(origin_prim->GetAttr("stride"));
    origin_stride.insert(origin_stride.begin(), 1);
    origin_stride.insert(origin_stride.begin(), 1);
    new_prim->set_stride(origin_stride);
    // dilation
    auto origin_dilation = GetValue<std::vector<int64_t>>(origin_prim->GetAttr("dilation"));
    origin_dilation.insert(origin_dilation.begin(), 1);
    origin_dilation.insert(origin_dilation.begin(), 1);
    new_prim->set_dilation(origin_dilation);

    new_prim->set_pad({0, 0, 0, 0});

    // pad_mode
    auto origin_pad_mode = GetValue<int64_t>(origin_prim->GetAttr("pad_mode"));
    new_prim->set_pad_mode(PadMode(origin_pad_mode));
    // pad
    auto origin_pad = GetValue<std::vector<int64_t>>(origin_prim->GetAttr("pad_list"));
    new_prim->set_pad(origin_pad);
    new_prim->GetPrim()->set_attr("pad_list", MakeValue(origin_pad));
    new_prim->GetPrim()->set_attr("is_load", MakeValue(true));
    // mode
    new_prim->set_mode(1);

    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    auto new_node = node->func_graph()->NewCNode(new_prim->GetPrim(), new_inputs);
    // new_node->set_inputs(origin_inputs);

    auto origin_abstract = origin_cnode->abstract();
    new_node->set_abstract(origin_abstract);

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxAddParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimAddFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Add Fusion";

    auto new_prim = std::make_shared<ops::Add>();

    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    new_prim->GetPrim()->set_attr("is_load", MakeValue(true));
    auto new_node = node->func_graph()->NewCNode(new_prim->GetPrim(), new_inputs);
    // new_node->set_inputs(origin_inputs);

    auto origin_abstract = origin_cnode->abstract();
    new_node->set_abstract(origin_abstract);

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxBNParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimFusedBatchNorm, {IsNode, IsNode, IsNode, IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing BN Fusion";
    auto origin_prim = GetValueNode<PrimitivePtr>(origin_cnode->input(0));
    // new bn
    auto new_prim = std::make_shared<ops::BatchNorm>();
    new_prim->GetPrim()->set_attr("is_training", MakeValue(false));
    // momentum
    auto origin_momentum = GetValue<float>(origin_prim->GetAttr("momentum"));
    new_prim->set_momentum(origin_momentum);
    // epsilon
    auto origin_epsilon = GetValue<float>(origin_prim->GetAttr("epsilon"));
    new_prim->set_epsilon(origin_epsilon);
    // set new bn inputs
    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    new_prim->GetPrim()->set_attr("is_load", MakeValue(true));
    // set new bn abstract origin 1 -> 5
    auto new_bn_node = node->func_graph()->NewCNode(new_prim->GetPrim(), new_inputs);
    auto origin_abstract = origin_cnode->abstract();
    std::vector<AbstractBasePtr> abstract_list;
    constexpr size_t new_abstract_size = 5;
    for (size_t i = 0; i < new_abstract_size; i++) {
      abstract_list.push_back(origin_abstract);
    }
    new_bn_node->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));

    // new TupleGetItem
    int64_t index = 0;
    auto index_value_node = NewValueNode(index);
    auto index_node_abstract = std::make_shared<abstract::AbstractScalar>(index);
    index_value_node->set_abstract(index_node_abstract);

    auto new_tuple_get_cnode =
      node->func_graph()->NewCNode({NewValueNode(prim::kPrimTupleGetItem), new_bn_node, index_value_node});
    new_tuple_get_cnode->set_abstract(origin_abstract);
    return new_tuple_get_cnode;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxActivationParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimActivation, {IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing ReLU Fusion";
    auto origin_prim = GetValueNode<PrimitivePtr>(origin_cnode->input(0));
    auto activation_type = GetValue<int64_t>(origin_prim->GetAttr("activation_type"));

    PrimitivePtr new_prim = nullptr;
    constexpr int64_t sigmoid_active_type = 2;
    if (activation_type == sigmoid_active_type) {
      new_prim = std::make_shared<Primitive>("Sigmoid");
    } else {
      new_prim = std::make_shared<Primitive>("ReLU");
    }

    new_prim->set_attr("is_load", MakeValue(true));
    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    auto new_relu_node = node->func_graph()->NewCNode(new_prim, new_inputs);
    new_relu_node->set_abstract(node->abstract());
    return new_relu_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxConcatParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimConcat, {IsNode, IsNode})(node);
    AnfVisitor::Match(prim::kPrimConcat, {IsNode, IsNode, IsNode})(node);
    AnfVisitor::Match(prim::kPrimConcat, {IsNode, IsNode, IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    auto origin_prim = GetValueNode<PrimitivePtr>(origin_cnode->input(0));
    auto axis_value = origin_prim->GetAttr("axis");

    MS_LOG(WARNING) << "Parsing Concat Fusion";
    std::vector<AnfNodePtr> concat_nodes;
    std::vector<AbstractBasePtr> node_abstract_list;
    for (size_t i = 1; i < origin_cnode->inputs().size(); i++) {
      concat_nodes.push_back(origin_cnode->input(i));
      node_abstract_list.push_back(origin_cnode->input(i)->abstract());
    }
    auto new_make_tuple_cnode = node->func_graph()->NewCNode(prim::kPrimMakeTuple, concat_nodes);
    auto new_abstract = std::make_shared<abstract::AbstractTuple>(node_abstract_list);
    new_make_tuple_cnode->set_abstract(new_abstract);
    std::vector<AnfNodePtr> new_concat_input;

    auto input_nums = static_cast<int64_t>(concat_nodes.size());
    auto input_nums_value = MakeValue(input_nums);

    origin_prim->set_attr("inputNums", input_nums_value);
    new_concat_input.push_back(new_make_tuple_cnode);
    origin_prim->set_attr("is_load", MakeValue(true));

    auto new_concat_node = node->func_graph()->NewCNode(origin_prim, new_concat_input);
    new_concat_node->set_abstract(node->abstract());
    return new_concat_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxSliceParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimStridedSlice, {IsNode, IsNode, IsNode, IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Slice Fusion";
    auto new_prim = std::make_shared<Primitive>(prim::kPrimStridedSliceV2->name());
    new_prim->set_attr("is_load", MakeValue(true));
    constexpr size_t index2 = 2;
    constexpr size_t index3 = 3;
    constexpr size_t index4 = 4;
    constexpr size_t index5 = 5;
    auto new_node = node->func_graph()->NewCNode(
      new_prim, {origin_cnode->input(1), origin_cnode->input(index2), origin_cnode->input(index3),
                 origin_cnode->input(index4), origin_cnode->input(index5)});
    new_node->set_abstract(node->abstract());
    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxCastParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimCast, {IsNode, IsNode})(node);

    auto origin_cnode = node->cast<CNodePtr>();
    auto type_value_anode = origin_cnode->input(2);
    auto type_value_vnode = type_value_anode->cast<ValueNodePtr>();
    auto type_value_ptr = type_value_vnode->value();
    auto type_type = type_value_ptr->type();
    if (type_type == nullptr) {
      return nullptr;
    }
    auto type_type_id = type_type->type_id();
    MS_LOG(WARNING) << "Cast type id " << type_type_id;

    if (!(is_match_) || node->func_graph() == nullptr) {
      return nullptr;
    }

    MS_LOG(WARNING) << "Parsing Cast Fusion";
    auto origin_prim = GetValueNode<PrimitivePtr>(origin_cnode->input(0));
    auto type_value = GetValue<int32_t>(type_value_vnode->value());
    auto dst_type = TypeIdToType(TypeId(static_cast<int64_t>(type_value)));
    auto new_value_node = NewValueNode(MakeValue(dst_type));
    new_value_node->set_abstract(dst_type->ToAbstract());

    origin_prim->set_attr("DstT", MakeValue(dst_type));

    std::vector<AnfNodePtr> cast_inputs;
    cast_inputs.push_back(origin_cnode->input(1));
    cast_inputs.push_back(new_value_node);

    origin_prim->set_attr("is_load", MakeValue(true));
    auto new_cast_node = node->func_graph()->NewCNode(origin_prim, cast_inputs);
    new_cast_node->set_abstract(node->abstract());

    return new_cast_node;
  }

  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxRangeParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimRange, {IsNode, IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Range Fusion";
    auto new_prim = std::make_shared<Primitive>("RangeV2");

    // insert cast int32 to every input
    auto new_type = TypeIdToType(TypeId::kNumberTypeInt32);
    std::vector<AnfNodePtr> range_inputs;
    for (size_t i = 1; i < origin_cnode->inputs().size(); i++) {
      std::vector<AnfNodePtr> cast_inputs;
      cast_inputs.push_back(origin_cnode->input(i));
      auto new_cast_type_node = NewValueNode(MakeValue(new_type));
      new_cast_type_node->set_abstract(new_type->ToAbstract());
      cast_inputs.push_back(new_cast_type_node);

      auto new_cast_prim = std::make_shared<Primitive>("Cast");
      new_cast_prim->set_attr("is_load", MakeValue(true));

      auto new_cast = node->func_graph()->NewCNode(new_cast_prim, cast_inputs);
      new_cast->set_abstract(origin_cnode->input(i)->abstract());
      range_inputs.push_back(new_cast);
    }

    new_prim->set_attr("is_load", MakeValue(true));

    auto new_range_node = node->func_graph()->NewCNode(new_prim, range_inputs);
    new_range_node->set_abstract(node->abstract());

    auto dst_type = TypeIdToType(TypeId::kNumberTypeInt32);
    auto new_value_node = NewValueNode(MakeValue(dst_type));
    new_value_node->set_abstract(dst_type->ToAbstract());

    std::vector<AnfNodePtr> new_cast_inputs;
    new_cast_inputs.push_back(new_range_node);
    new_cast_inputs.push_back(new_value_node);
    auto cast_after_range_prim = std::make_shared<Primitive>("Cast");
    cast_after_range_prim->set_attr("is_load", MakeValue(true));
    auto new_cast_node = node->func_graph()->NewCNode(cast_after_range_prim, new_cast_inputs);
    new_cast_node->set_abstract(node->abstract());

    return new_cast_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxBroadcastToParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimBroadcastTo, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing BroadcastTo Fusion";
    auto new_prim = std::make_shared<Primitive>("Expand");
    new_prim->set_attr("is_load", MakeValue(true));
    auto value_node = NewValueNode(MakeValue(new_prim));
    origin_cnode->set_input(0, value_node);
    return node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

// {ConstantOfShape (input: shape) {value, dst_type}} --> {{FillV2 (input: shape) {value}} -> Cast(%, dst_type)}
class OnnxConstantOfShapeParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimConstantOfShape, {IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing ConstantofShape Fusion";
    auto prim_node = origin_cnode->input(0);
    auto origin_prim = GetValueNode<PrimitivePtr>(prim_node);
    auto value_value = origin_prim->GetAttr("value");
    auto value_vector = GetValue<std::vector<float>>(value_value);
    auto value = value_vector[0];
    auto new_fill_value_input = NewValueNode(MakeValue(value));
    auto value_input_abstract = std::make_shared<abstract::AbstractScalar>(value);
    new_fill_value_input->set_abstract(value_input_abstract);
    std::vector<AnfNodePtr> new_fill_inputs;
    new_fill_inputs.push_back(origin_cnode->input(1));
    new_fill_inputs.push_back(new_fill_value_input);

    auto dst_type_value = origin_prim->GetAttr("data_type");
    auto dst_type = GetValue<int64_t>(dst_type_value);
    auto dst_type_id = TypeId(dst_type);
    auto dst_type_ptr = TypeIdToType(dst_type_id);

    auto fill_prim = std::make_shared<Primitive>("FillV1");
    fill_prim->set_attr("is_load", MakeValue(true));
    auto new_fill_node = node->func_graph()->NewCNode(fill_prim, new_fill_inputs);
    new_fill_node->set_abstract(node->abstract());

    auto type_node = NewValueNode(dst_type_ptr);
    type_node->set_abstract(dst_type_ptr->ToAbstract());

    auto new_cast = std::make_shared<Primitive>("Cast");
    new_cast->set_attr("is_load", MakeValue(true));
    auto new_cast_node = node->func_graph()->NewCNode(new_cast, {new_fill_node, type_node});
    auto cast_abstract = node->abstract();
    new_cast_node->set_abstract(cast_abstract);

    return new_cast_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxReduceParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimReduceFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Reduce Fusion";
    auto prim_node = origin_cnode->input(0);
    auto origin_prim = GetValueNode<PrimitivePtr>(prim_node);
    auto mode_value = origin_prim->GetAttr("mode");
    auto mode = GetValue<int64_t>(mode_value);

    auto keep_value = origin_prim->GetAttr("keep_dims");

    auto new_prim = std::make_shared<Primitive>("ReduceMeanV1");
    constexpr size_t mode1 = 1;
    constexpr size_t mode2 = 2;
    constexpr size_t mode3 = 3;
    constexpr size_t mode4 = 4;
    constexpr size_t mode5 = 5;
    constexpr size_t mode6 = 6;
    constexpr size_t mode7 = 7;
    switch (mode) {
      case mode1:
        new_prim = std::make_shared<Primitive>("ReduceMaxV1");
        break;
      case mode2:
        new_prim = std::make_shared<Primitive>(prim::kPrimReduceMin->name());
        break;
      case mode3:
        new_prim = std::make_shared<Primitive>("RedudceProd");
        break;
      case mode4:
        new_prim = std::make_shared<Primitive>(prim::kPrimReduceSum->name());
        break;
      case mode5:
        new_prim = std::make_shared<Primitive>("ReduceSumSquare");
        break;
      case mode6:
        new_prim = std::make_shared<Primitive>("ReduceASum");
        break;
      case mode7:
        new_prim = std::make_shared<Primitive>(prim::kPrimReduceAll->name());
        break;
      default:
        new_prim = std::make_shared<Primitive>("ReduceMeanV1");
        break;
    }
    new_prim->set_attr("keep_dims", keep_value);
    new_prim->set_attr("is_load", MakeValue(true));

    constexpr size_t index2 = 2;
    auto input_2 = origin_cnode->input(index2);
    auto value_node = input_2->cast<ValueNodePtr>();
    auto axis_value = value_node->value();
    auto axis = GetValue<std::vector<int32_t>>(axis_value);
    std::vector<int64_t> axis_64;
    for (auto &it : axis) {
      axis_64.push_back(static_cast<int64_t>(it));
    }
    auto new_axis_value = MakeValue(axis_64);
    auto new_abstract = new_axis_value->ToAbstract();
    auto new_axis_node = NewValueNode(new_axis_value);
    new_axis_node->set_abstract(new_abstract);

    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size() - 1; i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    new_inputs.emplace_back(new_axis_node);
    auto new_reduce_node = node->func_graph()->NewCNode(new_prim, new_inputs);
    new_reduce_node->set_abstract(node->abstract());
    return new_reduce_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxSubParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimSubFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Sub Fusion";

    auto new_prim = std::make_shared<ops::Sub>();
    new_prim->GetPrim()->set_attr("is_load", MakeValue(true));

    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    auto new_node = node->func_graph()->NewCNode(new_prim->GetPrim(), new_inputs);
    // new_node->set_inputs(origin_inputs);

    auto origin_abstract = origin_cnode->abstract();
    new_node->set_abstract(origin_abstract);

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxPowParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimPowFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Pow Fusion";

    auto new_prim = std::make_shared<ops::Pow>();
    new_prim->GetPrim()->set_attr("is_load", MakeValue(true));

    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    auto new_node = node->func_graph()->NewCNode(new_prim->GetPrim(), new_inputs);
    // new_node->set_inputs(origin_inputs);

    auto origin_abstract = origin_cnode->abstract();
    new_node->set_abstract(origin_abstract);

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxDivParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimDivFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Div Fusion";

    auto new_prim = std::make_shared<Primitive>("RealDiv");
    new_prim->set_attr("is_load", MakeValue(true));
    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    auto new_node = node->func_graph()->NewCNode(new_prim, new_inputs);
    // new_node->set_inputs(origin_inputs);

    auto origin_abstract = origin_cnode->abstract();
    new_node->set_abstract(origin_abstract);

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxMulParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimMulFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Mul Fusion";

    auto new_prim = std::make_shared<ops::Mul>();
    new_prim->GetPrim()->set_attr("is_load", MakeValue(true));

    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    auto new_node = node->func_graph()->NewCNode(new_prim->GetPrim(), new_inputs);
    // new_node->set_inputs(origin_inputs);

    auto origin_abstract = origin_cnode->abstract();
    new_node->set_abstract(origin_abstract);

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxMatMulParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimMatMulFusion, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing MatMul Fusion";

    auto prim_node = origin_cnode->input(0);
    auto origin_prim = GetValueNode<PrimitivePtr>(prim_node);

    // auto new_prim = std::make_shared<ops::BatchMatmul>();
    PrimitivePtr new_prim = nullptr;
    if (GetValue<bool>(origin_prim->GetAttr("is_batch"))) {
      new_prim = std::make_shared<Primitive>("BatchMatMulV2");
    } else {
      new_prim = std::make_shared<Primitive>("MatMulV2");
    }
    new_prim->set_attr("is_load", MakeValue(true));

    if (origin_prim->HasAttr("transpose_b")) {
      new_prim->set_attr("transpose_b", origin_prim->GetAttr("transpose_b"));
      new_prim->set_attr("transpose_x2", origin_prim->GetAttr("transpose_b"));
    }
    if (origin_prim->HasAttr("transpose_a")) {
      new_prim->set_attr("transpose_a", origin_prim->GetAttr("transpose_a"));
      new_prim->set_attr("transpose_x1", origin_prim->GetAttr("transpose_a"));
    }

    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size(); i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    auto new_node = node->func_graph()->NewCNode(new_prim, new_inputs);
    // new_node->set_inputs(origin_inputs);

    auto origin_abstract = origin_cnode->abstract();
    new_node->set_abstract(origin_abstract);

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxGatherParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimGather, {IsNode, IsNode, IsValueNode<Int32Imm>})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Gather Fusion";
    auto input_2 = origin_cnode->input(3);
    auto value_node = input_2->cast<ValueNodePtr>();
    auto axis_value = value_node->value();
    auto axis = GetValue<int32_t>(axis_value);

    auto axis_64 = static_cast<int64_t>(axis);
    auto new_axis_value = MakeValue(axis_64);
    auto new_axis_abstract = std::make_shared<abstract::AbstractScalar>(new_axis_value);
    auto new_axis_node = NewValueNode(new_axis_value);
    new_axis_node->set_abstract(new_axis_abstract);

    auto new_prim = std::make_shared<Primitive>("GatherV2");
    new_prim->set_attr("is_load", MakeValue(true));
    auto origin_inputs = origin_cnode->inputs();
    std::vector<AnfNodePtr> new_inputs;
    for (size_t i = 1; i < origin_inputs.size() - 1; i++) {
      new_inputs.emplace_back(origin_inputs[i]);
    }
    new_inputs.emplace_back(new_axis_node);

    auto new_gather_node = node->func_graph()->NewCNode(new_prim, new_inputs);
    new_gather_node->set_abstract(node->abstract());
    return new_gather_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxTransposeParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimTranspose, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    MS_LOG(WARNING) << "Parsing Transpose Fusion";
    constexpr size_t index2 = 2;
    auto input_2 = origin_cnode->input(index2);
    auto value_node = input_2->cast<ValueNodePtr>();
    auto perm_value = value_node->value();
    auto type_tuple = perm_value->type();
    auto type_tuple_cast = dyn_cast<Tuple>(type_tuple);
    auto type_id = (*type_tuple_cast)[0]->type_id();
    // auto type_id = perm_value->type()->type_id();
    if (type_id == kNumberTypeInt64) {
      return nullptr;
    }
    auto perm = GetValue<std::vector<int32_t>>(perm_value);
    std::vector<int64_t> perm_64;
    for (auto &it : perm) {
      perm_64.push_back(static_cast<int64_t>(it));
    }
    auto new_perm_value = MakeValue(perm_64);
    auto new_abstract = new_perm_value->ToAbstract();
    auto new_perm_node = NewValueNode(new_perm_value);
    new_perm_node->set_abstract(new_abstract);

    auto new_prim = std::make_shared<Primitive>("TransposeV1");
    new_prim->set_attr("is_load", MakeValue(true));
    std::vector<AnfNodePtr> new_transpose_inputs;
    new_transpose_inputs.push_back(origin_cnode->input(1));
    new_transpose_inputs.push_back(new_perm_node);
    auto new_transpose_node = node->func_graph()->NewCNode(new_prim, new_transpose_inputs);
    new_transpose_node->set_abstract(node->abstract());

    return new_transpose_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxUnsqueezeParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimUnsqueeze, {IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);
    auto axis_value = prim->GetAttr("axis");
    auto type_tuple = axis_value->type();
    auto type_tuple_cast = dyn_cast<Tuple>(type_tuple);
    auto type_id = (*type_tuple_cast)[0]->type_id();
    if (type_id == kNumberTypeInt64) {
      prim->set_attr("is_load", MakeValue(true));
      return nullptr;
    }

    MS_LOG(WARNING) << "Parsing Unsqueeze Fusion";
    auto axis = GetValue<std::vector<int32_t>>(axis_value);
    std::vector<int64_t> axis_64;
    for (auto &it : axis) {
      axis_64.push_back(static_cast<int64_t>(it));
    }
    auto new_axis_value = MakeValue(axis_64);
    prim->set_attr("axis", new_axis_value);
    prim->set_attr("is_load", MakeValue(true));

    auto new_unsqueeze_node = node->func_graph()->NewCNode(prim, {origin_cnode->input(0)});
    new_unsqueeze_node->set_abstract(node->abstract());
    return new_unsqueeze_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxShapeParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimShape, {IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);

    if (prim->HasAttr("dtype")) {
      return nullptr;
    }
    constexpr int64_t dtype = 3;
    prim->set_attr("dtype", MakeValue(dtype));
    prim->set_attr("is_load", MakeValue(true));

    MS_LOG(WARNING) << "Parsing Unsqueeze Fusion";
    auto new_shape_node = node->func_graph()->NewCNode(prim, {origin_cnode->input(1)});
    new_shape_node->set_abstract(node->abstract());
    return new_shape_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxRegularOpSetAttr : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimReshape, {IsNode, IsNode})(node);
    AnfVisitor::Match(prim::kPrimSqueeze, {IsNode})(node);
    AnfVisitor::Match(prim::kPrimClip, {IsNode, IsNode, IsNode})(node);
    AnfVisitor::Match(prim::kPrimGreater, {IsNode, IsNode})(node);

    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);

    if (IsPrimitiveCNode(node, prim::kPrimReshape)) {
      prim->set_attr("allowzero", MakeValue(0));
    }

    prim->set_attr("is_load", MakeValue(true));

    MS_LOG(WARNING) << "Parsing Regular Fusion " << prim->name();
    return nullptr;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxPoolParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimAvgPoolFusion, {IsNode})(node);
    AnfVisitor::Match(prim::kPrimMaxPoolFusion, {IsNode})(node);
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    MS_LOG(WARNING) << "Parsing Pool Fusion";
    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);

    PrimitivePtr new_prim = nullptr;

    MS_LOG(WARNING) << "Analyze pooling type";
    if (IsPrimitiveCNode(node, prim::kPrimAvgPoolFusion)) {
      new_prim = std::make_shared<Primitive>("AvgPoolV2");
      MS_LOG(WARNING) << "AvgPool";
    } else {
      MS_LOG(WARNING) << "MaxPool";
      new_prim = std::make_shared<Primitive>("MaxPoolV3");
    }

    new_prim->set_attr("is_load", MakeValue(true));
    new_prim->set_attr("format", MakeValue("NCHW"));

    MS_LOG(WARNING) << "Analyze kernel_size";
    if (prim->HasAttr("kernel_size")) {
      auto ksize = GetValue<std::vector<int64_t>>(prim->GetAttr("kernel_size"));
      ksize.insert(ksize.begin(), 1);
      ksize.insert(ksize.begin(), 1);
      new_prim->set_attr("kernel_size", MakeValue(ksize));
    }
    if (GetValue<bool>(prim->GetAttr("global"))) {
      new_prim->set_attr("global", MakeValue(true));
      std::vector<int64_t> global_ksize = {1, 1, 1, 1};
      new_prim->set_attr("kernel_size", MakeValue(global_ksize));
    }
    MS_LOG(WARNING) << "Analyze pad_mode";
    constexpr int64_t padding_valid_mode = 2;
    if (prim->HasAttr("pad_mode")) {
      auto pad_mode = GetValue<int64_t>(prim->GetAttr("pad_mode"));
      if (pad_mode == 1) {
        new_prim->set_attr("padding_mode", MakeValue("SAME"));
      } else if (pad_mode == padding_valid_mode) {
        new_prim->set_attr("padding_mode", MakeValue("VALID"));
      } else {
        new_prim->set_attr("padding_mode", MakeValue("CALCULATED"));
      }
    } else {
      new_prim->set_attr("padding_mode", MakeValue("CALCULATED"));
    }
    MS_LOG(WARNING) << "Analyze strides";
    auto strides = GetValue<std::vector<int64_t>>(prim->GetAttr("strides"));
    strides.insert(strides.begin(), 1);
    strides.insert(strides.begin(), 1);
    new_prim->set_attr("strides", MakeValue(strides));
    new_prim->set_attr("pad", prim->GetAttr("pad"));
    AnfNodePtr new_node = nullptr;
    if (prim->HasAttr("is_1d") && GetValue<bool>(prim->GetAttr("is_1d"))) {
      auto unsqueeze_prim = std::make_shared<Primitive>("Unsqueeze");
      auto squeeze_prim = std::make_shared<Primitive>("Squeeze");
      unsqueeze_prim->set_attr("is_load", MakeValue(true));
      squeeze_prim->set_attr("is_load", MakeValue(true));
      constexpr size_t axis_size = 2;
      std::vector<int64_t> axes = {axis_size};
      unsqueeze_prim->set_attr("axis", MakeValue(axes));
      squeeze_prim->set_attr("axis", MakeValue(axes));
      auto unsqueeze_before_pool = node->func_graph()->NewCNode(unsqueeze_prim, {origin_cnode->input(1)});
      unsqueeze_before_pool->set_abstract(node->abstract());
      auto pool_node = node->func_graph()->NewCNode(new_prim, {unsqueeze_before_pool});
      pool_node->set_abstract(node->abstract());
      auto squeeze_node = node->func_graph()->NewCNode(squeeze_prim, {pool_node});
      squeeze_node->set_abstract(node->abstract());
      new_node = squeeze_node;
    } else {
      new_node = node->func_graph()->NewCNode(new_prim, {origin_cnode->input(1)});
      new_node->set_abstract(node->abstract());
    }
    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxResizeParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimResize, {IsNode, IsNode})(node);
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    MS_LOG(WARNING) << "Parsing Resize Fusion";
    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);
    auto new_prim = std::make_shared<Primitive>("ResizeBilinearV2");
    auto method = GetValue<int64_t>(prim->GetAttr("method"));
    if (method == 1) {
      new_prim = std::make_shared<Primitive>("ResizeNearestNeighborV2");
    }
    auto coordinate_transform_mode = GetValue<int64_t>(prim->GetAttr("coordinate_transform_mode"));
    if (coordinate_transform_mode == 1) {
      new_prim->set_attr("align_corners", MakeValue(true));
    }
    constexpr int64_t ctm_hpc = 2;
    if (coordinate_transform_mode == ctm_hpc) {
      new_prim->set_attr("half_pixel_centers", MakeValue(true));
    }
    new_prim->set_attr("is_load", MakeValue(true));

    auto slice_prim = std::make_shared<Primitive>(prim::kPrimStridedSliceV2->name());
    slice_prim->set_attr("is_load", MakeValue(true));
    constexpr size_t begin_size = 2;
    constexpr size_t end_size = 4;
    std::vector<int64_t> begin = {begin_size};
    std::vector<int64_t> end = {end_size};
    std::vector<int64_t> axes = {0};
    std::vector<int64_t> strides = {1};
    auto begin_tensor = std::make_shared<tensor::Tensor>(begin, TypeIdToType(TypeId::kNumberTypeInt64));
    auto end_tensor = std::make_shared<tensor::Tensor>(end, TypeIdToType(TypeId::kNumberTypeInt64));
    auto axes_tensor = std::make_shared<tensor::Tensor>(axes, TypeIdToType(TypeId::kNumberTypeInt64));
    auto strides_tensor = std::make_shared<tensor::Tensor>(strides, TypeIdToType(TypeId::kNumberTypeInt64));

    auto begin_node = NewValueNode(begin_tensor);
    begin_node->set_abstract(begin_tensor->ToAbstract());
    auto end_node = NewValueNode(end_tensor);
    end_node->set_abstract(end_tensor->ToAbstract());
    auto axes_node = NewValueNode(axes_tensor);
    axes_node->set_abstract(axes_tensor->ToAbstract());
    auto strides_node = NewValueNode(strides_tensor);
    strides_node->set_abstract(strides_tensor->ToAbstract());

    constexpr size_t index2 = 2;
    auto slice_node = node->func_graph()->NewCNode(
      slice_prim, {origin_cnode->input(index2), begin_node, end_node, axes_node, strides_node});
    constexpr size_t slice_shp_size = 2;
    ShapeVector slice_shape = {slice_shp_size};
    auto slice_abstract =
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(TypeId::kNumberTypeInt32), slice_shape);
    slice_node->set_abstract(slice_abstract);

    auto new_node = node->func_graph()->NewCNode(new_prim, {origin_cnode->input(1), slice_node});
    new_node->set_abstract(node->abstract());
    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxReturnParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimMakeTuple, {IsNode, IsNode})(node);
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    auto make_tuple = node->cast<CNodePtr>();
    std::vector<abstract::AbstractBasePtr> mktpl_list;
    for (size_t i = 1; i < make_tuple->inputs().size(); i++) {
      mktpl_list.push_back(make_tuple->input(i)->abstract());
    }
    auto mktpl_abstract = std::make_shared<abstract::AbstractTuple>(mktpl_list);
    make_tuple->set_abstract(mktpl_abstract);
    return nullptr;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxPadParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimPadFusion, {IsNode, IsNode})(node);
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    MS_LOG(WARNING) << "Parsing Pad Fusion";
    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);
    auto new_prim = std::make_shared<Primitive>("PadV3");
    new_prim->set_attr("is_load", MakeValue(true));

    auto padding_mode = GetValue<int64_t>(prim->GetAttr("padding_mode"));
    if (padding_mode == 0) {
      new_prim->set_attr("mode", MakeValue("constant"));
    } else if (padding_mode == 1) {
      new_prim->set_attr("mode", MakeValue("reflect"));
    } else {
      MS_LOG(EXCEPTION) << "Only support padding_mode 0 or 1";
    }
    new_prim->set_attr("paddings_contiguous", MakeValue(false));
    constexpr size_t index2 = 2;
    auto new_node = node->func_graph()->NewCNode(new_prim, {origin_cnode->input(1), origin_cnode->input(index2)});
    new_node->set_abstract(node->abstract());
    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxArgMaxParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimArgMaxFusion, {IsNode})(node);
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    MS_LOG(WARNING) << "Parsing Argmax Fusion";
    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);

    auto new_prim = std::make_shared<Primitive>("Argmax");
    new_prim->set_attr("is_load", MakeValue(true));
    new_prim->set_attr("axis", prim->GetAttr("axis"));
    new_prim->set_attr("output_type", MakeValue(TypeIdToType(TypeId::kNumberTypeInt32)));
    auto new_node = node->func_graph()->NewCNode(new_prim, {origin_cnode->input(1)});
    new_node->set_abstract(node->abstract());

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxTileParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimTileFusion, {IsNode, IsNode})(node);
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    MS_LOG(WARNING) << "Parsing Tile Fusion";
    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);

    auto new_prim = std::make_shared<Primitive>("TileV1");
    new_prim->set_attr("is_load", MakeValue(true));
    constexpr size_t index2 = 2;
    auto new_node = node->func_graph()->NewCNode(new_prim, {origin_cnode->input(1), origin_cnode->input(index2)});
    new_node->set_abstract(node->abstract());

    return new_node;
  }
  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};

class OnnxLSTMParse : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimLstm, {IsNode, IsNode, IsNode, IsNode, IsNode, IsNode})(node);
    if (!is_match_ || node->func_graph() == nullptr) {
      return nullptr;
    }
    MS_LOG(WARNING) << "Parsing LSTM";
    auto origin_cnode = node->cast<CNodePtr>();
    auto prim_node = origin_cnode->input(0);
    auto prim = GetValueNode<PrimitivePtr>(prim_node);

    auto new_prim = std::make_shared<Primitive>("CommonLSTM");
    new_prim->set_attr("is_load", MakeValue(true));

    auto num_directions = GetValue<int64_t>(prim->GetAttr("num_directions"));
    constexpr int64_t bi_dir = 2;
    if (num_directions == bi_dir) {
      new_prim->set_attr("direction", MakeValue("bidirectional"));
    } else {
      new_prim->set_attr("direction", MakeValue("forward"));
    }

    if (prim->HasAttr("clip")) {
      new_prim->set_attr("clip", prim->GetAttr("clip"));
    }
    if (prim->HasAttr("hidden_size")) {
      new_prim->set_attr("hidden_size", prim->GetAttr("hidden_size"));
    } else {
      new_prim->set_attr("hidden_size", MakeValue(0));
    }
    constexpr size_t index2 = 2;
    constexpr size_t index3 = 3;
    constexpr size_t index4 = 4;
    constexpr size_t index5 = 5;
    constexpr size_t index6 = 6;
    std::vector<AnfNodePtr> new_inputs = {origin_cnode->input(1), origin_cnode->input(index2),
                                          origin_cnode->input(index3), origin_cnode->input(index4)};
    auto value_sequence = std::make_shared<None>();
    auto value_sequence_node = NewValueNode(value_sequence);
    value_sequence_node->set_abstract(std::make_shared<abstract::AbstractNone>());
    new_inputs.emplace_back(value_sequence_node);
    new_inputs.emplace_back(origin_cnode->input(index5));
    new_inputs.emplace_back(origin_cnode->input(index6));

    auto value_p = std::make_shared<None>();
    auto value_p_node = NewValueNode(value_p);
    value_p_node->set_abstract(std::make_shared<abstract::AbstractNone>());
    new_inputs.emplace_back(value_p_node);

    auto new_node = node->func_graph()->NewCNode(new_prim, new_inputs);
    new_node->set_abstract(node->abstract());

    return new_node;
  }

  void Visit(const AnfNodePtr &node) override { is_match_ = true; }

  void Reset() { is_match_ = false; }

 private:
  bool is_match_{false};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ONNX_OPS_PARSER_H_
