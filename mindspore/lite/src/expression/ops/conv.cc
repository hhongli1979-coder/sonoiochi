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

#include "src/expression/ops/conv.h"
#include <memory>
#include "src/expression/ops/depend.h"
#include "src/expression/ops/transpose.h"
#include "nnacl/conv_parameter.h"
#include "src/expression/import.h"

namespace mindspore {
namespace lite {
ConvM::ConvM(const ConvConfig &cfg) : Node() {
  auto op_param = malloc(sizeof(ConvParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ConvParameter";
    return;
  }
  SetOpParam(op_param);
  ConvParameter *conv_param = reinterpret_cast<ConvParameter *>(OpParam());
  conv_param->input_channel_ = cfg.in_channel_;
  conv_param->output_channel_ = cfg.out_channel_;
  conv_param->kernel_h_ = cfg.kernel_size_[0];
  conv_param->kernel_w_ = cfg.kernel_size_[1];
  conv_param->stride_h_ = cfg.stride_[0];
  conv_param->stride_w_ = cfg.stride_[1];
  conv_param->pad_mode_ = cfg.pad_mode_;
  conv_param->pad_u_ = cfg.padding_[0];
  conv_param->pad_d_ = cfg.padding_[1];
  conv_param->pad_l_ = cfg.padding_[2];
  conv_param->pad_r_ = cfg.padding_[3];
  conv_param->dilation_h_ = cfg.dilation_[0];
  conv_param->dilation_w_ = cfg.dilation_[1];
  conv_param->group_ = cfg.group_;
  conv_param->out_format_ = NHWC;
  conv_param->act_type_ = ActType_No;
  Init();
  Param::Mode mode = Param::String2Enum(cfg.weight_init_);
  auto weight_data = input(1)->node()->data();
  weight_data->Fill(mode);
  SetLearn();
}

void ConvM::CreateWeight() {
  ConvParameter *conv_param = reinterpret_cast<ConvParameter *>(OpParam());
  std::vector<int> dims = {conv_param->output_channel_, conv_param->kernel_h_, conv_param->kernel_w_,
                           conv_param->input_channel_};
  Node::CreateWeights(1, dims, kNumberTypeFloat32, KHWC, "weights");
}

void ConvM::SetLearn() { 
  AddLearn(input(1)->node()); 
}

std::vector<EXPR *> ConvM::Grad(EXPR *yt) {
  // Generate Input Grad
  EXPR *in = yt;
  if (yt->format() != NHWC) {
    in = TransposeM::TransposeCHW2HWC(yt);
    PushOp(in->node());
  }
  in->node()->set_name(name() + in->node()->name());
  auto inGrad = new ConvInputGradM(*this);
  PushOp(inGrad);
  auto ig = (*inGrad)({in, input(1), inGrad->input(2)});
  // Execution Control Flow !
  auto depend = NN::Depend();
  PushOp(depend);
  depend->set_name(name() + depend->name());
  auto de = (*depend)({inGrad->expr()});
  // Generate Filter Grad
  auto filterGrad = new ConvFilterGradM(*this);
  PushOp(filterGrad);
  auto fg = (*filterGrad)({in, input(0), filterGrad->input(2), de[0]});
  std::vector<EXPR *> res = {ig[0], fg[0]};
  return res;
}

std::unique_ptr<schema::CNodeT> ConvM::CreateCNode(std::vector<uint32_t> inputIndex,
                                                   std::vector<uint32_t> outputIndex) {
  auto conv_param = reinterpret_cast<const ConvParameter *>(OpParam());
  auto convNode = CNode(inputIndex, outputIndex);
  auto prim = new schema::Conv2DFusionT;
  prim->activation_type = static_cast<schema::ActivationType>(conv_param->act_type_);
  prim->format = static_cast<schema::Format>(conv_param->out_format_);
  prim->stride = {conv_param->stride_h_, conv_param->stride_w_};
  prim->kernel_size = {conv_param->kernel_h_, conv_param->kernel_w_};
  prim->dilation = {conv_param->dilation_h_, conv_param->dilation_w_};
  prim->out_channel = conv_param->output_channel_;
  prim->in_channel = conv_param->input_channel_;
  prim->group = conv_param->group_;
  prim->pad_mode = static_cast<schema::PadMode>(conv_param->pad_mode_);
  prim->pad_list = {conv_param->pad_u_, conv_param->pad_d_, conv_param->pad_l_, conv_param->pad_r_};
  convNode->primitive->value.value = prim;
  return convNode;
}



ConvInputGradM::ConvInputGradM(ConvM &conv_node) : Node(){
  CloneOpParam<ConvParameter>(conv_node.OpParam());
  set_primitive(schema::PrimitiveType_Conv2DBackpropInputFusion);
  set_name(conv_node.name() + "/conv2DBackpropInput");
  expr()->SetSize(3);
  auto x = conv_node.input(0);
  CreateConstTensor(2, {static_cast<int32_t>(x->dims().size())}, kNumberTypeInt32, KHWC, "shape", x->dims().data());
}




std::unique_ptr<schema::CNodeT> ConvInputGradM::CreateCNode(std::vector<uint32_t> inputIndex,
                                                   std::vector<uint32_t> outputIndex) {
  auto conv_param = reinterpret_cast<const ConvParameter *>(OpParam());
  auto convNode = CNode(inputIndex, outputIndex);
  auto prim = new schema::Conv2DBackpropInputFusionT;
  prim->activation_type = static_cast<schema::ActivationType>(conv_param->act_type_);
  prim->format = static_cast<schema::Format>(conv_param->out_format_);
  prim->stride = {conv_param->stride_h_, conv_param->stride_w_};
  prim->kernel_size = {conv_param->kernel_h_, conv_param->kernel_w_};
  prim->dilation = {conv_param->dilation_h_, conv_param->dilation_w_};
  prim->out_channel = conv_param->output_channel_;
  prim->in_channel = conv_param->input_channel_;
  prim->group = conv_param->group_;
  prim->pad_mode = static_cast<schema::PadMode>(conv_param->pad_mode_);
  prim->pad_list = {conv_param->pad_u_, conv_param->pad_d_, conv_param->pad_l_, conv_param->pad_r_};
  convNode->primitive->value.value = prim;
  return convNode;
}


ConvFilterGradM::ConvFilterGradM(ConvM &conv_node) :Node() {
  CloneOpParam<ConvParameter>(conv_node.OpParam());
  set_primitive(schema::PrimitiveType_Conv2DBackpropFilterFusion);
  set_name(conv_node.name() + "/conv2DBackpropFilter");
  expr()->SetSize(4);
  auto w = conv_node.input(1);
  CreateConstTensor(2, {static_cast<int32_t>(w->dims().size())}, kNumberTypeInt32, KHWC, "shape", w->dims().data());
}

std::unique_ptr<schema::CNodeT> ConvFilterGradM::CreateCNode(std::vector<uint32_t> inputIndex,
                                                   std::vector<uint32_t> outputIndex) {
  auto conv_param = reinterpret_cast<const ConvParameter *>(OpParam());
  auto convNode = CNode(inputIndex, outputIndex);
  auto prim = new schema::Conv2DBackpropFilterFusionT;
  prim->activation_type = static_cast<schema::ActivationType>(conv_param->act_type_);
  prim->format = static_cast<schema::Format>(conv_param->out_format_);
  prim->stride = {conv_param->stride_h_, conv_param->stride_w_};
  prim->kernel_size = {conv_param->kernel_h_, conv_param->kernel_w_};
  prim->dilation = {conv_param->dilation_h_, conv_param->dilation_w_};
  prim->out_channel = conv_param->output_channel_;
  prim->in_channel = conv_param->input_channel_;
  prim->group = conv_param->group_;
  prim->pad_mode = static_cast<schema::PadMode>(conv_param->pad_mode_);
  prim->pad_list = {conv_param->pad_u_, conv_param->pad_d_, conv_param->pad_l_, conv_param->pad_r_};
  convNode->primitive->value.value = prim;
  return convNode;
}



static ImportReg reg(schema::PrimitiveType_Conv2DFusion, ReturnNode<ConvM>);

namespace NN {
Node *Conv2D(const ConvConfig &cfg) {
  auto c = new ConvM(cfg);
  return c;
}
}  // namespace NN

}  // namespace lite
}  // namespace mindspore
