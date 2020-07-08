/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#include <vector>
#include <string>
#include "src/load_anf/load_anf.h"
#include "schema/anf_ir_generated.h"
#include "ir/dtype.h"
#include "ir/primitive_base.h"
#include "src/param_value_lite.h"
#include "operator/ops.h"
#include "pipeline/static_analysis/abstract_base.h"

namespace mindspore {
namespace lite {
PrimitivePtr SetConv2DAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto attrs = cNode->primitive()->value_as_Conv2D();
  PrimitivePtr prim;
  if (attrs->group() > 1) {
    prim = std::make_shared<Primitive>("DepthwiseConv2D");
    prim->set_instance_name("DepthwiseConv2D");
  } else {
    prim = std::make_shared<Primitive>("Conv2D");
    prim->set_instance_name("Conv2D");
  }

  prim->set_attr("group", MakeValue<int>(attrs->group()));
  prim->set_attr("format", MakeValue<int>(attrs->format()));
  prim->set_attr("pad_mode", MakeValue<int>(attrs->padMode()));
  std::vector<int> pad_list = {attrs->padUp(), attrs->padDown(), attrs->padLeft(), attrs->padRight()};
  prim->set_attr("pad_list", MakeValue<std::vector<int>>(pad_list));
  std::vector<int> dilate = {attrs->dilateH(), attrs->dilateW()};
  prim->set_attr("dilation", MakeValue<std::vector<int>>(dilate));
  std::vector<int> kernel_size = {attrs->kernelH(), attrs->kernelW()};
  prim->set_attr("kernel_size", MakeValue<std::vector<int>>(kernel_size));
  std::vector<int> stride = {1, 1, attrs->strideH(), attrs->strideW()};
  prim->set_attr("stride", MakeValue<std::vector<int>>(stride));
  prim->set_attr("out_channel", MakeValue<int>(attrs->channelOut()));
  prim->set_attr("group", MakeValue<int>(attrs->group()));
  return prim;
}

PrimitivePtr SetActivationAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto attrs = cNode->primitive()->value_as_Activation();
  PrimitivePtr prim;
  if (attrs->type() == schema::ActivationType_RELU) {
    prim = std::make_shared<Primitive>("ReLU");
    prim->set_instance_name("ReLU");
  }
  return prim;
}

PrimitivePtr SetPoolingAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto attrs = cNode->primitive()->value_as_Pooling();
  PrimitivePtr prim;
  if (attrs->poolingMode() == schema::PoolMode_MAX_POOLING) {
    prim = std::make_shared<Primitive>("MaxPool");
    prim->set_instance_name("MaxPool");
  } else if (attrs->poolingMode() ==schema::PoolMode_MEAN_POOLING) {
    prim = std::make_shared<Primitive>("MeanPool");
    prim->set_instance_name("MeanPool");
  }

  prim->set_attr("format", MakeValue<int>(attrs->format()));
  prim->set_attr("pad_mode", MakeValue<int>(attrs->padMode()));
  prim->set_attr("ksize", MakeValue<std::vector<int>>(std::vector<int>({1, 1, attrs->windowH(), attrs->windowW()})));
  prim->set_attr("strides",MakeValue<std::vector<int>>(std::vector<int>({1, 1, attrs->strideH(), attrs->strideW()})));
  return prim;
}

PrimitivePtr SetFlattenAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto prim = std::make_shared<Primitive>("Flatten");
  prim->set_instance_name("Flatten");
  return prim;
}

PrimitivePtr SetMatmulAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto attrs = cNode->primitive()->value_as_MatMul();
  auto prim = std::make_shared<Primitive>("Matmul");
  prim->set_instance_name("Matmul");
  prim->set_attr("transpose_a", MakeValue<int>(attrs->transposeA()));
  prim->set_attr("transpose_b", MakeValue<int>(attrs->transposeB()));
  return prim;
}

PrimitivePtr SetMulAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  //  auto attrs = nodedef->attr_as_Mul();
  auto prim = std::make_shared<Primitive>("Mul");
  prim->set_instance_name("Mul");
  return prim;
}

PrimitivePtr SetSigmoidAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto prim = std::make_shared<Primitive>("Sigmoid");
  prim->set_instance_name("Sigmoid");
  return prim;
}

 PrimitivePtr SetReduceAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto prim = std::make_shared<Primitive>("ReduceMean");
  prim->set_instance_name("ReduceMean");
  return prim;
}

// PrimitivePtr SetBatchNormAttr(const schema::CNode *cNode) {
//  MS_EXCEPTION_IF_NULL(cNode);
//  auto attrs = cNode->primitive_as_BatchNorm();
//  auto prim = std::make_shared<Primitive>("BatchNorm");
//  prim->set_attr("is_training", MakeValue<bool>(attrs->is_training()));
//  prim->set_instance_name("BatchNorm");
//  return prim;
//}

PrimitivePtr SetBiasAddAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto prim = std::make_shared<Primitive>("BiasAdd");
  prim->set_instance_name("BiasAdd");
  return prim;
}

PrimitivePtr SetAddAttr(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto prim = std::make_shared<Primitive>("Add");
  prim->set_instance_name("Add");
  return prim;
}

AnfImporter::AnfImporter() {
  anf_graph_ = new FuncGraph();
  vnodeConverters["Conv2D"] = SetConv2DAttr;
  vnodeConverters["Activation"] = SetActivationAttr;
  vnodeConverters["Pooling"] = SetPoolingAttr;
  vnodeConverters["Flatten"] = SetFlattenAttr;
  vnodeConverters["MatMul"] = SetMatmulAttr;
  vnodeConverters["BiasAdd"] = SetBiasAddAttr;
}

AnfImporter::~AnfImporter() = default;

FuncGraph *AnfImporter::LoadFromBuf(const char *buf, size_t size) {
  MS_EXCEPTION_IF_NULL(buf);
  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (!schema::VerifyMetaGraphBuffer(verify)) {
    MS_LOG(EXCEPTION) << "The buffer is invalid and fail to create graph.";
  }
  auto meta_graph = schema::GetMetaGraph(buf);
  return LoadFromMetaGraph(meta_graph);
}

FuncGraph *AnfImporter::LoadFromMetaGraph(const schema::MetaGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  Build(graph);
  //  FbTest(graph_def);
  return anf_graph_;
}

//void MinnieBuildGraph::FbTest(const GraphDef *graph_def) {
//  auto node_def = graph_def->subgraphs()->begin()->nodes()->GetAs<OpDef>(3);
//  PrimitivePtr prim = ConverterOperatorAttr(node_def);
//  if (prim->GetAttr("format")) MS_LOG(INFO) << "find format";
//  if (prim->GetAttr("group")) MS_LOG(INFO) << "find group";
//}

FuncGraph *AnfImporter::Build(const schema::MetaGraph *meta_graph) {
  MS_EXCEPTION_IF_NULL(meta_graph);
  auto cNodes = meta_graph->nodes();
  std::vector<unsigned int> graph_inputs;
  ConverterIndex(meta_graph->inputIndex(), &graph_inputs);
  for (size_t i = 0; i < cNodes->size(); i++) {
    auto cNode = cNodes->GetAs<schema::CNode>(i);
    auto tensor_id = cNode->outputIndex()->data()[0];
    if (GetNode(tensor_id)) {
      continue;
    }

    PrimitivePtr prim = ConverterOperatorAttr(cNode);
    auto value_node = NewValueNode(prim);
    AddNode(tensor_id, value_node);

   std::vector<AnfNodePtr> op_inputs = {value_node};
   std::vector<unsigned int> input_indexes;
   ConverterIndex(cNode->inputIndex(), &input_indexes);
    for (unsigned int input_indexe : input_indexes) {
      auto *input_tensor = meta_graph->allTensors()->GetAs<schema::Tensor>(input_indexe);
      if (input_tensor == nullptr) {
        MS_LOG(ERROR) << i << "th tensorDef in subGraphDef is nullptr";
        return nullptr;
      }
      if (input_tensor->nodeType() == schema::NodeType_ValueNode ||
          std::find(graph_inputs.begin(), graph_inputs.end(), input_indexe) != graph_inputs.end()) {
        auto parameter = anf_graph_->add_parameter();
        ConverterTensor(input_tensor, parameter);
        op_inputs.push_back(parameter);
      } else {
        auto node = GetNode(input_indexe);
        if (!node) {
          MS_LOG(EXCEPTION) << "Can't find input node.";
        }
        // todo: CheckInputNodeType, the first node should be op;
        op_inputs.push_back(node);
      }
   }
    auto cnode = anf_graph_->NewCNode(op_inputs);
    auto node_name = std::string(cNode->name()->c_str());
    cnode->set_fullname_with_scope(node_name);
    AddNode(tensor_id, cnode);
  }
  std::vector<AnfNodePtr> op_inputs;
  auto value_node = NewValueNode(prim::kPrimReturn);
  op_inputs.push_back(value_node);
  auto tensor_id = meta_graph->outputIndex()->data()[0];
  op_inputs.push_back(GetNode(tensor_id));
  auto cnode = anf_graph_->NewCNode(op_inputs);
  cnode->set_fullname_with_scope("return");
  anf_graph_->set_return(cnode);
  return anf_graph_;
}

void AnfImporter::ConverterIndex(const flatbuffers::Vector<unsigned int> *src_index,
                                      std::vector<unsigned int> *dst_index) {
  MS_EXCEPTION_IF_NULL(src_index);
  dst_index->resize(src_index->size());
  std::copy(src_index->begin(), src_index->end(), dst_index->begin());
}

//void MinnieBuildGraph::ConverterNodeType(NodeType src, AnfNodeType &dst) {
//  auto s = EnumNameNodeType(src);
//  if (s == std::string("CNODE")) {
//    dst = CNODE;
//  } else if (s == std::string("ANODE")) {
//    dst = PARAMETER_NODE;
//  } else if (s == std::string("VNODE")) {
//    dst = VALUE_NODE;
//  } else {
//    MS_LOG(EXCEPTION) << "Convert node type error.";
//  }
//}
//
//void MinnieBuildGraph::ConverterFormat(const TensorDef *tensordef, std::string &format) {
//  MS_EXCEPTION_IF_NULL(tensordef);
//  format = tensordef->format();
//}
//
void AnfImporter::ConverterTensor(const schema::Tensor *tensor, ParameterPtr param) {
  MS_EXCEPTION_IF_NULL(tensor);

  ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
  MS_EXCEPTION_IF_NULL(param_value);

  if (tensor->data() != nullptr) {
    auto size = tensor->data()->size();
    char *tensor_data = new char[size]();
    std::memcpy(tensor_data, tensor->data()->data(), size);
    MS_EXCEPTION_IF_NULL(tensor_data);
    param_value->set_tensor_addr(tensor_data);
    param_value->set_tensor_size(size);
  }

  if (tensor->dims() != nullptr) {
    std::vector<int> shape;
    for (size_t i = 0; i < tensor->dims()->size(); ++i) {
      shape.push_back(tensor->dims()->data()[i]);
    }
    auto type_id = static_cast<TypeId>(tensor->dataType());  // todo: check error
    auto abstractBase = std::make_shared<abstract::AbstractBase>();
    abstractBase->set_type(std::make_shared<Type>(type_id));
    abstractBase->set_shape(std::make_shared<abstract::Shape>(shape));
    param->set_abstract(abstractBase);

    param_value->set_tensor_shape(shape);
    param_value->set_tensor_type(type_id);
  }
  param->set_default_param(param_value);
}

PrimitivePtr AnfImporter::ConverterOperatorAttr(const schema::CNode *cNode) {
  std::string opname = schema::EnumNamePrimitiveType(cNode->primitive()->value_type());
  VNodeConverter set_op_attrs_func = vnodeConverters[opname];
  auto prim = set_op_attrs_func(cNode);
  MS_EXCEPTION_IF_NULL(prim);
  return prim;
}

AnfNodePtr AnfImporter::GetNode(int tensor_id) {
  auto n = nodes_.find(tensor_id);
  if (n == nodes_.end()) {
    return nullptr;
  }
  return n->second;
}

void AnfImporter::AddNode(int tensor_id, AnfNodePtr node) { nodes_[tensor_id] = node; }

FuncGraph *LoadAnf(const char *buf, size_t size) {
  AnfImporter anfImporter;
  return anfImporter.LoadFromBuf(buf, size);
}

FuncGraph *LoadAnf(const schema::MetaGraph *graph) {
  AnfImporter anfImporter;
  return anfImporter.LoadFromMetaGraph(graph);
}
}  // namespace lite
}  // namespace mindspore
