/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "minnie_build_graph.h"
#include "mindspore/lite/schema/inner/ms_generated.h"
#include "ir/dtype.h"
#include "ir/primitive_base.h"
#include "mindspore/lite/src/param_value_lite.h"
#include "operator/ops.h"

namespace mindspore {
namespace lite {
PrimitivePtr SetConv2DAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto attrs = nodedef->attr_as_Conv2D();
  PrimitivePtr prim;
  if (attrs->group() > 1) {
    prim = std::make_shared<Primitive>("DepthwiseConv2D");
    prim->set_instance_name("DepthwiseConv2D");
  } else {
    prim = std::make_shared<Primitive>("Conv2D");
    prim->set_instance_name("Conv2D");
  }

  prim->set_attr("group", MakeValue<int>(attrs->group()));
  if (attrs->format() == 0) {
    prim->set_attr("format", MakeValue<std::string>("NCHW"));
  } else if (attrs->format() == 1) {
    prim->set_attr("format", MakeValue<std::string>("NHWC"));
  }
  if (attrs->padMode() == PadMode::PadMode_NOTSET) {
    prim->set_attr("pad_mode", MakeValue<std::string>("pad_notset"));
  } else if (attrs->padMode() == PadMode::PadMode_SAME) {
    prim->set_attr("pad_mode", MakeValue<std::string>("pad_same"));
  } else if (attrs->padMode() == PadMode::PadMode_VALID) {
    prim->set_attr("pad_mode", MakeValue<std::string>("pad_valid"));
  }

  std::vector<int> pad_list = {attrs->padUp(), attrs->padDown(), attrs->padLeft(),  attrs->padRight()};
  prim->set_attr("pad_list", MakeValue<std::vector<int>>(pad_list));
  std::vector<int> dilate = {attrs->dilateH(), attrs->kernelW()};
  prim->set_attr("dilation", MakeValue<std::vector<int>>(dilate));
  std::vector<int> kernel_size = {attrs->kernelH(), attrs->kernelW()};
  prim->set_attr("kernel_size", MakeValue<std::vector<int>>(kernel_size));
  std::vector<int> stride = {1, 1, attrs->strideH(), attrs->strideW()};
  prim->set_attr("stride", MakeValue<std::vector<int>>(stride));
  prim->set_attr("out_channel",MakeValue<int>(attrs->channelOut()));
  prim->set_attr("group", MakeValue<int>(attrs->group()));
  return prim;
}

PrimitivePtr SetActivationAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto attrs = nodedef->attr_as_Activation();
  PrimitivePtr prim;
  if (attrs->type() == ActivationType_RELU) {
    prim = std::make_shared<Primitive>("ReLU");
    prim->set_instance_name("ReLU");
  }
  return prim;
}

PrimitivePtr SetPoolingAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto attrs = nodedef->attr_as_Pooling();
  PrimitivePtr prim;
  if (attrs->poolingMode() == PoolMode_MAX_POOLING) {
    prim = std::make_shared<Primitive>("MaxPool");
    prim->set_instance_name("MaxPool");
  } else if (attrs->poolingMode() == PoolMode_MEAN_POOLING) {
    prim = std::make_shared<Primitive>("MeanPool");
    prim->set_instance_name("MeanPool");
  }

  prim->set_lite_attr("format", new Format(attrs->format()));
  prim->set_lite_attr("pad_mode", new PadMode(attrs->padMode()));
  prim->set_lite_attr("ksize", new std::vector<int>({1, 1, attrs->windowH(), attrs->windowW()}));
  prim->set_lite_attr("strides", new std::vector<int>({1, 1, attrs->strideH(), attrs->strideW()}));
  return prim;
}

PrimitivePtr SetFlattenAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto prim = std::make_shared<Primitive>("Flatten");
  prim->set_instance_name("Flatten");
  return prim;
}

PrimitivePtr SetMatmulAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto attrs = nodedef->attr_as_MatMul();
  auto prim = std::make_shared<Primitive>("Matmul");
  prim->set_instance_name("Matmul");
  prim->set_lite_attr("transpose_a", new int(attrs->transposeA()));
  prim->set_lite_attr("transpose_b", new int(attrs->transposeB()));
  return prim;
}

PrimitivePtr SetMulAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  //  auto attrs = nodedef->attr_as_Mul();
  auto prim = std::make_shared<Primitive>("Mul");
  prim->set_instance_name("Mul");
  return prim;
}

PrimitivePtr SetSigmoidAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto prim = std::make_shared<Primitive>("Sigmoid");
  prim->set_instance_name("Sigmoid");
  return prim;
}

// PrimitivePtr SetReduceAttr(const OpDef *nodedef) {
//  MS_EXCEPTION_IF_NULL(nodedef);
//  PrimitivePtr prim;
//  auto attrs = nodedef->attr_as_Reduce();
//
//    prim->set_instance_name("ReduceMean");
//  }
//  return prim;
//}

// PrimitivePtr SetBatchNormAttr(const OpDef *nodedef) {
//  MS_EXCEPTION_IF_NULL(nodedef);
//  auto attrs = nodedef->attr_as_BatchNorm();
//  auto prim = std::make_shared<Primitive>("BatchNorm");
//  prim->AddAttr("is_training", MakeValue<bool>(attrs->is_training()));
//  prim->set_instance_name("BatchNorm");
//  return prim;
//}

PrimitivePtr SetBiasAddAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto prim = std::make_shared<Primitive>("BiasAdd");
  prim->set_instance_name("BiasAdd");
  return prim;
}

PrimitivePtr SetAddAttr(const OpDef *nodedef) {
  MS_EXCEPTION_IF_NULL(nodedef);
  auto prim = std::make_shared<Primitive>("Add");
  prim->set_instance_name("Add");
  return prim;
}

MinnieBuildGraph::MinnieBuildGraph() {
  anf_graph_ = std::make_shared<FuncGraph>();
  vnodeConverters["Conv2D"] = SetConv2DAttr;
  vnodeConverters["Activation"] = SetActivationAttr;
  vnodeConverters["Pooling"] = SetPoolingAttr;
  vnodeConverters["Flatten"] = SetFlattenAttr;
  vnodeConverters["MatMul"] = SetMatmulAttr;
  vnodeConverters["BiasAdd"] = SetBiasAddAttr;
}

MinnieBuildGraph::~MinnieBuildGraph() {}

FuncGraphPtr MinnieBuildGraph::CreateFromBuf(const char *buf, size_t size) {
  MS_EXCEPTION_IF_NULL(buf);
  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (!VerifyGraphDefBuffer(verify)) {
    MS_LOG(EXCEPTION) << "The buffer is invalid and fail to create graph.";
  }
  auto graph_def = GetGraphDef(buf);
  Build(graph_def);
  //  FbTest(graph_def);
  return anf_graph_;
}

void MinnieBuildGraph::FbTest(const GraphDef *graph_def) {
  auto node_def = graph_def->subgraphs()->begin()->nodes()->GetAs<OpDef>(3);
  PrimitivePtr prim = ConverterOperatorAttr(node_def);
  if (prim->GetAttr("format")) MS_LOG(INFO) << "find format";
  if (prim->GetAttr("group")) MS_LOG(INFO) << "find group";
}

FuncGraphPtr MinnieBuildGraph::Build(const GraphDef *graph_def) {
  MS_EXCEPTION_IF_NULL(graph_def);
  auto sub_graph = graph_def->subgraphs()->begin();
  std::vector<unsigned int> graph_inputs;
  ConverterIndex(sub_graph->inputIndex(), &graph_inputs);
  for (size_t i = 0; i < sub_graph->nodes()->size(); i++) {
    auto node_def = sub_graph->nodes()->GetAs<OpDef>(i);
    auto tensor_id = node_def->outputIndex()->data()[0];
    if (GetNode(tensor_id)) {
      continue;
    }

    PrimitivePtr prim = ConverterOperatorAttr(node_def);
    auto value_node = NewValueNode(prim);
    AddNode(tensor_id, value_node);

    std::vector<AnfNodePtr> op_inputs = {value_node};
    std::vector<unsigned int> input_indexes;
    ConverterIndex(node_def->inputIndex(), &input_indexes);
    for (unsigned int input_indexe : input_indexes) {
      auto *tensorDef = sub_graph->allTensors()->GetAs<lite::TensorDef>(input_indexe);
      if (tensorDef == nullptr) {
        MS_LOG(ERROR) << i << "th tensorDef in subGraphDef is nullptr";
        return nullptr;
      }
      if (tensorDef->refCount() == lite::MSCONST_WEIGHT_REFCOUNT ||
          std::find(graph_inputs.begin(), graph_inputs.end(), input_indexe) != graph_inputs.end()) {
        auto parameter = anf_graph_->add_parameter();
        ConverterTensor(tensorDef, parameter);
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
    auto node_name = std::string(node_def->name()->c_str());
    cnode->set_fullname_with_scope(node_name);
    cnode->SetLiteType(TypeIdToType(TypeId::kNumberTypeFloat32));
    AddNode(tensor_id, cnode);
  }
  std::vector<AnfNodePtr> op_inputs;
  auto value_node = NewValueNode(prim::kPrimReturn);
  op_inputs.push_back(value_node);
  auto tensor_id = sub_graph->outputIndex()->data()[0];
  op_inputs.push_back(GetNode(tensor_id));
  auto cnode = anf_graph_->NewCNode(op_inputs);
  cnode->set_fullname_with_scope("return");
  anf_graph_->set_return(cnode);
  return anf_graph_;
}

void MinnieBuildGraph::ConverterIndex(const flatbuffers::Vector<unsigned int> *src_index,
                                      std::vector<unsigned int> *dst_index) {
  MS_EXCEPTION_IF_NULL(src_index);

  dst_index->resize(src_index->size());
  std::copy(src_index->begin(), src_index->end(), dst_index->begin());
}

void MinnieBuildGraph::ConverterNodeType(NodeType src, AnfNodeType &dst) {
  auto s = EnumNameNodeType(src);
  if (s == std::string("CNODE")) {
    dst = CNODE;
  } else if (s == std::string("ANODE")) {
    dst = PARAMETER_NODE;
  } else if (s == std::string("VNODE")) {
    dst = VALUE_NODE;
  } else {
    MS_LOG(EXCEPTION) << "Convert node type error.";
  }
}

void MinnieBuildGraph::ConverterFormat(const TensorDef *tensordef, std::string &format) {
  MS_EXCEPTION_IF_NULL(tensordef);
  format = tensordef->format();
}

void MinnieBuildGraph::ConverterTensor(const TensorDef *tensordef, ParameterPtr param) {
  //    MS_EXCEPTION_IF_NULL(tensordef);
  //
  //    ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
  //    MS_EXCEPTION_IF_NULL(param_value);
  //
  //    if (tensordef->data() != nullptr) {
  //      auto size = tensordef->data()->size();
  //      char *tensor_data = new char[size]();
  //      std::memcpy(tensor_data, tensordef->data()->data(), size);
  //      MS_EXCEPTION_IF_NULL(tensor_data);
  //      param_value->set_tensor_addr(tensor_data);
  //      param_value->set_tensor_size(size);
  //    }
  //
  //    if (tensordef->dims() != nullptr) {
  //      std::vector<int> shape;
  //      for (size_t i = 0; i < tensordef->dims()->size(); ++i) {
  //        shape.push_back(tensordef->dims()->data()[i]);
  //      }
  //      auto type_id = static_cast<TypeId>(tensordef->dataType());  // todo: check error
  //
  //      param_value->set_tensor_shape(shape);
  //      param_value->set_tensor_type(type_id);
  //    }
  //    param->set_default_param(param_value);

  MS_EXCEPTION_IF_NULL(tensordef);

  ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
  MS_EXCEPTION_IF_NULL(param_value);

  if (tensordef->data() != nullptr) {
    auto size = tensordef->data()->size();
    char *tensor_data = new char[size]();
    std::memcpy(tensor_data, tensordef->data()->data(), size);
    MS_EXCEPTION_IF_NULL(tensor_data);
    param_value->set_tensor_addr(tensor_data);
    param_value->set_tensor_size(size);
  }

  if (tensordef->dims() != nullptr) {
    std::vector<int> shape;
    for (size_t i = 0; i < tensordef->dims()->size(); ++i) {
      shape.push_back(tensordef->dims()->data()[i]);
    }
    auto type_id = static_cast<TypeId>(tensordef->dataType());  // todo: check error
    tensor::TensorPtr tensor_info = std::make_shared<tensor::Tensor>(type_id, shape);

    // todo set shape info for tensor not support yet
    // auto tensor_abstract = tensor_info->ToAbstract();
    // MS_EXCEPTION_IF_NULL(tensor_abstract);
    // param->set_abstract(tensor_abstract);

    param_value->set_tensor_shape(shape);
    param_value->set_tensor_type(type_id);
  }
  param->set_default_param(param_value);
}

PrimitivePtr MinnieBuildGraph::ConverterOperatorAttr(const OpDef *nodedef) {
  std::string opname = EnumNameOpT(nodedef->attr_type());
  MS_LOG(ERROR) << opname;
  VNodeConverter set_op_attrs_func = vnodeConverters[opname];
  auto prim = set_op_attrs_func(nodedef);
  MS_EXCEPTION_IF_NULL(prim);
  return prim;
}

AnfNodePtr MinnieBuildGraph::GetNode(int tensor_id) {
  auto n = nodes_.find(tensor_id);
  if (n == nodes_.end()) {
    return nullptr;
  }
  return n->second;
}

void MinnieBuildGraph::AddNode(int tensor_id, AnfNodePtr node) { nodes_[tensor_id] = node; }

int TestFuncGraphBuild(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto node_return = graph->get_return();
  std::vector<AnfNodePtr> node_list = TopoSort(node_return);
  MS_LOG(ERROR) << "node_list size is : " << node_list.size();
  for (auto &node : node_list) {
    if (node->isa<CNode>()) {
      auto node_CN = node->cast<CNodePtr>();
      MS_LOG(ERROR) << "CN node: " << node_CN->input(0)->ToString() << ", input size :" << node_CN->size();
    } else if (node->isa<Parameter>()) {
      auto node_Para = node->cast<ParameterPtr>();
      if (node_Para->has_default()) {
        MS_LOG(ERROR) << "Parameter node: " << node_Para->name() << "has default value!";
      } else {
        MS_LOG(ERROR) << "Parameter node: " << node_Para->name();
      }
    } else if (node->isa<ValueNode>()) {
      auto node_Value = node->cast<ValueNodePtr>();
      MS_LOG(ERROR) << "Value node: " << node_Value->ToString();
    }
  }
  return 0;
}

FuncGraphPtr RunBuildAnfGraph(const char *buf, size_t size) {
  MinnieBuildGraph minnieBuildGraph;
  auto graph = minnieBuildGraph.CreateFromBuf(buf, size);
  TestFuncGraphBuild(graph);
  return graph;
}
}  // namespace lite
}  // namespace mindspore
