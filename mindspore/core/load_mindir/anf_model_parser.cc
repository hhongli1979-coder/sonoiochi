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

#include "load_mindir/anf_model_parser.h"
#include <functional>
#include <map>
#include <memory>
#include <stack>
#include <string>
#include <vector>
#include <unordered_map>
#include <utility>
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "ir/tensor.h"
#include "ir/param_info.h"
//#include "frontend/operator/ops.h"
#include "abstract/abstract_value.h"
#include "proto/onnx.pb.h"
#include "utils/log_adapter.h"
//#include "utils/shape_utils.h"
#include "mindspore/ccsrc/debug/anf_ir_dump.h"
#include "c_ops/conv2d.h"
#include "c_ops/relu.h"
#include "c_ops/max_pool.h"
#include "c_ops/reshape.h"
#include "c_ops/mat_mul.h"
#include "c_ops/bias_add.h"
#include "c_ops/primitive_c.h"

#include "utils/check_convert_utils.h"

using std::string;

namespace mindspore {


static constexpr char kConstantValueNode[] = "Constant";
static constexpr char kCNodeShapeAttr[] = "shape";
static constexpr char kCNodeShape1Attr[] = "shape1";
static constexpr char kCNodeShape2Attr[] = "shape2";

bool UseOnnxInfershape = false;

enum ParseForm : int {
  FORM_PARSE_TYPE = 0,
  FORM_PARSE_SCALAR = 1,
  FORM_PARSE_TENSOR = 2,
};

static std::map<std::string, ParseForm> kParseTypeSwitchMap{
  {"type", FORM_PARSE_TYPE}, {"scalar", FORM_PARSE_SCALAR}, {"tensor", FORM_PARSE_TENSOR}};

static std::unordered_map<int, TypeId> kDefaultValueSwitchMap{
  {onnx::TensorProto_DataType_BOOL, kNumberTypeBool},     {onnx::TensorProto_DataType_INT8, kNumberTypeInt8},
  {onnx::TensorProto_DataType_INT16, kNumberTypeInt16},   {onnx::TensorProto_DataType_INT32, kNumberTypeInt32},
  {onnx::TensorProto_DataType_INT64, kNumberTypeInt64},   {onnx::TensorProto_DataType_UINT8, kNumberTypeUInt8},
  {onnx::TensorProto_DataType_UINT16, kNumberTypeUInt16}, {onnx::TensorProto_DataType_UINT32, kNumberTypeUInt32},
  {onnx::TensorProto_DataType_UINT64, kNumberTypeUInt64}, {onnx::TensorProto_DataType_FLOAT16, kNumberTypeFloat16},
  {onnx::TensorProto_DataType_FLOAT, kNumberTypeFloat32}, {onnx::TensorProto_DataType_DOUBLE, kNumberTypeFloat64},
  {onnx::TensorProto_DataType_STRING, kObjectTypeString},
};


bool MSONNXModelProtoParser::OnnxBuildInitializerForFunGraph(const ParameterPtr &node, const onnx::TensorProto &tensor_proto) {
  // mindir中，存在和initializer一一对应的input，先将initializer信息存储起来，然后在遍历input的时候再进行处理
  // onnx中不存在和initializer一一对应的input，所以需要在遍历initializer时就进行处理
  // 参考mindir导入实现
  MS_EXCEPTION_IF_NULL(node);
  if (!tensor_proto.has_name()) {
    MS_LOG(ERROR) << "onnx TensorProto has no name! ";
    return false;
  }
  node->set_name(tensor_proto.name());

  if (!tensor_proto.has_data_type()) {
    MS_LOG(ERROR) << "onnx TensorProto has no data_type! ";
    return false;
  }
  // shape存储dims信息
  ShapeVector shape;
  for (int i = 0; i < tensor_proto.dims_size(); ++i) {
    shape.push_back(tensor_proto.dims(i));
  }

  if (kDefaultValueSwitchMap.find(tensor_proto.data_type()) == kDefaultValueSwitchMap.end()) {
    MS_LOG(ERROR) << "onnx tensorproto data_type is not support yet!";
    return false;
  }

  // 存储initializer的类型和shape
  tensor::TensorPtr tensor_info =
    std::make_shared<tensor::Tensor>(kDefaultValueSwitchMap[tensor_proto.data_type()], shape);
  MS_EXCEPTION_IF_NULL(tensor_info);
  auto tensor_abstract = tensor_info->ToAbstract();
  MS_EXCEPTION_IF_NULL(tensor_abstract);
  node->set_abstract(tensor_abstract);

  // 参考mindir导入
  std::string initial_data = tensor_proto.raw_data();
  auto *tensor_data_buf = reinterpret_cast<uint8_t *>(tensor_info->data_c());
  MS_EXCEPTION_IF_NULL(tensor_data_buf);
  auto ret = memcpy_s(tensor_data_buf, tensor_info->data().nbytes(), initial_data.data(), initial_data.size());
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "memcpy_s error, errorno" << ret;
  }
  node->set_default_param(tensor_info);
  onnx_anfnode_build_map_[tensor_proto.name()] = node;
  return true;
}


bool MSONNXModelProtoParser::OnnxBuildParameterForFuncGraph(const ParameterPtr &node, const onnx::ValueInfoProto &value_proto) {
  MS_EXCEPTION_IF_NULL(node);
  if (!value_proto.has_type() || !value_proto.has_name()) {
    MS_LOG(ERROR) << "onnx ValueInfoProto has no type or name! ";
    return false;
  }
  node->set_name(value_proto.name());
  const auto &type_proto = value_proto.type();
  if (!type_proto.has_tensor_type()) {
    MS_LOG(ERROR) << "onnx TypeProto has no tesor_type! ";
    return false;
  }
  const onnx::TypeProto_Tensor &tensor_typeproto = type_proto.tensor_type();
  if (!tensor_typeproto.has_elem_type() || !tensor_typeproto.has_shape()) {
    MS_LOG(ERROR) << "onnx TypeProto_Tensor has no elem_type or shape! ";
    return false;
  }
  const onnx::TensorShapeProto &tensor_shape = tensor_typeproto.shape();
  ShapeVector shape;
  for (int i = 0; i < tensor_shape.dim_size(); ++i) {
    shape.push_back(tensor_shape.dim(i).dim_value());
  }

  if (kDefaultValueSwitchMap.find(tensor_typeproto.elem_type()) == kDefaultValueSwitchMap.end()) {
    MS_LOG(ERROR) << "onnx TypeProto_Tensor elem_type is not support yet!";
    return false;
  }

  tensor::TensorPtr tensor_info =
    std::make_shared<tensor::Tensor>(kDefaultValueSwitchMap[tensor_typeproto.elem_type()], shape);
  MS_EXCEPTION_IF_NULL(tensor_info);
  auto tensor_abstract = tensor_info->ToAbstract();
  MS_EXCEPTION_IF_NULL(tensor_abstract);
  node->set_abstract(tensor_abstract);
  onnx_anfnode_build_map_[value_proto.name()] = node;
  return true;
}


// AC
bool MSONNXModelProtoParser::OnnxImportParametersForGraph(const FuncGraphPtr &outputFuncGraph,
                                                          const onnx::GraphProto &importProto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);

  MS_LOG(INFO) << "Parameters had default parameter size is: " << importProto.initializer_size();
  // ONNX模型中，initializer和input不再一一对应，initializer存储权重参数，input只存储输入的变量
  // 先构建initializer
  for (int i = 0; i < importProto.initializer_size(); ++i) {
    const onnx::TensorProto &initializer_proto = importProto.initializer(i);
    if (!initializer_proto.has_name()) {
      MS_LOG(ERROR) << "initializer vector of onnx GraphProto has no name at index: " << i;
      return false;
    }
    if(!OnnxBuildInitializerForFunGraph(outputFuncGraph->add_parameter(), initializer_proto)) {
      MS_LOG(ERROR) << "Build initializer for funcgraph fail at index: " << i;
      return false;
    }
  }

  std::cout << "Initializers Build success!" << std::endl;


  // 再构建input
  for (int i = 0; i < importProto.input_size(); ++i) {
    const onnx::ValueInfoProto &input_proto = importProto.input(i);
    // 如果已经在处理initializer时处理过了该node，则跳过，否则会处理两次
    // 这样无论是否input和initializer成对出现，都可以正确处理
    if (onnx_anfnode_build_map_.find(input_proto.name()) != onnx_anfnode_build_map_.end()){
      continue;
    }
    if (!OnnxBuildParameterForFuncGraph(outputFuncGraph->add_parameter(), input_proto)) {
      MS_LOG(ERROR) << "Build parameter for funcgraph fail at index: " << i;
      return false;
    }
  }

  std::cout << "Inputs Build success!" << std::endl;

  return true;
}


// 取第i个值能否这样宏定义
#define ONNX_PARSE_ATTR_IN_SCALAR_FORM(type, valuetype, i)                                           \
  ValuePtr OnnxParseAttrInScalar_##type##_##valuetype(const onnx::TensorProto &attr_tensor, int i) { \
    auto value = static_cast<valuetype>(attr_tensor.type##_data(i));                                 \
    return MakeValue<valuetype>(value);                                                              \
  }

ONNX_PARSE_ATTR_IN_SCALAR_FORM(double, double, i)
ONNX_PARSE_ATTR_IN_SCALAR_FORM(float, float, i)
ONNX_PARSE_ATTR_IN_SCALAR_FORM(string, string, i)
ONNX_PARSE_ATTR_IN_SCALAR_FORM(int32, int32, i)
ONNX_PARSE_ATTR_IN_SCALAR_FORM(int32, bool, i)
ONNX_PARSE_ATTR_IN_SCALAR_FORM(int64, int64, i)
ONNX_PARSE_ATTR_IN_SCALAR_FORM(uint64, uint64, i)


/*
ValuePtr MSONNXModelProtoParser::OnnxObtainCNodeAttrInScalarForm(const onnx::TensorProto &attr_tensor, int i) {
  const int attr_tensor_type = attr_tensor.data_type();
  switch (attr_tensor_type) {
    case onnx::TensorProto_DataType_STRING: {
      return OnnxParseAttrInScalar_string_string(attr_tensor, i);
    }
    case onnx::TensorProto_DataType_INT32: {
      return OnnxParseAttrInScalar_int32_int32(attr_tensor, i);
    }
    case onnx::TensorProto_DataType_INT64: {
      return OnnxParseAttrInScalar_int64_int64(attr_tensor, i);
    }
    case onnx::TensorProto_DataType_UINT64: {
      return OnnxParseAttrInScalar_uint64_uint64(attr_tensor, i);
    }
    case onnx::TensorProto_DataType_FLOAT: {
      return OnnxParseAttrInScalar_float_float(attr_tensor, i);
    }
    case onnx::TensorProto_DataType_DOUBLE: {
      return OnnxParseAttrInScalar_double_double(attr_tensor, i);
    }
    case onnx::TensorProto_DataType_BOOL: {
      return OnnxParseAttrInScalar_int32_bool(attr_tensor, i);
    }
    default:
      MS_LOG(ERROR) << "Obtain attr has not support input type: " << attr_tensor_type;
      return {};
  }
  return {};
}
*/


template <typename T, typename P>
std::shared_ptr<T> OnnxParserAttr(const std::string &str, const std::unordered_map<int, P> &kv) {
  // std::string str = str;
  std::vector<P> vec;

  for (auto iter = kv.begin(); iter != kv.end(); iter++){
    vec.push_back(iter->second);
  }
  reverse(vec.begin(), vec.end());
  auto vt = std::make_shared<T>(vec);
  return vt;
}


std::shared_ptr<ValueTuple> OnnxParserScalarAttrValue(const std::string &attr_name, const std::unordered_map<int, ValuePtr> &kv) {
  // std::string str = attr_name;
  auto result = OnnxParserAttr<ValueTuple>(attr_name, kv);
  if (!result) {
    return {};
  }
  return result;
}


bool MSONNXModelProtoParser::OnnxObtainValueNodeInScalarForm(const std::string &value_node_name,
                                                             const onnx::TensorProto &attr_tensor) {
  const int attr_tensor_type = attr_tensor.data_type();
  ValuePtr value_ptr = nullptr;
  switch (attr_tensor_type) {
    case onnx::TensorProto_DataType_INT32: {
      std::vector<int32> add_data;
      for (int i = 0; i < attr_tensor.int32_data_size(); ++i) {
        add_data.push_back(attr_tensor.int32_data(i));
      }
      if (add_data.size() == 1) {
        value_ptr = MakeValue(add_data[0]);
      } else if (!add_data.empty()) {
        value_ptr = MakeValue<std::vector<int32>>(add_data);
      }
      break;
    }
    case onnx::TensorProto_DataType_INT64: {
      std::vector<int64_t> add_data;
      for (int i = 0; i < attr_tensor.int64_data_size(); ++i) {
        add_data.push_back(attr_tensor.int64_data(i));
        std::cout << "Constant Value: " << attr_tensor.int64_data(i) << std::endl;
      }
      if (add_data.size() == 1) {
        value_ptr = MakeValue(add_data[0]);
      } else if (!add_data.empty()) {
        value_ptr = MakeValue<std::vector<int64_t>>(add_data);
      }
      break;
    }
    case onnx::TensorProto_DataType_FLOAT: {
      std::vector<float> add_data;
      for (int i = 0; i < attr_tensor.float_data_size(); ++i) {
        add_data.push_back(attr_tensor.float_data(i));
      }

      if (add_data.size() == 1) {
        value_ptr = MakeValue(add_data[0]);
      } else if (!add_data.empty()) {
        value_ptr = MakeValue<std::vector<float>>(add_data);
      }
      break;
    }
    case onnx::TensorProto_DataType_UNDEFINED: {
      std::vector<ValuePtr> elems;
      value_ptr = std::make_shared<ValueTuple>(elems);
      break;
    }
    default:
      MS_LOG(ERROR) << "Obtain attr in scalar-form has not support input type: " << attr_tensor_type;
      return false;
  }
  auto new_value_node = NewValueNode(value_ptr);
  MS_EXCEPTION_IF_NULL(new_value_node);
  new_value_node->set_abstract(value_ptr->ToAbstract());
  onnx_anfnode_build_map_[value_node_name] = new_value_node;
  return true;
}

int64_t BytesToInt(const char* bytes, const int length)
{
    int64_t num = 0;
    for (int i = 0; i < length; i++)
    {
        int offset = i * 8;
        num |= (bytes[i] & 0xFF) << offset;
    }
    return num;
}

bool MSONNXModelProtoParser::OnnxObtainValueNodeWithRawData(const std::string &value_node_name,
                                                            const onnx::TensorProto &attr_tensor) {
  if (!attr_tensor.has_raw_data()) {
    MS_LOG(ERROR) << "Get tensor's raw_data failed!";
    return false;
  }
  ValuePtr value_ptr = nullptr;
  // attr_tensor.raw_data()是byte类型，是否需要转换？

  std::cout << "raw data: " << attr_tensor.raw_data().data() << std::endl;

  int64_t value = int64_t(BytesToInt(attr_tensor.raw_data().data(), attr_tensor.raw_data().size()));

  /*
  std::cout << "int data: " << value << std::endl;
  std::cout << "value type: " << typeid(value).name() << std::endl;
  std::vector<int64_t> add_data;
  add_data.push_back(value);
  */

  // value_ptr = MakeValue<std::vector<int64_t>>(add_data);
  value_ptr = MakeValue(value);
  std:: cout << "Constant Reshape Raw Data： " << typeid(attr_tensor.raw_data().data()).name() << std::endl;
  auto new_value_node = NewValueNode(value_ptr);
  MS_EXCEPTION_IF_NULL(new_value_node);
  new_value_node->set_abstract(value_ptr->ToAbstract());
  onnx_anfnode_build_map_[value_node_name] = new_value_node;
  return true;
}


bool MSONNXModelProtoParser::OnnxGetAttrValueForValueNode(const std::string &value_node_name,
                                                          const onnx::AttributeProto &attr_proto) {
  // ref_attr_name 是scalar时
  // 这里mindir导入时是根据ref_attr_name类型是scalar，调用ObtainCNodeAttrInScalarForm进行处理，
  // 为什么这样处理？而不是用ObtainValueNodeInScalarForm处理？
  // pytorch中constant存储的是raw_data, mindspore中onnx constant存储的是t，mindir存储的是tensors

  // 先判断attribute的type是TENSORS还是TENSOR
  // AttributeProto_AttributeType_TENSOR
  if (attr_proto.type() == onnx::AttributeProto_AttributeType_TENSOR){
    // 如果是TENSOR，并且t的中不包含raw_data
    if (!attr_proto.t().has_raw_data()){
      return OnnxObtainValueNodeInScalarForm(value_node_name, attr_proto.t());
    }
    // 包含raw_data时进行不同处理
    else{
      return OnnxObtainValueNodeWithRawData(value_node_name, attr_proto.t());
    }
  }
  // attribute的type是TENSORS时
  else if(attr_proto.type() == onnx::AttributeProto_AttributeType_TENSORS){

  }
  else
  {
    std::cout << "ref_attr_name NA!" << std::endl;
  }
  // ref_attr_name 是type，tensor时怎么处理，待明确
  // ...

  return false;
}


bool MSONNXModelProtoParser::OnnxBuildValueNodeForFuncGraph(const onnx::NodeProto &node_proto) {
  const std::string &value_node_name = node_proto.output(0);
  const onnx::AttributeProto &attr_proto = node_proto.attribute(0);
  return OnnxGetAttrValueForValueNode(value_node_name, attr_proto);
}


bool MSONNXModelProtoParser::OnnxGetAttrValueForConvCNode(const PrimitivePtr &prim, const onnx::NodeProto &node_proto) {
  MS_EXCEPTION_IF_NULL(prim);

  string type;
  prim->AddAttr("input_names", MakeValue<string>("x"));
  prim->AddAttr("data_format", MakeValue<string>("NCHW"));
  prim->AddAttr("output_names", MakeValue<string>("output"));

  for (int i = 0; i < node_proto.attribute_size(); ++i) {
    // 每次循环处理node中的一个attribute，将其信息添加到prim节点中

    std::unordered_map<int, ValuePtr> kv;

    onnx::AttributeProto attr_proto = node_proto.attribute(i);
    //std::cout << "Attr name: " << attr_proto.name() <<std::endl;


    // 为了跟mindir的导入保持一致
    const std::string &ref_attr_name = "OnnxParserScalarAttrValue";

    std::string attr_proto_name = "";

    // attribute "dilations" "kernel_shape" "strides" 可以放在一起处理
    if (attr_proto.name() == "dilations" || attr_proto.name() == "strides")
    {
      if (attr_proto.name() == "dilations")
      {
        // attr_proto->set_name("dilation");
        attr_proto_name = "dilation";
      }
      else
      {
        // attr_proto->set_name("stride");
        attr_proto_name = "stride";
      }
      // 将attribute中的数据信息存储到kv中，并添加到prim节点中
      for (int i = 0; i < 2; i++) {
        kv.insert(std::pair<int, ValuePtr>(i, MakeValue<int64_t>(1)));
      }
      for (int i = 0; i < attr_proto.ints_size(); i++) {
        kv.insert(std::pair<int, ValuePtr>(i+2, MakeValue<int64_t>(attr_proto.ints(i))));
      }
      if(kv.size() == 1){
        auto iter = kv.begin();
        prim->AddAttr(attr_proto_name, iter->second);
      } else {
        // 为了跟mindir的导入时ParserScalarAttrValue的参数个数保持一致
        auto res = OnnxParserScalarAttrValue(ref_attr_name, kv);
        prim->AddAttr(attr_proto_name, res);
      }
    } // 处理attribute "group"
    else if (attr_proto.name() == "kernel_shape")
    {
      attr_proto_name = "kernel_size";
      // 将attribute中的数据信息存储到kv中，并添加到prim节点中
      for (int i = 0; i < attr_proto.ints_size(); i++) {
        kv.insert(std::pair<int, ValuePtr>(i, MakeValue<int64_t>(attr_proto.ints(i))));
      }
      if(kv.size() == 1){
        auto iter = kv.begin();
        prim->AddAttr(attr_proto_name, iter->second);
      } else {
        // 为了跟mindir的导入时ParserScalarAttrValue的参数个数保持一致
        auto res = OnnxParserScalarAttrValue(ref_attr_name, kv);
        prim->AddAttr(attr_proto_name, res);
      }
    }
    else if (attr_proto.name() == "group")
    {
      kv.insert(std::pair<int, ValuePtr>(0, MakeValue<int64_t>(attr_proto.i())));
      if(kv.size() == 1){
        auto iter = kv.begin();
        prim->AddAttr(attr_proto.name(), iter->second);
      } else {
        auto res = OnnxParserScalarAttrValue(ref_attr_name, kv);
        prim->AddAttr(attr_proto.name(), res);
      }
    }// auto_pad, pads待明确处理
    else if (attr_proto.name() == "auto_pad")
    {
      // attr_proto->set_name("pad_mode");
      attr_proto_name = "pad_mode";
      // 这里用bytes类型是否正确？ onnx attributeproto中的定义
      // 是否可以用string

      std::string attr_proto_s = "";

      if (attr_proto.s() == "VALID"){
        // attr_proto->set_s("valid");
        attr_proto_s = "valid";
      }
      else if (attr_proto.s() == "SAME_UPPER"){
        // attr_proto->set_s("same");
        attr_proto_s = "same";
      }
      else {
        std::cout << "Conv2d auto_pad attr NA!" << std::endl;
      }
      // else {
        // 其他情况?
        // ...
      // }
      prim->AddAttr(attr_proto_name, MakeValue<string>(attr_proto_s));
    }
    else if(attr_proto.name() == "pads")
    {
      prim->AddAttr("pad_mode", MakeValue<string>("pad"));
      attr_proto_name = "pad";
      for (int i = 0; i < attr_proto.ints_size(); i++) {
        kv.insert(std::pair<int, ValuePtr>(i, MakeValue<int64_t>(attr_proto.ints(i))));
      }
      if(kv.size() == 1){
        auto iter = kv.begin();
        prim->AddAttr(attr_proto_name, iter->second);
      } else {
        auto res = OnnxParserScalarAttrValue(ref_attr_name, kv);
        prim->AddAttr(attr_proto_name, res);
      }
    }
    else
    {
      std::cout << "Conv2d other attr NA!" << std::endl;
    }
    // 每次循环kv保存一个attribute的信息，所以每次循环需要将kv清空
    kv.clear();
  }
  return true;
}


bool MSONNXModelProtoParser::OnnxGetAttrValueForMaxPoolCNode(const PrimitivePtr &prim, const onnx::NodeProto &node_proto) {
  MS_EXCEPTION_IF_NULL(prim);

  string type;
  prim->AddAttr("input_names", MakeValue<string>("x"));
  prim->AddAttr("data_format", MakeValue<string>("NCHW"));
  prim->AddAttr("output_names", MakeValue<string>("output"));
  // prim->AddAttr("pad_mode", MakeValue<int64_t>(0));

  for (int i = 0; i < node_proto.attribute_size(); ++i) {
    // 每次循环处理node中的一个attribute，将其信息添加到prim节点中
    std::unordered_map<int, ValuePtr> kv;

    onnx::AttributeProto attr_proto = node_proto.attribute(i);

    // 跟mindir的导入保持一致
    const std::string &ref_attr_name = "OnnxParserScalarAttrValue";

    std::string attr_proto_name = "";
    std::string attr_proto_name_c = "";

    // attribute "kernel_shape"->"ksize"  "strides"->"strides" 可以放在一起处理
    if (attr_proto.name() == "kernel_shape" || attr_proto.name() == "strides")
    {
      if (attr_proto.name() == "kernel_shape"){
        // attr_proto->set_name("ksize");
        attr_proto_name = "k_size";

        // 增加kernel_size属性，用于infershape计算
        attr_proto_name_c = "kernel_size";

      }
      else {
        attr_proto_name = "strides";

        // 增加stride属性，用于infershape计算
        attr_proto_name_c = "stride";

      }
      std::cout << attr_proto_name_c << " value is : ";
      // 将attribute中的数据信息存储到kv中，并添加到prim节点中
      for (int i = 0; i < 2; i++) {
        kv.insert(std::pair<int, ValuePtr>(i, MakeValue<int64_t>(1)));
        std::cout << 1 << ", ";
      }
      for (int i = 0; i < attr_proto.ints_size(); i++) {
        kv.insert(std::pair<int, ValuePtr>(i+2, MakeValue<int64_t>(attr_proto.ints(i))));
        std::cout << attr_proto.ints(i) << ", ";
      }
      std::cout << std::endl;
      if(kv.size() == 1){
        auto iter = kv.begin();
        prim->AddAttr(attr_proto_name, iter->second);
        // Add
        prim->AddAttr(attr_proto_name_c, iter->second);
      } else {
        auto res = mindspore::OnnxParserScalarAttrValue(ref_attr_name, kv);

        prim->AddAttr(attr_proto_name, res);
        // Add
        prim->AddAttr(attr_proto_name_c, res);
      }
    } else if (attr_proto.name() == "auto_pad")
    {
      // attr_proto->set_name("padding");
      attr_proto_name = "padding";

      // 增加pad_mode属性，用于infershape计算
      attr_proto_name_c = "pad_mode";

      std::string attr_s = attr_proto.s();
      // 具体对应属性转换待明确？
      prim->AddAttr(attr_proto_name, MakeValue<string>(attr_s));
      // Add
      if (attr_s == "VALID")
      {
        prim->AddAttr(attr_proto_name_c, MakeValue<int64_t>(0));
      }
      else if (attr_s == "SAME_UPPER" || attr_s == "SAME_LOWER")
      {
        prim->AddAttr(attr_proto_name_c, MakeValue<int64_t>(1));
      }
      else
      {
        prim->AddAttr(attr_proto_name_c, MakeValue<int64_t>(2));
      }
    } else if (attr_proto.name() == "pads")
    {
      prim->AddAttr("pad_mode", MakeValue<int64_t>(2));
      // 添加pad，计算infershape
      attr_proto_name = "pad";
      for (int i = 0; i < attr_proto.ints_size(); i++) {
        kv.insert(std::pair<int, ValuePtr>(i, MakeValue<int64_t>(attr_proto.ints(i))));
      }
      if(kv.size() == 1){
        auto iter = kv.begin();
        prim->AddAttr(attr_proto_name, iter->second);
      } else {
        auto res = OnnxParserScalarAttrValue(ref_attr_name, kv);
        prim->AddAttr(attr_proto_name, res);
      }
    }
    else {
      std::cout << "Hello ONNX!";
    }
    // 每次循环kv保存一个attribute的信息，所以每次循环需要将kv清空
    kv.clear();
  }
  return true;
}


bool MSONNXModelProtoParser::OnnxGetAttrValueForMatMulCNode(const PrimitivePtr &prim, const onnx::NodeProto &node_proto) {
  MS_EXCEPTION_IF_NULL(prim);

  string type;
  prim->AddAttr("transpose_a", MakeValue<bool>(false));
  prim->AddAttr("transpose_b", MakeValue<bool>(false));

  for (int i = 0; i < node_proto.attribute_size(); ++i) {
    // 每次循环处理node中的一个attribute，将其信息添加到prim节点中
    std::unordered_map<int, ValuePtr> kv;
    // const onnx::AttributeProto &attr_proto = node_proto.attribute(i);
    onnx::AttributeProto attr_proto = node_proto.attribute(i);

    std::string attr_proto_name = "";

    // attribute "transA" -> "transpose_a"
    if (attr_proto.name() == "transA") {
      // attr_proto->set_name("transpose_a");
      attr_proto_name = "transpose_a";
      // 将attribute中的数据信息存储到kv中，并添加到prim节点中
      bool transA_value = false;
      if (attr_proto.i() == 1){
        transA_value = true;
      }
      prim->AddAttr(attr_proto_name, MakeValue<bool>(transA_value));

    } // attribute "transB" -> "transpose_b"
    else if (attr_proto.name() == "transB") {
      // attr_proto->set_name("transpose_b");
      attr_proto_name = "transpose_b";
      // 将attribute中的数据信息存储到kv中，并添加到prim节点中
      bool transB_value = false;
      if (attr_proto.i() == 1){
        transB_value = true;
      }
      prim->AddAttr(attr_proto_name, MakeValue<bool>(transB_value));
    }
    // 每次循环kv保存一个attribute的信息，所以每次循环需要将kv清空
    kv.clear();
  }
  return true;
}




// 将onnx_cnode_shape_map_中存储的cnode的shape信息添加到cnode中
std::unordered_map<std::string, abstract::AbstractBasePtr> MSONNXModelProtoParser::GetAbstractShapeForCNode(
  string node_name, const onnx::TypeProto &type_proto) {
  std::unordered_map<std::string, abstract::AbstractBasePtr> kv;
  ShapeVector shape_vec;
  for(int i = 0; i < type_proto.tensor_type().shape().dim_size(); i++)
  {
    shape_vec.push_back(type_proto.tensor_type().shape().dim(i).dim_value());
  }
  tensor::TensorPtr tensor_info =
    std::make_shared<tensor::Tensor>(kDefaultValueSwitchMap[type_proto.tensor_type().elem_type()], shape_vec);
  MS_EXCEPTION_IF_NULL(tensor_info);
  auto abstract = tensor_info->ToAbstract();
  MS_EXCEPTION_IF_NULL(abstract);
  kv.insert(std::pair<string, abstract::AbstractBasePtr>(node_name, abstract));

  return kv;
}




CNodePtr MSONNXModelProtoParser::OnnxBuildCNodeForFuncGraph(const FuncGraphPtr &outputFuncGraph,
                                                            const onnx::NodeProto &node_proto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  if (!node_proto.has_op_type()) {
    MS_LOG(ERROR) << "Get CNode op_type failed!";
    return nullptr;
  }
  const std::string &node_name = node_proto.output(0);
  // std::string node_type = node_proto.op_type();
  std::string node_type = "";
  std::shared_ptr<PrimitiveC> prim;

  AbstractBasePtrList absList;
  abstract::AbstractBasePtr outabs;

  // 将ONNX算子映射到mindspore算子, 处理完毕后prim节点已经添加了必要的attribute信息
  // Conv -> Conv2D
  if(node_proto.op_type()== "Conv"){

    if (node_proto.input_size() == 3)
    {
      // 存储conv2d和biasadd的input abstract信息和infer后的output abstract信息
      AbstractBasePtrList conv2d_absList;
      abstract::AbstractBasePtr conv2d_outabs;

      AbstractBasePtrList biasadd_absList;
      abstract::AbstractBasePtr biasadd_outabs;

      // ONNX Gemm -> mindspore MatMul + BiasAdd
      std::string node_type_conv2d = "Conv2D";
      std::shared_ptr<PrimitiveC> prim_conv2d;
      prim_conv2d = std::make_shared<Conv2D>();

      MS_EXCEPTION_IF_NULL(prim_conv2d);
      prim_conv2d->set_instance_name(node_type_conv2d);

      if (!OnnxGetAttrValueForConvCNode(prim_conv2d, node_proto)){
        MS_LOG(ERROR) << "Get Conv2D Cnode attr failed!";
        return nullptr;
      }
      std::vector<AnfNodePtr> inputs_conv2d;
      inputs_conv2d.clear();
      inputs_conv2d.push_back(NewValueNode(prim_conv2d));

      // Conv的前两个input是Conv2D的input，Conv的第三个input是BiasAdd的input
      // Conv的output变为BiasAdd的output

      // 构造Conv2D CNode，只取Conv的前两个input作为Conv2D的input
      for (int i = 0; i < node_proto.input_size() - 1; ++i) {
        const std::string &input_conv2d_name = node_proto.input(i);
        if (onnx_anfnode_build_map_.find(input_conv2d_name) == onnx_anfnode_build_map_.end()) {
          MS_LOG(ERROR) << node_name << " input " << i << input_conv2d_name << "can't find in nodes have parsed";
          return nullptr;
        }
        inputs_conv2d.push_back(onnx_anfnode_build_map_[input_conv2d_name]);
        // 添加input的abstract信息
        conv2d_absList.emplace_back(onnx_anfnode_build_map_[input_conv2d_name]->abstract());
      }
      CNodePtr cnode_ptr_conv2d = outputFuncGraph->NewCNode(inputs_conv2d);
      MS_EXCEPTION_IF_NULL(cnode_ptr_conv2d);
      // 进行infershape，并将结果添加到output的abstract信息中
      conv2d_outabs = prim_conv2d->Infer(conv2d_absList);
      cnode_ptr_conv2d->set_abstract(conv2d_outabs);

      onnx_anfnode_build_map_["Conv2D"] = cnode_ptr_conv2d;
      DumpIR("Conv2D", outputFuncGraph);

      // 构造BiasAdd CNode
      std::string node_type_biasadd = "BiasAdd";
      std::shared_ptr<PrimitiveC> prim_biasadd;
      prim_biasadd = std::make_shared<BiasAdd>();
      //prim_biasadd = std::make_shared<PrimitiveC>(node_type);
      MS_EXCEPTION_IF_NULL(prim_biasadd);
      prim_biasadd->set_instance_name(node_type_biasadd);
      // BiasAdd是否只需要input和output，不需要添加attribute信息？
      // ...

      std::vector<AnfNodePtr> inputs_biasadd;
      inputs_biasadd.clear();
      inputs_biasadd.push_back(NewValueNode(prim_biasadd));
      // BiasAdd CNode的第一个input是matmul的输出，第二个input是Gemm的第三个input

      inputs_biasadd.push_back(onnx_anfnode_build_map_["Conv2D"]);
      inputs_biasadd.push_back(onnx_anfnode_build_map_[node_proto.input(2)]);
      // 添加input的abstract信息
      biasadd_absList.emplace_back(onnx_anfnode_build_map_["Conv2D"]->abstract());
      biasadd_absList.emplace_back(onnx_anfnode_build_map_[node_proto.input(2)]->abstract());

      // BiasAdd的output 是Gemm的output
      CNodePtr cnode_ptr_biasadd = outputFuncGraph->NewCNode(inputs_biasadd);
      MS_EXCEPTION_IF_NULL(cnode_ptr_biasadd);
      // 进行infershape，并将结果添加到output的abstract信息中
      biasadd_outabs = prim_biasadd->Infer(biasadd_absList);
      cnode_ptr_biasadd->set_abstract(biasadd_outabs);

      // 以Conv2D的output为input -> 以BiasAdd的output为input1
      onnx_anfnode_build_map_[node_name] = cnode_ptr_biasadd;
      DumpIR("BiasAdd", outputFuncGraph);

      // 将Gemm 映射为MatMul和BiasAdd后，直接将BiasAdd CNode返回，不再走下面的逻辑
      return cnode_ptr_biasadd;
    }

    node_type = "Conv2D";
    // prim = std::make_shared<Primitive>(node_type);

    prim = std::make_shared<Conv2D>();

    MS_EXCEPTION_IF_NULL(prim);
    prim->set_instance_name(node_type);
    if (!OnnxGetAttrValueForConvCNode(prim, node_proto)){
      MS_LOG(ERROR) << "Get Conv Cnode attr failed!";
      return nullptr;
    }

    // Relu -> ReLU
  }else if(node_proto.op_type() == "Relu" || node_proto.op_type() == "Reshape"){
    // node_proto.set_op_type("ReLU");
    if (node_proto.op_type() == "Relu") {
      node_type = "ReLU";
      prim = std::make_shared<ReLU>();
    }
    else {
      node_type = "Reshape";
      prim = std::make_shared<Reshape>();
      //prim = std::make_shared<PrimitiveC>(node_type);
    }
    prim->AddAttr("input_names", MakeValue<std::vector<string>>({"tensor", "shape"}));
    prim->AddAttr("output_names", MakeValue<string>("output"));
    prim = std::make_shared<PrimitiveC>(node_type);
    MS_EXCEPTION_IF_NULL(prim);
    prim->set_instance_name(node_type);

    // ONNX Relu Reshape 只有input和output，不需要对attribute进行处理
    // if (!OnnxGetAttrValueForReluCNode(prim, node_proto)){
    //  MS_LOG(ERROR) << "Get Relu Cnode attr failed!";
    //  return nullptr;
    //}
  }else if(node_proto.op_type() == "MaxPool"){
    // node_proto->set_op_type("MaxPool");
    node_type = "MaxPool";
    prim = std::make_shared<MaxPool>();
    //prim = std::make_shared<PrimitiveC>(node_type);
    MS_EXCEPTION_IF_NULL(prim);
    prim->set_instance_name(node_type);
    if (!OnnxGetAttrValueForMaxPoolCNode(prim, node_proto)){
      MS_LOG(ERROR) << "Get MaxPool Cnode attr failed!";
      return nullptr;
    }
  }else if(node_proto.op_type() == "Gemm"){
    // 存储matmul和biasadd的input abstract信息和infer后的output abstract信息
    AbstractBasePtrList matmul_absList;
    abstract::AbstractBasePtr matmul_outabs;

    AbstractBasePtrList biasadd_absList;
    abstract::AbstractBasePtr biasadd_outabs;

    // ONNX Gemm -> mindspore MatMul + BiasAdd
    std::string node_type_matmul = "MatMul";
    std::shared_ptr<PrimitiveC> prim_matmul;
    prim_matmul = std::make_shared<MatMul>();

    MS_EXCEPTION_IF_NULL(prim_matmul);
    prim_matmul->set_instance_name(node_type_matmul);

    if (!OnnxGetAttrValueForMatMulCNode(prim_matmul, node_proto)){
      MS_LOG(ERROR) << "Get MatMul Cnode attr failed!";
      return nullptr;
    }
    std::vector<AnfNodePtr> inputs_matmul;
    inputs_matmul.clear();
    inputs_matmul.push_back(NewValueNode(prim_matmul));

    // Gemm的前两个input是MatMul的input，Gemm的第三个input和MatMul的output是BiasAdd的input
    // Gemm的output变为BiasAdd的output

    // 构造MatMul CNode，只取Gemm的前两个input作为MatMul的input
    for (int i = 0; i < node_proto.input_size() - 1; ++i) {
      const std::string &input_matmul_name = node_proto.input(i);
      if (onnx_anfnode_build_map_.find(input_matmul_name) == onnx_anfnode_build_map_.end()) {
        MS_LOG(ERROR) << node_name << " input " << i << input_matmul_name << "can't find in nodes have parsed";
        return nullptr;
      }
      inputs_matmul.push_back(onnx_anfnode_build_map_[input_matmul_name]);
      // 添加input的abstract信息
      matmul_absList.emplace_back(onnx_anfnode_build_map_[input_matmul_name]->abstract());
    }
    CNodePtr cnode_ptr_matmul = outputFuncGraph->NewCNode(inputs_matmul);
    MS_EXCEPTION_IF_NULL(cnode_ptr_matmul);
    // 进行infershape，并将结果添加到output的abstract信息中
    matmul_outabs = prim_matmul->Infer(matmul_absList);
    cnode_ptr_matmul->set_abstract(matmul_outabs);

    onnx_anfnode_build_map_["matmul"] = cnode_ptr_matmul;
    DumpIR("MatMul", outputFuncGraph);

    // 构造BiasAdd CNode
    std::string node_type_biasadd = "BiasAdd";
    std::shared_ptr<PrimitiveC> prim_biasadd;
    prim_biasadd = std::make_shared<BiasAdd>();
    //prim_biasadd = std::make_shared<PrimitiveC>(node_type);
    MS_EXCEPTION_IF_NULL(prim_biasadd);
    prim_biasadd->set_instance_name(node_type_biasadd);
    // BiasAdd是否只需要input和output，不需要添加attribute信息？
    // ...

    std::vector<AnfNodePtr> inputs_biasadd;
    inputs_biasadd.clear();
    inputs_biasadd.push_back(NewValueNode(prim_biasadd));
    // BiasAdd CNode的第一个input是matmul的输出，第二个input是Gemm的第三个input

    inputs_biasadd.push_back(onnx_anfnode_build_map_["matmul"]);
    inputs_biasadd.push_back(onnx_anfnode_build_map_[node_proto.input(2)]);
    // 添加input的abstract信息
    biasadd_absList.emplace_back(onnx_anfnode_build_map_["matmul"]->abstract());
    biasadd_absList.emplace_back(onnx_anfnode_build_map_[node_proto.input(2)]->abstract());

    // BiasAdd的output 是Gemm的output
    CNodePtr cnode_ptr_biasadd = outputFuncGraph->NewCNode(inputs_biasadd);
    MS_EXCEPTION_IF_NULL(cnode_ptr_biasadd);
    // 进行infershape，并将结果添加到output的abstract信息中
    biasadd_outabs = prim_biasadd->Infer(biasadd_absList);
    cnode_ptr_biasadd->set_abstract(biasadd_outabs);

    // 以Gemm的output为input -> 以BiasAdd的output为input2
    onnx_anfnode_build_map_[node_name] = cnode_ptr_biasadd;
    DumpIR("BiasAdd", outputFuncGraph);

    // 将Gemm 映射为MatMul和BiasAdd后，直接将BiasAdd CNode返回，不再走下面的逻辑
    return cnode_ptr_biasadd;
  }

  std::vector<AnfNodePtr> inputs;
  inputs.clear();
  inputs.push_back(NewValueNode(prim));
  for (int i = 0; i < node_proto.input_size(); ++i) {
    const std::string &input_name = node_proto.input(i);
    if (onnx_anfnode_build_map_.find(input_name) == onnx_anfnode_build_map_.end()) {
      MS_LOG(ERROR) << node_name << " input " << i << input_name << "can't find in nodes have parsed";
      return nullptr;
    }
    inputs.push_back(onnx_anfnode_build_map_[input_name]);

    absList.emplace_back(onnx_anfnode_build_map_[input_name]->abstract());
  }
  CNodePtr cnode_ptr = outputFuncGraph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(cnode_ptr);

  outabs = prim->Infer(absList);
  cnode_ptr->set_abstract(outabs);

  // 将MaxPool多添加的属性删除掉
  if (node_proto.op_type() == "MaxPool")
  {
    prim->EraseAttr("kernel_size");
    prim->EraseAttr("stride");
    prim->EraseAttr("pad_mode");
    prim->EraseAttr("pad");
  }
  onnx_anfnode_build_map_[node_name] = cnode_ptr;

  DumpIR(node_type, outputFuncGraph);

  return cnode_ptr;
}


bool MSONNXModelProtoParser::OnnxBuildReturnForFuncGraph(const FuncGraphPtr &outputFuncGraph, const onnx::GraphProto &importProto,
                                                         const CNodePtr &cnode_ptr) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  MS_EXCEPTION_IF_NULL(cnode_ptr);
  std::vector<AnfNodePtr> inputs;
  if (importProto.output_size() > 1) {
    inputs.clear();
    inputs.push_back(NewValueNode(prim::kPrimMakeTuple));
    AbstractBasePtrList elem;
    for (int out_size = 0; out_size < importProto.output_size(); ++out_size) {
      const onnx::ValueInfoProto &output_node = importProto.output(out_size);
      const std::string &out_tuple = output_node.name();
      inputs.push_back(onnx_anfnode_build_map_[out_tuple]);
      elem.push_back(onnx_anfnode_build_map_[out_tuple]->abstract());
    }
    auto maketuple_ptr = outputFuncGraph->NewCNode(inputs);
    maketuple_ptr->set_abstract(std::make_shared<abstract::AbstractTuple>(elem));
    inputs.clear();
    inputs.push_back(NewValueNode(prim::kPrimReturn));
    inputs.push_back(maketuple_ptr);
    auto return_node = outputFuncGraph->NewCNode(inputs);
    MS_EXCEPTION_IF_NULL(return_node);
    outputFuncGraph->set_return(return_node);
    MS_LOG(INFO) << "Construct funcgraph finined, all success.";
  } else {
    const onnx::ValueInfoProto &output_node = importProto.output(0);
    const onnx::TypeProto &output_typeproto = output_node.type();
    ShapeVector output_shape;
    for (int i = 0; i < output_typeproto.tensor_type().shape().dim_size(); ++i) {
      output_shape.push_back(output_typeproto.tensor_type().shape().dim(i).dim_value());
    }
    inputs.clear();


    tensor::TensorPtr tensor_info =
      std::make_shared<tensor::Tensor>(kDefaultValueSwitchMap[output_typeproto.tensor_type().elem_type()], output_shape);
    MS_EXCEPTION_IF_NULL(tensor_info);
    auto tensor_abstract = tensor_info->ToAbstract();
    MS_EXCEPTION_IF_NULL(tensor_abstract);
    cnode_ptr->set_abstract(tensor_abstract);


    inputs.push_back(NewValueNode(prim::kPrimReturn));
    inputs.push_back(cnode_ptr);

    DumpIR("a", outputFuncGraph);
    auto return_node = outputFuncGraph->NewCNode(inputs);

    DumpIR("b", outputFuncGraph);
    MS_EXCEPTION_IF_NULL(return_node);
    outputFuncGraph->set_return(return_node);
    DumpIR("c", outputFuncGraph);
    MS_LOG(INFO) << "Construct funcgraph finined, all success!";
  }
  return true;
}


// NC
bool MSONNXModelProtoParser::OnnxImportNodesForGraph(const FuncGraphPtr &outputFuncGraph, const onnx::GraphProto &importProto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  MS_LOG(INFO) << "The CNode size : " << importProto.node_size();
  CNodePtr cnode_ptr = nullptr;
  for (int i = 0; i < importProto.node_size(); ++i) {

    const onnx::NodeProto &node_proto = importProto.node(i);
    const std::string &node_type = node_proto.op_type();
    // Constant
    if (node_type == kConstantValueNode) {
      if (!OnnxBuildValueNodeForFuncGraph(node_proto)) {
        MS_LOG(ERROR) << "Build ValueNode for funcgraph fail at index: " << i;
        return false;
      }
      std::cout << i;
      std::cout << "Import Constant Value Node Success!" << std::endl;
      continue;
    }

    // std::cout << importProto.node_size() << std::endl;
    // string s = std::to_string(i);
    // DumpIR(s, outputFuncGraph);
    std::cout << i;
    std::cout << node_proto.op_type() <<std::endl;

    cnode_ptr = OnnxBuildCNodeForFuncGraph(outputFuncGraph, node_proto);
    if (cnode_ptr == nullptr) {
      std::cout << "Build CNode for funcgraph fail at index: : " << i << std::endl;

      MS_LOG(ERROR) << "Build CNode for funcgraph fail at index: : " << i;
      return false;
    }
  }

  OnnxBuildReturnForFuncGraph(outputFuncGraph, importProto, cnode_ptr);
  return true;
}



// 将存储cnode infer shape的value_info中的信息存储到onnx_cnode_shape_map_中
/*
bool MSONNXModelProtoParser::OnnxSaveCnodeInferShape(const onnx::GraphProto &importProto){
  for(int i = 0; i < importProto.value_info_size(); ++i)
  {
    const onnx::ValueInfoProto &value_info_proto = importProto.value_info(i);
    onnx_cnode_shape_map_[value_info_proto.name()] = value_info_proto.type();
    if (i == importProto.value_info_size() - 1){
      std::cout << "Onnx Save Cnode Infer Shape Success!" << std::endl;
    }
  }
  return true;
}
*/



// AC
bool MSONNXModelProtoParser::OnnxBuildFuncGraph(const FuncGraphPtr &outputFuncGraph, const onnx::GraphProto &importProto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  GraphDebugInfoPtr debug_info_ptr = outputFuncGraph->debug_info();
  MS_EXCEPTION_IF_NULL(debug_info_ptr);
  // 设置graph的name
  if (importProto.has_name()) {
    debug_info_ptr->set_name(importProto.name());
  } else {
    MS_LOG(ERROR) << "FuncGraph under converting has not name!";
  }

  //if (!OnnxSaveCnodeInferShape(importProto)){
    //return false;
  //}

  // 处理parameter
  if (!OnnxImportParametersForGraph(outputFuncGraph, importProto)) {
    return false;
  }

  DumpIR("Lenet_ONNX_para", outputFuncGraph);


  std::cout << "Parameters Build success!" << std::endl;

  // 处理CNode
  return OnnxImportNodesForGraph(outputFuncGraph, importProto);
}


// NC
bool MSONNXModelProtoParser::MSONNXParseModelConfigureInfo(const onnx::ModelProto &model_proto){
  // ir_version

  std::cout << "ONNX Configure start!";
  if (!model_proto.has_ir_version()) {
    MS_LOG(ERROR) << "Parse ir version from pb file failed!";
    return false;
  }
  ir_version_ = model_proto.ir_version();
  MS_LOG(INFO) << "ir_version :" << ir_version_;

  // producer_name
  if (!model_proto.has_producer_name()) {
    MS_LOG(ERROR) << "Parse model producer name from pb file failed!";
    return false;
  }
  producer_name_ = model_proto.producer_name();
  MS_LOG(INFO) << "producer_name :" << producer_name_;

  // producer_version
  if (!model_proto.has_producer_version()) {
    MS_LOG(ERROR) << "Parse producer version from pb file failed!";
    return false;
  }
  producer_version_ = model_proto.producer_version();
  MS_LOG(INFO) << "producer_version :" << producer_version_;

  // opset_import version待处理
  // ...
  /*
  if (!model_proto.opset_import().has_version()) {
    MS_LOG(ERROR) << "Parse opset import version from pb file failed!";
    return false;
  }
  */
  // opset_import_version_= model_proto.opset_import().version();
  // MS_LOG(INFO) << "opset_import version:" << opset_import_version_;

  std::cout << "ONNX Configure success!";

  return true;
}

// AC
FuncGraphPtr MSONNXModelProtoParser::OnnxParse(const onnx::ModelProto &model_proto) {
  FuncGraphPtr dstGraph = std::make_shared<FuncGraph>();
  MS_EXCEPTION_IF_NULL(dstGraph);

  std::cout << "Start Parsing!" << std::endl;

  // ONNX ModelProto Configure
  if (!MSONNXParseModelConfigureInfo(model_proto)) {
    MS_LOG(ERROR) << "ONNX Parse configuration info for pb file failed!";
  }

  std::cout << "ONNX Parse configuration success!" << std::endl;

  const onnx::GraphProto &graphBuild = model_proto.graph();

  // ONNX -> ANFIR
  if (!OnnxBuildFuncGraph(dstGraph, graphBuild)) {
    MS_LOG(ERROR) << "ONNX Build funcgraph failed!";
    return nullptr;
  }

  std::cout << "ONNX Build funcgraph success!" << std::endl;

  MS_LOG(INFO) << "ONNX Parse pb to build FuncGraph Success!";
  DumpIR("Lenet_ONNX", dstGraph);

  std::cout << "ONNX Dump funcgraph success!" << std::endl;
  return dstGraph;
}

}  // namespace mindspore