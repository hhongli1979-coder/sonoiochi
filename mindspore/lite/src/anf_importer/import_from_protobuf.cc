

#include <fcntl.h>
#include <fstream>
#include <unistd.h>
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "import_from_protobuf.h"
#include "include/errorcode.h"

namespace mindspore::lite {
void AnfImporterFromProtobuf::ConverterConstTensor() {
  MS_EXCEPTION_IF_NULL(func_graph_);
//  for (size_t i = 0; i < meta_graph_->allTensors.size(); i++) {
//    auto &tensor = meta_graph_->allTensors.at(i);
//    MS_EXCEPTION_IF_NULL(tensor);
//    if (tensor->nodeType != schema::NodeType_ValueNode) {
//      continue;
//    }
//    MS_ASSERT(tensor->dims() != nullptr);
//    auto parameter = func_graph_->add_parameter();
//    std::vector<int> shape;
//    for (int &dim : tensor->dims) {
//      shape.push_back(dim);
//    }
//    auto type_id = static_cast<TypeId>(tensor->dataType);
//    auto abstractBase = std::make_shared<abstract::AbstractBase>();
//    abstractBase->set_type(std::make_shared<Type>(type_id));
//    abstractBase->set_shape(std::make_shared<abstract::Shape>(shape));
//    parameter->set_abstract(abstractBase);
//
//    ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
//    MS_EXCEPTION_IF_NULL(param_value);
//    param_value->set_tensor_shape(shape);
//    param_value->set_tensor_type(type_id);
//    if (!tensor->data.empty()) {
//      auto size = tensor->data.size();
//      char *tensor_data = new char[size]();
//      std::memcpy(tensor_data, tensor->data.data(), size);
//      MS_EXCEPTION_IF_NULL(tensor_data);
//      param_value->set_tensor_addr(tensor_data);
//      param_value->set_tensor_size(size);
//    }
//    parameter->set_default_param(param_value);
//    AddNode(i, parameter);
//  }
}

int AnfImporterFromProtobuf::ConverterCNode() {
//  MS_EXCEPTION_IF_NULL(func_graph_);
//  auto cNodes = meta_graph_->nodes;
//  for (size_t i = 0; i < cNodes.size(); i++) {
//    auto &cNode = cNodes.at(i);
//    MS_EXCEPTION_IF_NULL(cNode);
//    // todo hangangqiang support multi-output
//    auto tensor_id = cNode->outputIndex.front();
//    if (GetNode(tensor_id)) {
//      continue;
//    }
//    auto primitive = PackPrimitive(cNode->primitive.get());
//    if (primitive == nullptr) {
//      MS_LOG(ERROR) << "CreatePrimitive return nullptr";
//      return RET_ERROR;
//    }
//    auto prim =
//      std::make_shared<PrimitiveValue>(lite::Primitive::CreatePrimitive(primitive));
//    // delete primitive;
//
//    auto value_node = NewValueNode(prim);
//    AddNode(tensor_id, value_node);
//
//    std::vector<AnfNodePtr> op_inputs = {value_node};
//    for (size_t j = 0; j < cNode->inputIndex.size(); j++) {
//      auto node = GetNode(cNode->inputIndex.at(j));
//      if (nullptr == node) {
//        MS_LOG(ERROR) << "Can't find input node.";
//        return RET_ERROR;
//      }
//      // todo: CheckInputNodeType, the first node should be op;
//      op_inputs.push_back(node);
//    }
//    auto cnode = func_graph_->NewCNode(op_inputs);
//    cnode->set_fullname_with_scope(cNode->name);
//    AddNode(tensor_id, cnode);
//  }
//  return RET_OK;
}

void AnfImporterFromProtobuf::AddReturnCNode() {
//  MS_EXCEPTION_IF_NULL(func_graph_);
//  std::vector<AnfNodePtr> op_inputs;
//  auto value_node = NewValueNode(prim::kPrimReturn);
//  op_inputs.push_back(value_node);
//  // todo hangangqiang support multi-output
//  auto tensor_id = meta_graph_->outputIndex.front();
//  op_inputs.push_back(GetNode(tensor_id));
//  auto cnode = func_graph_->NewCNode(op_inputs);
//  cnode->set_fullname_with_scope("return");
//  func_graph_->set_return(cnode);
}

onnx::ModelProto *AnfImporterFromProtobuf::ReadOnnxFromBinary(const std::string &model_path) {
  std::unique_ptr<char> onnx_file(new (std::nothrow) char[PATH_MAX]{0});
  int fd = open(onnx_file.get(), O_RDONLY);
  google::protobuf::io::FileInputStream input(fd);
  google::protobuf::io::CodedInputStream code_input(&input);
  code_input.SetTotalBytesLimit(INT_MAX, 536870912);
  auto onnx_model = new onnx::ModelProto;
  bool ret = onnx_model->ParseFromCodedStream(&code_input);
  if (!ret) {
    MS_LOG(ERROR) << "load onnx file failed";
    delete onnx_model;
    return nullptr;
  }
  (void)close(fd);
  MS_LOG(INFO) << "enter ReadProtoFromBinary success!" << std::endl;
  return onnx_model;
}

FuncGraphPtr AnfImporterFromProtobuf::GetResult() { return this->func_graph_; }
}
