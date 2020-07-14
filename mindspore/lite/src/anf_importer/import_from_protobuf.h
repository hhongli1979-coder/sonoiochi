

#ifndef LITE_IMPORT_FROM_PROTOBUF_H
#define LITE_IMPORT_FROM_PROTOBUF_H

#include <utility>

#include "tools/converter/proto/onnx.pb.h"
#include "src/anf_importer/anf_importer.h"

namespace mindspore::lite {
class AnfImporterFromProtobuf : public AnfImporter {
 public:
  explicit AnfImporterFromProtobuf(onnx::ModelProto *onnx_model, FuncGraphPtr func_graph)
  : onnx_model_(onnx_model), func_graph_(std::move(func_graph)) {};

  ~AnfImporterFromProtobuf() override = default;

  static onnx::ModelProto *ReadOnnxFromBinary(const std::string &model_path);

  FuncGraphPtr GetResult() override;

  int Import() override;

 private:
  void ConverterConstTensor() override {};
  int ConverterCNode() override {};
  void AddReturnCNode() override {};
  bool ParseModelConfigureInfo(const onnx::ModelProto &model_proto);
  bool BuildFuncGraph(const FuncGraphPtr &outputFuncGraph,
                      const onnx::GraphProto &importProto);
  bool ImportParametersForGraph(const FuncGraphPtr &outputFuncGraph,
                                const onnx::GraphProto &importProto);
  bool ImportNodesForGraph(const FuncGraphPtr &outputFuncGraph,
                           const onnx::GraphProto &importProto);
  bool BuildParameterForFuncGraph(const ParameterPtr &node,
                                  const onnx::ValueInfoProto &value_proto);
  CNodePtr BuildCNodeForFuncGraph(const FuncGraphPtr &outputFuncGraph,
                                  const onnx::NodeProto &node_proto);
  bool BuildReturnForFuncGraph(const FuncGraphPtr &outputFuncGraph,
                               const onnx::GraphProto &importProto,
                               const CNodePtr &cnode_ptr);
  bool GetAttrValueForCNode(const PrimitivePtr &prim,
                            const onnx::AttributeProto &attr_proto);
  bool ObtainCNodeAttrInTypeForm(const PrimitivePtr &prim,
                                 const std::string &attr_name,
                                 const onnx::TensorProto &attr_tensor);
  bool ObtainCNodeAttrInScalarForm(const PrimitivePtr &prim,
                                   const std::string &attr_name,
                                   const onnx::TensorProto &attr_tensor);
  bool ObtainCNodeAttrInTensorForm(const PrimitivePtr &prim,
                                   const std::string &attr_name,
                                   const onnx::TensorProto &attr_tensor);
  bool BuildValueNodeForFuncGraph(const onnx::NodeProto &node_proto);
  bool ObtainValueNodeInTensorForm(const std::string &value_node_name,
                                   const onnx::TensorProto &attr_tensor);

  bool ObtainValueNodeInScalarForm(const std::string &value_node_name,
                                   const onnx::TensorProto &attr_tensor);
  bool GetAttrValueForValueNode(const std::string &ref_attr_name,
                                const std::string &value_node_name,
                                const onnx::TensorProto &attr_tensor);
  bool ObtainValueNodeInTypeForm(const std::string &value_node_name,
                                 const onnx::TensorProto &attr_tensor);
  AbstractBasePtr GetAbstractForCNode(const onnx::AttributeProto &attr_proto);

 private:
  std::string producer_name_;
  int model_version_;
  int ir_version_{};
  int opset_version_{};
  std::unordered_map<std::string, AnfNodePtr> anfnode_build_map_;
  std::map<std::string, onnx::TensorProto> default_para_map_;
  onnx::ModelProto *onnx_model_;
  FuncGraphPtr func_graph_;
};
}  // namespace mindspore::lite

#endif  // LITE_IMPORT_FROM_PROTOBUF_H
