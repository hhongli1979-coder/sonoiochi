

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

 private:
  void ConverterConstTensor() override;

  int ConverterCNode() override;

  void AddReturnCNode() override;

 private:
  onnx::ModelProto *onnx_model_;
  FuncGraphPtr func_graph_;
};
}  // namespace mindspore::lite

#endif  // LITE_IMPORT_FROM_PROTOBUF_H
