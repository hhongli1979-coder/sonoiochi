//
// Created by hgq on 2020/7/13.
//

#ifndef LITE_IMPORT_FROM_META_GRAPH_H
#define LITE_IMPORT_FROM_META_GRAPH_H

#include <utility>

#include "schema/inner/model_generated.h"
#include "src/anf_importer/anf_importer.h"

namespace mindspore::lite {
class AnfImporterFromMetaGraphT : public AnfImporter {
 public:
  explicit AnfImporterFromMetaGraphT(schema::MetaGraphT *meta_graph, FuncGraphPtr func_graph)
      : meta_graph_(meta_graph), func_graph_(std::move(func_graph)){};

  ~AnfImporterFromMetaGraphT() override = default;

  FuncGraphPtr GetResult() override;

 private:
  void ConverterConstTensor() override;

  int ConverterCNode() override;

  void AddReturnCNode() override;

  schema::Primitive *PackPrimitive(schema::PrimitiveT *primitiveT);

 private:
  schema::MetaGraphT *meta_graph_;
  FuncGraphPtr func_graph_;
};
}  // namespace mindspore::lite

#endif  // LITE_IMPORT_FROM_META_GRAPH_H
