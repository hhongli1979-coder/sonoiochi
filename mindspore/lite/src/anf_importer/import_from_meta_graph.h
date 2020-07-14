//
// Created by hgq on 2020/7/13.
//

#ifndef LITE_IMPORT_FROM_META_GRAPH_H
#define LITE_IMPORT_FROM_META_GRAPH_H

#include "src/train/model_impl.h"
#include "schema/model_generated.h"
#include "src/anf_importer/anf_importer.h"

namespace mindspore::lite {
class AnfImporterFromMetaGraph : public AnfImporter {
 public:
  explicit AnfImporterFromMetaGraph(std::shared_ptr<ModelImpl> model) : model(model) {};

  ~AnfImporterFromMetaGraph() override = default;

  FuncGraphPtr GetResult() override;

 private:
  void ConverterConstTensor() override;

  int ConverterCNode() override;

  void AddReturnCNode() override;

 private:
  std::shared_ptr<ModelImpl> model = nullptr;
};
}

#endif  // LITE_IMPORT_FROM_META_GRAPH_H
