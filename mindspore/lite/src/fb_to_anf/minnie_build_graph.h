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

#ifndef MINDSPORE_CCSRC_IR_MINNIE_BUILD_GRAPH_H_
#define MINDSPORE_CCSRC_IR_MINNIE_BUILD_GRAPH_H_

#include "ir/func_graph.h"
#include "ir/anf.h"
#include "ir/base.h"
#include "mindspore/lite/schema/anf_ir_generated.h"

namespace mindspore::lite {

enum AnfNodeType { CNODE, PARAMETER_NODE, VALUE_NODE };

typedef PrimitivePtr (*VNodeConverter)(const OpDef *);
class MinnieBuildGraph {
 public:
  MinnieBuildGraph();
  ~MinnieBuildGraph();

  FuncGraph *CreateFromBuf(const char *buf, size_t size);
  FuncGraph *CreateFromMetaGraph(const schema::MetaGraph *graph);

 private:
  FuncGraph *Build(const schema::MetaGraph *meta_graph);
  //  void FbTest(const GraphDef *graph_def);
  //  void ConverterIndex(const flatbuffers::Vector<unsigned int> *src_index, std::vector<unsigned int> *dst_index);
  //  void ConverterNodeType(NodeType src, AnfNodeType &dst);
  //  void ConverterFormat(const TensorDef *tensordef, std::string &format);
  //  void ConverterTensor(const TensorDef *tensordef, ParameterPtr param);
  //  PrimitivePtr ConverterOperatorAttr(const OpDef *nodedef);
  //  AnfNodePtr GetNode(int tensor_id);
  //  void AddNode(int tensor_id, AnfNodePtr node);
  //
 private:
  //  std::unordered_map<int, AnfNodePtr> nodes_;
  //  std::unordered_map<std::string, VNodeConverter> vnodeConverters;
  FuncGraph *anf_graph_;
};

FuncGraph *RunBuildAnfGraph(const char *buf, size_t size);
}  // namespace mindspore::lite

#endif  // MINDSPORE_CCSRC_IR_MINNIE_BUILD_GRAPH_H_
