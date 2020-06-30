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

#include <iostream>
#include <memory>
#include "tests/ut/cpp/common/common_test.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/src/executor.h"
#include "mindspore/lite/schema/inner/ms_generated.h"
#include "mindspore/lite/schema/inner/op_generated.h"
#include "mindspore/lite/src/fb_to_anf/minnie_build_graph.h"
#include "tools/lite/common/file_utils.h"

namespace mindspore {
class TestGraph : public UT::Common {
 public:
  TestGraph() {}
};

TEST_F(TestGraph, LoadGraph) {
  auto msGraph = std::make_shared<lite::GraphDefT>();
  msGraph->name = "graph";
  auto msSubgraph = std::make_unique<lite::SubGraphDefT>();
  msSubgraph->name = "subGraph";

  auto node = std::make_unique<lite::OpDefT>();
  node->inputIndex = {0, 1};
  node->outputIndex = {2};
  node->attr.type = lite::OpT_Conv2D;
  auto attr = new lite::Conv2DT;
  attr->padMode = lite::PadMode_SAME;
  attr->channelIn = 1;
  attr->channelOut = 1;
  attr->format = lite::Format_NHWC;
  attr->strideH = 1;
  attr->strideW = 1;
  attr->kernelH = 2;
  attr->kernelW = 2;

  node->attr.value = attr;
  node->name = "Conv2D";
  node->fmkType = lite::FmkType_CAFFE;
  msSubgraph->nodes.emplace_back(std::move(node));

  msSubgraph->inputIndex = {0};
  msSubgraph->outputIndex = {2};
  MS_LOG(ERROR) << "OutData";

  auto input0 = std::make_unique<lite::TensorDefT>();
  input0->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  input0->format = lite::Format_NCHW;
  input0->dataType = TypeId::kNumberTypeFloat;
  input0->dims = {1, 1, 5, 5};
  input0->data.resize(sizeof(float) * 25);
  std::vector<float> input_data = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5};
  memcpy(input0->data.data(), input_data.data(), sizeof(int) * 25);
  input0->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(input0));

  auto weight = std::make_unique<lite::TensorDefT>();
  weight->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  weight->format = lite::Format_KHWC;
  weight->dataType = TypeId::kNumberTypeFloat;
  weight->dims = {1, 2, 2, 1};
  weight->data.resize(sizeof(float) * 4);
  std::vector<float> weight_data = {1, 2, 3, 4};
  memcpy(weight->data.data(), weight_data.data(), sizeof(int) * 4);
  weight->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(weight));

  auto output = std::make_unique<lite::TensorDefT>();
  output->refCount = 0;
  output->format = lite::Format_NCHW;
  output->dims = {1, 1, 5, 5};
  output->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(output));
  msGraph->subgraphs.emplace_back(std::move(msSubgraph));

  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = lite::GraphDef::Pack(builder, msGraph.get());
  builder.Finish(offset);
  auto *content = builder.GetBufferPointer();

  auto graphDef = lite::GetGraphDef(content);
  lite::MinnieBuildGraph minnieBuildGraph;
  auto anfGraph = minnieBuildGraph.Build(graphDef);
}
}  // namespace mindspore
