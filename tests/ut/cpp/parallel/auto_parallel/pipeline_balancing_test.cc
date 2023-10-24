/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "common/common_test.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "frontend/parallel/step_parallel.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "common/py_func_graph_fetcher.h"
#include "include/common/debug/draw.h"
#include "frontend/operator/ops.h"
#include "include/common/utils/convert_utils_py.h"
#include "utils/ms_context.h"
#include "frontend/parallel/auto_parallel/rec_core/pipeline_balancing.h"

using namespace pybind11::literals;

namespace mindspore {
namespace parallel {
class TestPipelineBalancing : public UT::Common {
 public:
  TestPipelineBalancing() {}
};

FuncGraphManagerPtr MakeManagerPangu(int64_t nb_transformer_layer = 3) {
  std::vector<FuncGraphPtr> func_graphs;
  // Init for predefined func graphs
  FuncGraphPtr func_graph = std::make_shared<FuncGraph>();
  func_graph->set_stage(0);
  func_graph->debug_info()->set_name("PanGuHead");
  func_graphs.push_back(func_graph);

  func_graph = std::make_shared<FuncGraph>();
  func_graph->set_stage(0);
  func_graph->debug_info()->set_name("LayerNorm");
  func_graphs.push_back(func_graph);

  func_graph = std::make_shared<FuncGraph>();
  func_graph->set_stage(0);
  func_graph->debug_info()->set_name("VocabEmbeddingLayer");
  func_graphs.push_back(func_graph);

  func_graph = std::make_shared<FuncGraph>();
  func_graph->set_stage(0);
  func_graph->debug_info()->set_name("EmbeddingLayer");
  func_graphs.push_back(func_graph);

  func_graph = std::make_shared<FuncGraph>();
  func_graph->set_stage(0);
  func_graph->debug_info()->set_name("TopQueryLayer");
  func_graphs.push_back(func_graph);

  for (int64_t iter = 0; iter < nb_transformer_layer; iter++) {
    func_graph = std::make_shared<FuncGraph>();
    func_graph->set_stage(0);
    func_graph->debug_info()->set_name("TransformerEncoderLayer" + iter);
    func_graphs.push_back(func_graph);
  }
  FuncGraphManagerPtr manager = std::make_shared<FuncGraphManager>(func_graphs, true);
  manager->Init();
  return manager;
}

/// Feature: test PipelineBalancing in auto parallel.
/// Description: Using PipelineBalancing for 2 stage with 4 transformer layers (including 1 top_query_layer)
/// Expectation: success.
TEST_F(TestPipelineBalancing, test_pipeline_balancing) {
  FuncGraphManagerPtr manager = MakeManagerPangu(3);
  std::vector<FuncGraphPtr> graphs;
  for (auto &fg : manager->func_graphs()) {
    graphs.push_back(fg);
  }

  std::map<std::string, std::int32_t> predefinedCell_position;
  auto predefinedCellPositionPtr = std::make_shared<std::map<std::string, std::int32_t>>(predefinedCell_position);

  (*predefinedCellPositionPtr)["PanGuHead"] = -1;
  (*predefinedCellPositionPtr)["LayerNorm"] = -1;
  (*predefinedCellPositionPtr)["VocabEmbeddingLayer"] = -1;
  (*predefinedCellPositionPtr)["EmbeddingLayer"] = 0;
  (*predefinedCellPositionPtr)["TopQueryLayer"] = -1;
  std::map<std::string, double> cell_profiling_cost;
  auto cellProfilingCostPtr = std::make_shared<std::map<std::string, double>>(cell_profiling_cost);
  (*cellProfilingCostPtr)["PanGuHead"] = 0.8;
  (*cellProfilingCostPtr)["LayerNorm"] = 0;
  (*cellProfilingCostPtr)["VocabEmbeddingLayer"] = 0.03;
  (*cellProfilingCostPtr)["EmbeddingLayer"] = 0.6;
  (*cellProfilingCostPtr)["TopQueryLayer"] = 17.83;
  (*cellProfilingCostPtr)["TransformerEncoderLayer"] = 5.5;

  mindspore::parallel::PipelineBalancing(manager, predefinedCellPositionPtr, cellProfilingCostPtr, 2);

  ASSERT_EQ(graphs[0]->stage(), 1);
  ASSERT_EQ(graphs[1]->stage(), 1);
  ASSERT_EQ(graphs[2]->stage(), 1);
  ASSERT_EQ(graphs[3]->stage(), 0);
  ASSERT_EQ(graphs[4]->stage(), 1);
  ASSERT_EQ(graphs[5]->stage(), 0);
  ASSERT_EQ(graphs[6]->stage(), 0);
  ASSERT_EQ(graphs[7]->stage(), 0);
}
}  // namespace parallel
}  // namespace mindspore
