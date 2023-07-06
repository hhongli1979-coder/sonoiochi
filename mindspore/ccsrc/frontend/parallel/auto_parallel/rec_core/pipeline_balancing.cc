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

#include <iostream>
#include <sstream>
#include <cmath>
#include "ir/func_graph.h"
#include "include/common/utils/parallel_context.h"
#include "frontend/parallel/auto_parallel/rec_core/pipeline_balancing.h"
#include "frontend/parallel/pipeline_transformer/pipeline_transformer.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/other_ops.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace parallel {
std::string GraphToStr(const FuncGraphPtr &graph) {
  std::ostringstream oss;
  oss << graph->ToString() << " (stage:" << graph->stage() << ", nodes: " << graph->value_nodes().size() << ")";
  return oss.str();
}

int GetStageNum() { return parallel::ParallelContext::GetInstance()->pipeline_stage_split_num(); }

void InitStageWeight(const std::shared_ptr<std::vector<double>> &stageWeightPtr, int stageNum) {
  for (int i = 0; i < stageNum; i++) {
    (*stageWeightPtr).push_back(0.0);
  }
}

void PredefinedPartition(const FuncGraphPtr &graph, const std::shared_ptr<std::vector<double>> &stageWeightPtr,
                         const std::shared_ptr<std::map<std::string, std::int32_t>> &predefinedCellPositionPtr,
                         const std::shared_ptr<std::map<std::string, double>> &cellProfilingCostPtr,
                         double totalProfilingCost, int stageNum) {
  MS_EXCEPTION_IF_NULL(graph);
  int32_t targetStage;
  double targetCost;
  for (auto it : *predefinedCellPositionPtr) {
    if (graph->ToString().find(it.first) != std::string::npos) {
      targetStage = (*predefinedCellPositionPtr)[it.first];
      if (targetStage == -1) {
        targetStage = stageNum - 1;
      }
      targetCost = (*cellProfilingCostPtr)[it.first];
      graph->set_stage(targetStage);
      if (totalProfilingCost == 0) {
        MS_LOG(EXCEPTION) << "totalProfilingCost of Pipeline = 0, please check your Pipeline Balancing config file"
                          << std::endl;
      }
      (*stageWeightPtr)[targetStage] += static_cast<double>(targetCost / totalProfilingCost);
    }
  }
}

void AutoAdjustedPartition(const FuncGraphPtr &graph, const std::shared_ptr<std::vector<double>> &stageWeightPtr,
                           double weightCeiling, const std::shared_ptr<int> &currStagePtr,
                           const std::shared_ptr<std::map<std::string, double>> &cellProfilingCostPtr,
                           double totalProfilingCost, int stageNum) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(currStagePtr);
  double targetCost;
  double currAddingWeight = 0.0;
  for (auto it : *cellProfilingCostPtr) {
    if (graph->ToString().find(it.first) != std::string::npos) {
      targetCost = (*cellProfilingCostPtr)[it.first];
      if (totalProfilingCost == 0) {
        MS_LOG(EXCEPTION) << "totalProfilingCost of Pipeline = 0, please check your Pipeline Balancing config file"
                          << std::endl;
      }
      currAddingWeight = static_cast<double>(targetCost / totalProfilingCost);
    }
  }
  if (((*stageWeightPtr)[*currStagePtr] < weightCeiling)) {
    graph->set_stage(*currStagePtr);
    (*stageWeightPtr)[*currStagePtr] += currAddingWeight;
  } else {
    if (*currStagePtr < stageNum - 1) {
      *currStagePtr += 1;
      graph->set_stage(*currStagePtr);
      (*stageWeightPtr)[*currStagePtr] += currAddingWeight;
    } else {
      graph->set_stage(*currStagePtr);
      (*stageWeightPtr)[*currStagePtr] += currAddingWeight;
    }
  }
}

void PipelineBalancingPartition(const std::vector<FuncGraphPtr> &graphs,
                                const std::shared_ptr<std::vector<double>> &stageWeightPtr,
                                const std::shared_ptr<std::map<std::string, std::int32_t>> &predefinedCellPositionPtr,
                                const std::shared_ptr<std::map<std::string, double>> &cellProfilingCostPtr,
                                double totalProfilingCost, int stageNum) {
  MS_EXCEPTION_IF_NULL(stageWeightPtr);
  int curr_stage = 0;
  auto currStagePtr = std::make_shared<int>(curr_stage);
  if (stageNum == 0) {
    MS_LOG(EXCEPTION) << "The number of stage = 0, please check your configuration" << std::endl;
  }
  double weightCeiling = 1 / static_cast<double>(stageNum);
  for (auto &graph : graphs) {
    for (auto it : *predefinedCellPositionPtr) {
      if (graph->ToString().find(it.first) != std::string::npos) {
        PredefinedPartition(graph, stageWeightPtr, predefinedCellPositionPtr, cellProfilingCostPtr, totalProfilingCost,
                            stageNum);
      }
    }
  }
  for (auto graph : graphs) {
    bool isPredefinedCell = false;
    for (auto it : *predefinedCellPositionPtr) {
      if (graph->ToString().find(it.first) != std::string::npos) {
        isPredefinedCell = true;
      }
    }
    if (isPredefinedCell == false) {
      AutoAdjustedPartition(graph, stageWeightPtr, weightCeiling, currStagePtr, cellProfilingCostPtr,
                            totalProfilingCost, stageNum);
    }
  }
}

double CalculateTotalProfilingCost(const std::vector<FuncGraphPtr> &graphs,
                                   const std::shared_ptr<std::map<std::string, double>> &cellProfilingCostPtr) {
  double total_cost = 0.0;
  for (auto &graph : graphs) {
    for (auto it : *cellProfilingCostPtr) {
      if (graph->ToString().find(it.first) != std::string::npos) {
        total_cost += it.second;
      }
    }
  }
  return total_cost;
}

Status LoadPipelineConfigFromJson(const std::string &jsonPath,
                                  const std::shared_ptr<std::map<std::string, std::int32_t>> &predefinedCellPositionPtr,
                                  const std::shared_ptr<std::map<std::string, double>> &cellProfilingCostPtr) {
  MS_EXCEPTION_IF_NULL(predefinedCellPositionPtr);
  MS_EXCEPTION_IF_NULL(cellProfilingCostPtr);
  std::fstream input(jsonPath, std::ios::in);
  nlohmann::json pipelineConifg;
  input >> pipelineConifg;
  for (const auto &PredefinedCell : pipelineConifg.at("PredefinedCells").items()) {
    auto nodeName = PredefinedCell.key();
    auto position = PredefinedCell.value();
    (*predefinedCellPositionPtr)[nodeName] = position;
    MS_LOG(INFO) << "\n Loading cell name is " << nodeName << " stage is" << position << std::endl;
  }
  for (const auto &Cell : pipelineConifg.at("CellsWithProfilingCost").items()) {
    auto nodeName = Cell.key();
    auto cost = Cell.value();
    if (nodeName.find("LayerNorm") != std::string::npos) {
      cost = 0;
    }
    (*cellProfilingCostPtr)[nodeName] = cost;
  }
  input.close();
  return SUCCESS;
}

void PipelineBalancing(const FuncGraphManagerPtr &manager,
                       const std::shared_ptr<std::map<std::string, std::int32_t>> &predefinedCellPositionPtr,
                       const std::shared_ptr<std::map<std::string, double>> &cellProfilingCostPtr, int stageNum) {
  MS_EXCEPTION_IF_NULL(predefinedCellPositionPtr);
  MS_EXCEPTION_IF_NULL(cellProfilingCostPtr);
  std::vector<double> stage_weight;
  auto stageWeightPtr = std::make_shared<std::vector<double>>(stage_weight);
  InitStageWeight(stageWeightPtr, stageNum);
  std::vector<FuncGraphPtr> graphs;
  for (auto &fg : manager->func_graphs()) {
    if (fg->stage() == -1) {
      continue;
    }
    graphs.push_back(fg);
  }
  double totalProfilingCost = CalculateTotalProfilingCost(graphs, cellProfilingCostPtr);
  PipelineBalancingPartition(graphs, stageWeightPtr, predefinedCellPositionPtr, cellProfilingCostPtr,
                             totalProfilingCost, stageNum);
  for (auto &graph : graphs) {
    MS_LOG(INFO) << "\n After balancing graph id is  " << GraphToStr(graph) << graph->stage() << std::endl;
  }
}

void PipelineBalancingStep(const FuncGraphManagerPtr &manager) {
  MS_EXCEPTION_IF_NULL(manager);
  MS_LOG(INFO) << "\n Entering PipelineBalancing Step" << std::endl;
  int stageNum = GetStageNum();
  std::map<std::string, std::int32_t> predefinedCellPosition;
  auto predefinedCellPositionPtr = std::make_shared<std::map<std::string, std::int32_t>>(predefinedCellPosition);
  std::map<std::string, double> cellProfilingCost;
  auto cellProfilingCostPtr = std::make_shared<std::map<std::string, double>>(cellProfilingCost);
  MS_LOG(INFO) << "config path = " << CostModelContext::GetInstance()->pipeline_balancing_config_file() << std::endl;
  if (LoadPipelineConfigFromJson(CostModelContext::GetInstance()->pipeline_balancing_config_file(),
                                 predefinedCellPositionPtr, cellProfilingCostPtr) != SUCCESS) {
    MS_LOG(EXCEPTION) << "Load pipeline config file from json failed, please check file path or json format"
                      << std::endl;
  }
  PipelineBalancing(manager, predefinedCellPositionPtr, cellProfilingCostPtr, stageNum);
  MS_LOG(INFO) << "\n Leaving PipelineBalancing Step" << std::endl;
}
}  // namespace parallel
}  // namespace mindspore
