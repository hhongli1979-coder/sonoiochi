/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/pgm.h"

#include <utility>
#include <string>

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/dump.h"

namespace mindspore::opt::pgm {

// This cutter doesn't cut the nodes, it gives the same value for everyone one.
// cut value 1 ; cut type  0
class CutterStub : public Cutter {
  CutOutput Process(const PreOptGraph &pre_opt_graph) override {
    const auto nodes = pre_opt_graph.GetNodes();
    CutOutput output{};
    for (const auto &node : nodes) {
      MS_LOG(DEBUG) << "Cutting node:" << node->GetName() << " n_inputs: " << node->GetInputs().size()
                    << " n_outputs: " << node->GetOutputs().size();
      const auto node_id = node->GetId();
      const auto &inputs = node->GetInputs();
      const auto &outputs = node->GetOutputs();
      const bool decomposable = !std::any_of(inputs.cbegin(), inputs.cend(), [](const auto &in) {
        return in.shape.empty();
      }) && !std::any_of(outputs.cbegin(), outputs.cend(), [](const auto &out) { return out.shape.empty(); });

      if (decomposable) {
        output.insert({node_id, Cut{node->GetId(), {1}, {0}}});
      } else {
        output.insert({node_id, Cut{node->GetId(), {}, {}}});
      }
    }
    return output;
  }
};

class SchedulerStub : public Scheduler {
  SchedulingOutput Process(const SchedulingInput &input) { return {}; }
};

class Cut2ScheduleStub : public Pipeline::Cut2SchedulingInput {
  SchedulingInput Process(const CutOutput &args, PreOptGraph &args1) override {
    // args1.ApplyPolicy()
    return {};
  }
};

Pgm::Pgm() noexcept {
  Pipeline pipeline_stub{"stub_pipeline", std::make_unique<CutterStub>(), std::make_unique<Cut2ScheduleStub>(),
                         std::make_unique<SchedulerStub>()};
  this->pipelines_.push_back(std::move(pipeline_stub));
}

Pgm::Pgm(const SliceInformation &slice_information) : slice_information_(slice_information) {
  Pipeline pipeline_stub{"stub_pipeline", std::make_unique<CutterStub>(), std::make_unique<Cut2ScheduleStub>(),
                         std::make_unique<SchedulerStub>()};

  this->pipelines_.push_back(std::move(pipeline_stub));
}

FFTSKnowledgeLibPtr Pgm::Tune(const InputGraph &graph) const {
  PreOptGraph pre_opt_graph(graph);
  if (common::GetEnv("MS_PGM_DUMP") == "1") {
    MS_LOG(INFO) << "Dump enabled, dumping graph: " << std::to_string(pre_opt_graph.GetId());
    dump_pog(pre_opt_graph);
  }

  // create optimizers
  MS_LOG(DEBUG) << "Creating optimizers.";
  std::vector<Optimizer> optimizers;
  for (const auto &pipeline : this->pipelines_) {
    optimizers.push_back(Optimizer(*this->evaluator_, pre_opt_graph, pipeline));
    MS_LOG(DEBUG) << "Created optimizer with: " << pipeline.name << " pipeline.";
  }

  MS_LOG(DEBUG) << "Launching optimizers.";
  for (auto &optimizer : optimizers) {
    MS_LOG(DEBUG) << "Launch optimization: " << optimizer.GetPipeline().name << " iteration: " << optimizer.Iteration();
    optimizer.Optimization();
    // optimizer.Evaluate();
  }

  // TODO(samuelbt): get max optimizer
  MS_LOG(DEBUG) << "Taking the best optimizer.";
  const auto policies = optimizers[0].Policies();  // Stub
  if (common::GetEnv("MS_PGM_DUMP") == "1") {
    MS_LOG(INFO) << "Dump enabled dumping policies of graph: " << std::to_string(pre_opt_graph.GetId());
    dump_policies(policies, pre_opt_graph.GetId());
  }
  const auto lib = std::make_shared<FFTSKnowledgeLib>();
  MS_LOG(DEBUG) << "Getting the policy.";
  // TODO(samuelbt): graph name ?
  lib->set_graph_id(pre_opt_graph.GetId());
  lib->AddNodesInfo(policies);
  MS_LOG(DEBUG) << "Created the FFTSKnowledgeLib.";
  return lib;
}

}  // namespace mindspore::opt::pgm
