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

#include "tools/converter/converter.h"
#include <memory>
#include <vector>
#include "tools/converter/converter_flags.h"
#include "src/common/log_adapter.h"
#include "tools/common/storage.h"
#include "parser/caffe/caffe_converter.h"
#include "parser/tflite/tflite_converter.h"
#include "parser/onnx/onnx_converter.h"
#include "parser/tf/tf_converter.h"
#include "tools/anf_exporter/anf_exporter.h"
#include "include/version.h"
#include "src/train/train_populate_parameter.h"
#include "tools/optimizer/graph/inputs_adjust_pass.h"
#include "tools/optimizer/graph/conv1d_inout_adjust_pass.h"
#include "tools/optimizer/fusion/squeeze_fusion.h"
#include "tools/optimizer/graph/conv1d_weight_expanding_pass.h"
#include "tools/optimizer/graph/primitive_adjust_pass.h"
#include "tools/optimizer/graph/mindir_adjust_pass.h"

namespace mindspore {
namespace lite {
using FmkType = converter::FmkType;

void Converter::GetAllFuncGraph(const FuncGraphPtr &func_graph) {
  if (all_func_graphs_.find(func_graph) == all_func_graphs_.end()) {
    all_func_graphs_.insert(func_graph);
  } else {
    return;
  }

  auto nodes = func_graph->nodes();
  for (auto &node : nodes) {
    if (IsValueNode<FuncGraph>(node)) {
      auto new_fg = (node->cast<ValueNodePtr>()->value())->cast<FuncGraphPtr>();
      GetAllFuncGraph(new_fg);
    }
    if (utils::isa<CNodePtr>(node)) {
      auto cnode = node->cast<CNodePtr>();
      for (auto &input : cnode->inputs()) {
        if (input->isa<ValueNode>()) {
          if (IsValueNode<FuncGraph>(input)) {
            auto new_fg = (input->cast<ValueNodePtr>()->value())->cast<FuncGraphPtr>();
            GetAllFuncGraph(new_fg);
          }
        }
      }
    }
  }
}

STATUS Converter::AdjustForANF(std::set<FuncGraphPtr> &func_graphs) {
  // adjust for input
  for (auto func_graph : func_graphs) {
    auto adjust_input = std::make_shared<opt::InputAdjustPass>();
    if (!adjust_input->Run(func_graph)) {
      MS_LOG(ERROR) << "adjust input failed.";
      return RET_ERROR;
    }
    //     adjust for conv1d
    auto optimizer = std::make_shared<opt::GraphOptimizer>();
    auto conv1d_pm = std::make_shared<opt::PassManager>("conv1d adjust pass manager", true);
    conv1d_pm->AddPass(std::make_shared<opt::Conv1DInOutAdjustPass>());
    conv1d_pm->AddPass(std::make_shared<opt::SqueezeFusion>());
    //    auto conv1d_weight_expanding_pass = std::make_shared<opt::Conv1DWeightExpandingPass>();
    //    conv1d_pm->AddPass(conv1d_weight_expanding_pass);
    optimizer->AddPassManager(conv1d_pm);
    if (optimizer->Optimize(func_graph) == nullptr) {
      MS_LOG(ERROR) << "run conv1d adjust failed.";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

MindsporeImporter::MindsporeImporter() { kernel::PopulateTrainParameters(); }

STATUS MindsporeImporter::AdjustForDiffFmk(std::set<FuncGraphPtr> &func_graphs) {
  for (auto func_graph : func_graphs) {
    auto primitive_adjust_pass = std::make_shared<opt::PrimitiveAdjustPass>();
    primitive_adjust_pass->SetFmkType(FmkType::FmkType_MS);
    if (!primitive_adjust_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "primitive adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    auto mindir_adjust_pass = std::make_shared<opt::MindirAdjustPass>();
    mindir_adjust_pass->SetFmkType(FmkType::FmkType_MS);
    //    mindir_adjust_pass->SetQuantType(flag->quantType);
    mindir_adjust_pass->SetTrainFlag(train_model_);
    if (!mindir_adjust_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "mindir adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
  }
  return RET_OK;
}

std::unique_ptr<Converter> Converter::CreateConverter(converter::FmkType fmk) {
  switch (fmk) {
    case FmkType::FmkType_MS:
      return std::make_unique<MindsporeImporter>();
    case FmkType::FmkType_CAFFE:
      return std::make_unique<CaffeConverter>();
    case FmkType::FmkType_TFLITE:
      return std::make_unique<TfliteConverter>();
    case FmkType::FmkType_ONNX:
      return std::make_unique<OnnxConverter>();
    case FmkType::FmkType_TF:
      return std::make_unique<TFConverter>();
    default: {
      return nullptr;
    }
  }
}

schema::MetaGraphT *Converter::Convert(const std::unique_ptr<converter::Flags> &flag) {
  if (flag == nullptr) {
    MS_LOG(ERROR) << "Input flag is nullptr";
    return nullptr;
  }
  train_model_ = flag->trainModel;
  auto graph = Parse(flag->modelFile, flag->weightFile, flag->quantType);
  if (graph == nullptr) {
    MS_LOG(ERROR) << "Parser/Import model return nullptr";
    return nullptr;
  }

  // funcgraph compile
  graph = funcgraph_transform_->Transform(graph, flag.get());
  if (graph == nullptr) {
    MS_LOG(ERROR) << "Transform anf graph return nullptr";
    return nullptr;
  }

  // protobuf -> flatbuffer
  auto meta_graph = Export(graph, false, false, flag->trainModel);
  if (meta_graph == nullptr) {
    MS_LOG(ERROR) << "Export to meta graph return nullptr";
    return nullptr;
  }

  // metagraph compile
  metagraph_transform_->SetGraphDef(meta_graph);
  auto status = metagraph_transform_->Transform(*flag);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Transform meta graph failed " << status;
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    return nullptr;
  }
  return meta_graph;
}

int RunConverter(int argc, const char **argv) {
  std::ostringstream oss;
  std::unique_ptr<converter::Flags> flags(new (std::nothrow) converter::Flags);
  if (flags == nullptr) {
    oss.clear();
    oss << "NEW FLAGS ERROR:" << RET_MEMORY_FAILED << " " << GetErrorInfo(RET_MEMORY_FAILED);
    MS_LOG(ERROR) << oss.str();
    std::cout << oss.str() << std::endl;
    return RET_MEMORY_FAILED;
  }
  auto status = flags->Init(argc, argv);
  if (status != RET_OK) {
    if (status != RET_SUCCESS_EXIT) {
      oss.clear();
      oss << "CONVERTER::FLAGS INIT FAILED:" << status << " " << GetErrorInfo(status);
      MS_LOG(ERROR) << oss.str();
      std::cout << oss.str() << std::endl;
    }
    return status;
  }
  // Load graph
  MS_LOG(DEBUG) << "start reading model file";
  auto converter = Converter::CreateConverter(flags->fmk);
  if (converter == nullptr) {
    oss.clear();
    oss << "UNSUPPORTED FMKTYPE " << flags->fmk << ":" << RET_INPUT_PARAM_INVALID << " "
        << GetErrorInfo(RET_INPUT_PARAM_INVALID);
    MS_LOG(ERROR) << oss.str();
    std::cout << oss.str() << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  auto meta_graph = converter->Convert(flags);
  NotSupportOp::GetInstance()->PrintOps();
  status = ReturnCode::GetSingleReturnCode()->status_code();
  if (meta_graph == nullptr) {
    oss.clear();
    oss << "CONVERT RESULT FAILED:" << status << " " << GetErrorInfo(status);
    MS_LOG(ERROR) << oss.str();
    std::cout << oss.str() << std::endl;
    status = RET_ERROR;
    return status;
  }

  //   save graph to file
  meta_graph->version = Version();
  status = Storage::Save(*meta_graph, flags->outputFile);
  if (status != RET_OK) {
    oss.clear();
    oss << "SAVE GRAPH FAILED:" << status << " " << GetErrorInfo(status);
    MS_LOG(ERROR) << oss.str();
    std::cout << oss.str() << std::endl;
    return status;
  }

  delete meta_graph;
  oss.clear();
  oss << "CONVERT RESULT SUCCESS:" << status;
  MS_LOG(INFO) << oss.str();
  std::cout << oss.str() << std::endl;
  return status;
}
}  // namespace lite
}  // namespace mindspore
