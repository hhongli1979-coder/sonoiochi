/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include <anf.h>
#include <base/base_ref.h>
#include <ops/shape.h>
#include <tools/optimizer/common/gllo_utils.h>
#include <ops/fusion/conv2d_fusion.h>
#include "tools/optimizer/sparsifier/post_training_sparsifier.h"
#include "sparsifier_utils.h"
#include <algorithm>
#include <tools/converter/optimizer_manager.h>

namespace mindspore {
namespace opt {
MemoryHelper &PostTrainingSparsifier::memory_helper_ = MemoryHelper::get_instance();
TeacherInferThread &PostTrainingSparsifier::teacher_infer_ = TeacherInferThread::get_instance();
CalculateThread &PostTrainingSparsifier::calculator_ = CalculateThread::get_instance();
bool PostTrainingSparsifier::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
//  if (flags_->sparsifyType != sparsify::SparsifyType_PostTrainingSparsify) {
//    MS_LOG(INFO) << "no need to do PostTrainingSparsifier";
//    return true;
//  }
  if (!PreProcess(func_graph)) {
    MS_LOG(ERROR) << "PreProcess failed.";
    return false;
  }

//  auto it = post_sparsify_config_.image_total_cnt_.begin();
//  float tot_iter = std::ceil(it->second / post_sparsify_config_.batch_count_);
//  if (post_sparsify_config_.image_total_cnt_.size() > 1) {
//    it++;
//    while (it != post_sparsify_config_.image_total_cnt_.end()) {
//      tot_iter = std::max(tot_iter, std::ceil(it->second / post_sparsify_config_.batch_count_));
//    }
//  }
//  tot_iter *= post_sparsify_config_.epoch_num_;
//  int tot_iter_times = static_cast<int>(tot_iter);

  MS_ASSERT(teacher_infer_);
  MS_ASSERT(calculator_);

  int tot_iter_times = 1;
  for (int iter = 0; iter < tot_iter_times; iter++) {
    MS_LOG(ERROR) << "liuxu iter: " << iter;
//    ThreadMessage message_threshold{kMain, kCallFunc, kCalculateSparsify};
//    calculator_.AddCommand(message_threshold);
    CalculatorHelper::CalculateSparsify();




    // TODO 1. get input data
    STATUS ret = GetInputData();
    if (ret != lite::RET_OK) {
      MS_LOG(ERROR) << "GetInputData failed at inter: " << iter;
      continue;
    }

//    ThreadMessage message_infer{kMain, kCallFunc, kInfer};
    teacher_infer_.Infer();


    // TODO 2. main thread student infer
    ret = student_infer_->Infer();
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "infer student graph failed at iter: " << iter;
      continue;
    }

    CalculatorHelper::WeightUpdate();

//    ThreadMessage message_update{kMain, kCallFunc, kWeightUpdate};
//    calculator_.AddCommand(message_update);

    // done one iterator
//    if (iter == tot_iter_times - 1) {
//      ThreadMessage message_all_iter{kMain, kAllIterationEnd, kNoneFunc};
//      calculator_.AddCommand(message_all_iter);
//    } else {
//      ThreadMessage message_one_iter{kStudent, kOneIterationEnd, kNoneFunc};
//      calculator_.AddCommand(message_one_iter);
//    }
  }
//  ThreadMessage message_shut_down{kMain, kShutDown, kNoneFunc};
//  calculator_.AddCommand(message_shut_down);
//  teacher_infer_.AddCommand(message_shut_down);
//  calculater_thread_->join();
//  teacher_infer_thread_->join();

  STATUS ret = InferShapeAtBatchSize(func_graph, origin_batch_size_);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "InferShapeAtBatchSize failed.";
    return false;
  }
  MS_LOG(ERROR) << "liuxu end run";
  return true;
}
STATUS PostTrainingSparsifier::InferShapeAtBatchSize(const FuncGraphPtr &func_graph, float batch_size) {
  MS_LOG(ERROR) << "infer shape to batch size: " << batch_size;
  // infer shape to batch size
  const std::vector<AnfNodePtr> inputs = func_graph->get_inputs();
  for (const auto & input : inputs) {
    std::string name = input->fullname_with_scope();
    const AbstractBasePtr &abstract = input->abstract();
    if (!utils::isa<mindspore::abstract::Shape>(abstract->GetShapeTrack())) {
      MS_LOG(ERROR) << "shape in abstract is invalid.";
      continue;
    }
    const ShapeVector shape = abstract->GetShapeTrack()->cast<abstract::ShapePtr>()->shape();
    ShapeVector new_shape;
    for (auto dim : shape) {
      new_shape.push_back(dim);
      MS_LOG(ERROR) << "input dim: " << dim;
    }
    origin_batch_size_ = new_shape[0];
    new_shape[0] = batch_size;
    abstract::BaseShapePtr new_shape_ptr= std::make_shared<abstract::Shape>(new_shape);
    abstract->set_shape(new_shape_ptr);
  }
  if (lite::RunOptimizerPass(func_graph, {"InferShapePass"})) {
    return lite::RET_OK;
  } else {
    return lite::RET_ERROR;
  }
}

bool PostTrainingSparsifier::PreProcess(const FuncGraphPtr &func_graph) {
  STATUS ret = ParseConfigFile(flags_->configFile, post_sparsify_config_);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "ParseConfigFile failed.";
//    return false;
  }
  ret = InferShapeAtBatchSize(func_graph, post_sparsify_config_.batch_count_);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "InferShapeAtBatchSize failed.";
    return false;
  }

// 1. deep clone old func_graph
  memory_helper_.teacher_graph_ = lite::CloneFuncGraph(func_graph, flags_);
  memory_helper_.student_graph_ = func_graph;
  MS_ASSERT(memory_helper_.teacher_graph_);

  // malloc input data mem for func_graph input
  ret = MallocInputData(func_graph);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "MallocInputData failed.";
    return false;
  }

// 2. find nodes need to be sparsified
  ret = FindSparsifyNodes(func_graph, 0);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "FindSparsifyNodes failed.";
    return false;
  }

  ret = FindSparsifyNodes(memory_helper_.teacher_graph_, 1);

// 3. start threads
//  teacher_infer_thread_ = new(std::nothrow)std::thread(RunTeacherInferThread);
//  if (teacher_infer_thread_ == nullptr) {
//    MS_LOG(ERROR) << "create teacher_infer_thread_ failed.";
//    return false;
//  }
  teacher_infer_.SetFlags(flags_);
  teacher_infer_.SetPostSparsifyConfig(post_sparsify_config_);
  teacher_infer_.SetFunGraph(memory_helper_.teacher_graph_);
//
//  calculater_thread_ = new(std::nothrow)std::thread(RunCalculateThread);
//  if (calculater_thread_ == nullptr) {
//    MS_LOG(ERROR) << "create calculater_thread_ failed.";
//    return false;
//  }
//  ThreadMessage message{kMain, kCallFunc, kCalculateBasic};
//  calculator_.AddCommand(message);

  student_infer_ = new(std::nothrow)InferHelper(func_graph, flags_, post_sparsify_config_, kStudent);
  if (student_infer_ == nullptr) {
    MS_LOG(ERROR) << "create student InferHelper failed.";
    return false;
  }
  MS_LOG(ERROR) << "PreProcess done";
  return true;
}
STATUS PostTrainingSparsifier::FindSparsifyNodes(const FuncGraphPtr &func_graph, int id) {
// TODO kongzhiliu
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node: node_list) {
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (CanOpPostSparsified(cnode)) {
      std::string name = cnode->fullname_with_scope();
      const AbstractBasePtr &abstract = cnode->abstract();
      if (!utils::isa<mindspore::abstract::Shape>(abstract->GetShapeTrack())) {
        MS_LOG(ERROR) << "shape in abstract is invalid.";
        continue;
      }
//      const ShapeVector out_shape = abstract->GetShapeTrack()->cast<abstract::ShapePtr>()->shape();
//      int64_t out_size = std::accumulate(out_shape.begin(), out_shape.end(), 1, std::multiplies<int64_t>());
      if (id == 0) {
//        memory_helper_.student_sparsify_nodes_[name].outputs = new (std::nothrow) float[out_size];
        auto weight_node = cnode->input(2);
        memory_helper_.student_sparsify_nodes_[name].weights = weight_node;
//        if (memory_helper_.student_sparsify_nodes_[name].outputs == nullptr) {
//          MS_LOG(ERROR) << "malloc student_sparsify_nodes data for " << name << " size " << out_size << " failed.";
//          return lite::RET_ERROR;
//        }
      } else {
//        memory_helper_.teacher_sparsify_nodes_[name].outputs = new (std::nothrow) float[out_size];
        auto tea_node = cnode->input(2);
        memory_helper_.teacher_sparsify_nodes_[name].weights = tea_node;
//        if (memory_helper_.teacher_sparsify_nodes_[name].outputs == nullptr) {
//          MS_LOG(ERROR) << "malloc teacher_sparsify_nodes data for " << name << " size " << out_size << " failed.";
//          return lite::RET_ERROR;
//        }
      }
    }
  }
  return lite::RET_OK;
}

STATUS PostTrainingSparsifier::MallocInputData(const FuncGraphPtr &func_graph) {
  const std::vector<AnfNodePtr> inputs = func_graph->get_inputs();
  for (size_t i = 0; i < inputs.size(); i++) {
    std::string name = inputs[i]->fullname_with_scope();
    const AbstractBasePtr &abstract = inputs[i]->abstract();
    if (!utils::isa<mindspore::abstract::Shape>(abstract->GetShapeTrack())) {
      MS_LOG(ERROR) << "shape in abstract is invalid.";
      continue;
    }
    const ShapeVector out_shape = abstract->GetShapeTrack()->cast<abstract::ShapePtr>()->shape();
    int64_t size = std::accumulate(out_shape.begin(),
                                   out_shape.end(),
                                   post_sparsify_config_.batch_count_,
                                   std::multiplies<int64_t>());
    memory_helper_.inputs_data_[name] = new(std::nothrow)float[size];
    MS_LOG(ERROR) << "malloc input raw data for " << name << " size " << size;
    if (memory_helper_.inputs_data_[name] == nullptr) {
      MS_LOG(ERROR) << "malloc input raw data for " << name << " size " << size << " failed.";
      return lite::RET_ERROR;
    }
  }
  return lite::RET_OK;
}

bool PostTrainingSparsifier::CanOpPostSparsified(const CNodePtr &cnode) {
  MS_ASSERT(cnode != nullptr);
  bool contain = false;
  if (IsConvNode(cnode)) {
    auto vnode = cnode->input(0)->cast<ValueNodePtr>();
    auto src_primitive = GetValueNode<PrimitivePtr>(vnode);
    auto kernelSize = opt::CastToInt(src_primitive->GetAttr(ops::kKernelSize));
    for (auto ks: kernelSize) {
      if (ks != 1) {
        return false;
      }
      contain = true;
    }
    if (!contain) {
      MS_LOG(INFO) << "not sparsify, " << cnode->fullname_with_scope();
    }
    return contain;
  }
  return contain;
}
void PostTrainingSparsifier::RunCalculateThread() {
  int ret = calculator_.run();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "run calculator thread failed.";
    return;
  }
  MS_LOG(ERROR) << "run calculator thread end.";
}
void PostTrainingSparsifier::RunTeacherInferThread() {
  teacher_infer_.SetFunGraph(memory_helper_.teacher_graph_);
  int ret = teacher_infer_.run();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "run teacher infer thread failed.";
    return;
  }
  MS_LOG(ERROR) << "run teacher infer thread end.";
}
STATUS PostTrainingSparsifier::GetInputData() {
  return 0;
}
}  // namespace opt
}  // namespace mindspore