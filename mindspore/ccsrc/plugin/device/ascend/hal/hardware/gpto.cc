/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <set>
#include <map>
#include <deque>
#include <queue>
#include <iostream>
#include <string>
#include <cmath>
#include <iomanip>
#include <functional>
#include <sstream>

#include "mindspore/core/ops/math_op_name.h"
#include "mindspore/core/ops/conv_pool_op_name.h"
#include "mindspore/core/ops/ascend_op_name.h"
#include "mindspore/core/utils/anf_utils.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "mindspore/ccsrc/frontend/parallel/step_parallel.h"
#include "mindspore/core/utils/misc.h"
#include "include/backend/optimizer/helper.h"
#include "plugin/device/ascend/hal/hardware/gpto.h"
#include "plugin/device/ascend/hal/device/ascend_memory_adapter.h"

#define GPTO_DEBUG 0

static mindspore::opt::Memory SOFT_MEMORY_LIMIT;
static mindspore::opt::Memory HARD_MEMORY_LIMIT;  // preset value to capture max device size
static mindspore::opt::Memory parameter_size = 0;
constexpr size_t kGBToByte = 1073741824;
constexpr size_t kKilo = 1024;

namespace mindspore {
namespace opt {
// Subroutines Implementing "Scheduling to Dependencies"
struct SortByStart {
  bool operator()(const Interval &interval1, const Interval &interval2) const {
    const auto &id1 = interval1.id;
    const auto &start1 = interval1.start;
    const auto &end1 = interval1.end;
    const auto &id2 = interval2.id;
    const auto &start2 = interval2.start;
    const auto &end2 = interval2.end;
    return start1 < start2 || (start1 == start2 && end1 < end2) || (start1 == start2 && end1 == end2 && id1 < id2);
  }
};

struct SortByEnd {
  bool operator()(const Interval &interval1, const Interval &interval2) const {
    const auto &id1 = interval1.id;
    const auto &start1 = interval1.start;
    const auto &end1 = interval1.end;
    const auto &id2 = interval2.id;
    const auto &start2 = interval2.start;
    const auto &end2 = interval2.end;
    return end1 < end2 || (end1 == end2 && start1 < start2) || (end1 == end2 && start1 == start2 && id1 < id2);
  }
};

bool Overlap(const Time &start1, const Time &end1, const Time &start2, const Time &end2) {
  return (start1 >= start2 && start1 < end2) ||
         (start2 >= start1 && start2 < end1);  // if equal start and end for two intervals, then no overlap
}

std::vector<std::pair<TaskId, TaskId>> gpto::ScheduleToEvents(const SchedulingOutput &schedule) {
  std::vector<std::pair<TaskId, TaskId>> events;  // to return
  MS_LOG(INFO) << "Started Preprocessing of Intervals";
  // Distinguish types and sort
  std::set<Interval, SortByStart> tasks_start;
  std::set<Interval, SortByEnd> tasks_end;
  for (const auto &task_time : schedule.task_times) {
    tasks_start.insert(task_time);
    tasks_end.insert(task_time);
  }
  MS_LOG(INFO) << "Finished Preprocessing of Intervals";
  MS_LOG(INFO) << "Started Main Loop";
  for (auto it = tasks_start.begin(); it != tasks_start.end(); ++it) {
    tasks_end.erase(*it);
    // Dismiss overlapping tasks: save min end value of non-overlapping task to the right
    std::unordered_map<TaskId, bool> dismissed;
    auto it1 = std::next(it);
    for (; Overlap(it->start, it->end, it1->start, it1->end) && it1 != tasks_start.end(); ++it1) {
      dismissed[it1->id] = true;
    }
    Time min_end_value = 0;
    for (auto it2 = tasks_end.begin(); it2 != tasks_end.end(); ++it2) {
      if (!dismissed[it2->id]) {
        min_end_value = it2->end;
        break;
      }
    }
    // Add events to immediate right neighborhood
    for (; it1->start < min_end_value && it1 != tasks_start.end(); ++it1) {
      if (it->gpto_type != it1->gpto_type) {
        events.emplace_back(it->id, it1->id);
      }
    }
  }
  MS_LOG(INFO) << "Finished Main Loop";
  MS_LOG(INFO) << "Generated " << events.size() << " events";
  return events;
}

// Sorting for tasks
bool SortByWeightMax(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->weight() > task2->weight() || (task1->weight() == task2->weight() && task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order());
}

bool SortByWeightMin(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->weight() < task2->weight() || (task1->weight() == task2->weight() && task1->id() < task2->id())));
  // ||(task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order());
}

bool SortBySuccDiff(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->succ_diff_type() > task2->succ_diff_type() ||
              (task1->succ_diff_type() == task2->succ_diff_type() && task1->weight() > task2->weight()) ||
              (task1->succ_diff_type() == task2->succ_diff_type() && task1->weight() == task2->weight() &&
               task1->id() < task2->id())));
  // ||(task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order());
}

bool SortByBottomLevelMax(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->bottom_level() > task2->bottom_level() ||
              (task1->bottom_level() == task2->bottom_level() && task1->weight() > task2->weight()) ||
              (task1->bottom_level() == task2->bottom_level() && task1->weight() == task2->weight() &&
               task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

bool SortByBottomLevelMin(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->bottom_level() < task2->bottom_level() ||
              (task1->bottom_level() == task2->bottom_level() && task1->weight() > task2->weight()) ||
              (task1->bottom_level() == task2->bottom_level() && task1->weight() == task2->weight() &&
               task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order());
}

bool SortByTopLevelMax(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->top_level() > task2->top_level() ||
              (task1->top_level() == task2->top_level() && task1->weight() > task2->weight()) ||
              (task1->top_level() == task2->top_level() && task1->weight() == task2->weight() &&
               task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

bool SortByTopLevelMin(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->top_level() < task2->top_level() ||
              (task1->top_level() == task2->top_level() && task1->weight() > task2->weight()) ||
              (task1->top_level() == task2->top_level() && task1->weight() == task2->weight() &&
               task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

bool SortByBottomTopLevelMaxSum(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->top_level() + task1->bottom_level() > task2->top_level() + task2->bottom_level() ||
              (task1->top_level() + task1->bottom_level() == task2->top_level() + task2->bottom_level() &&
               task1->weight() > task2->weight()) ||
              (task1->top_level() + task1->bottom_level() == task2->top_level() + task2->bottom_level() &&
               task1->weight() == task2->weight() && task1->id() < task2->id())));
  // ||(task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

bool SortByBottomTopLevelMinSum(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->top_level() + task1->bottom_level() < task2->top_level() + task2->bottom_level() ||
              (task1->top_level() + task1->bottom_level() == task2->top_level() + task2->bottom_level() &&
               task1->weight() > task2->weight()) ||
              (task1->top_level() + task1->bottom_level() == task2->top_level() + task2->bottom_level() &&
               task1->weight() == task2->weight() && task1->id() < task2->id())));
  // ||(task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// Ishfaq Ahmad, Yu-Kwong Kwok, and Min-You Wu.
// Analysis, evaluation, and comparison of algorithms for scheduling task graphs on parallel processors.
// Second  International  Symposium  on Parallel Architectures, Algorithms, and Networks (I-SPAN'96),
// pages 207-213. IEEE, 1996.
bool SortByBottomTopLevelComposite(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->bottom_level() - task1->top_level() > task2->bottom_level() - task2->top_level() ||
              (task1->bottom_level() - task1->top_level() == task2->bottom_level() - task2->top_level() &&
               task1->weight() > task2->weight()) ||
              (task1->bottom_level() - task1->top_level() == task2->bottom_level() - task2->top_level() &&
               task1->weight() == task2->weight() && task1->id() < task2->id())));
  // ||(task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// Behrooz Shirazi, Mingfang Wang, and Girish Pathak.
// Analysis and evaluation of heuristic methods for static task scheduling.
// Journal of Parallel and Distributed Computing, 10(3):222-232, 1990.
bool SortByWeightedLength(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->weighted_length() > task2->weighted_length() ||
              (task1->weighted_length() == task2->weighted_length() && task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// DFS with weights for tie breaking
bool SortByDepthMax(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          &&
          (task1->depth() > task2->depth() || (task1->depth() == task2->depth() && task1->weight() > task2->weight()) ||
           (task1->depth() == task2->depth() && task1->weight() == task2->weight() && task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// BFS with weights for tie breaking
bool SortByDepthMin(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          &&
          (task1->depth() < task2->depth() || (task1->depth() == task2->depth() && task1->weight() > task2->weight()) ||
           (task1->depth() == task2->depth() && task1->weight() == task2->weight() && task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// Sort by predecessor to comm
bool SortByPredComm(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->pred_comm() < task2->pred_comm() ||
              (task1->pred_comm() == task2->pred_comm() && task1->bottom_level() > task2->bottom_level()) ||
              (task1->pred_comm() == task2->pred_comm() && task1->bottom_level() == task2->bottom_level() &&
               task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// Sort by predecessor to comm + DFS
bool SortByPredCommDepth(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->pred_comm() < task2->pred_comm() ||
              (task1->pred_comm() == task2->pred_comm() && task1->depth() > task2->depth()) ||
              (task1->pred_comm() == task2->pred_comm() && task1->depth() == task2->depth() &&
               task1->id() < task2->id())));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// Sort by predecessor to cube + bottom level
bool SortByPredCube(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->pred_cube() < task2->pred_cube() ||
              (task1->pred_cube() == task2->pred_cube() && task1->bottom_level() > task2->bottom_level()) ||
              (task1->pred_cube() == task2->pred_cube() && task1->bottom_level() == task2->bottom_level() &&
               task1->id() < task2->id())));
  // ||(task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// Sort by greedy height of memory (maintained dynamically)
bool SortByGreedyHeight(const std::shared_ptr<Task> &task1, const std::shared_ptr<Task> &task2) {
  return task1->subgraph_id() < task2->subgraph_id() ||
         (task1->subgraph_id() == task2->subgraph_id()
          //&& task1->subgraph_id() == SIZE_MAX
          && (task1->mem_impact() < task2->mem_impact() ||
              (task1->mem_impact() == task2->mem_impact() && SortByBottomLevelMax(task1, task2))));
  // || (task1->subgraph_id() == task2->subgraph_id() && task1->subgraph_id() < SIZE_MAX && task1->original_order() <
  // task2->original_order())
}

// Get PEs description
std::unordered_map<TaskType, int32_t> GetPEs() {
  std::unordered_map<TaskType, int32_t> new_pem;
  if (common::GetEnv("MS_ENABLE_GPTO_MODE") == "1") {
    new_pem[kComp] = 1;
  } else if (common::GetEnv("MS_ENABLE_GPTO_MODE") == "2") {
    new_pem[kComp] = 1;
    new_pem[kComm] = 1;
  } else if (common::GetEnv("MS_ENABLE_GPTO_MODE") == "3") {
    new_pem[kComp] = 1;
    new_pem[kComm] = 1;
    new_pem[kCube] = 1;
  }
  return new_pem;
}

// Auxiliary subroutines and lower bounds
void gpto::ComputeDepthAndTopLevel(std::vector<std::shared_ptr<Task>> &tasks) {
  MS_LOG(DEBUG) << "Top Level: Start Initialization";
  std::unordered_map<TaskId, size_t> unprocessed_parents;
  std::queue<std::shared_ptr<Task>> tasks_to_visit;
  // Initialization loop
  for (size_t j = 0; j < tasks.size(); ++j) {
    const auto &id = tasks[j]->id();
    unprocessed_parents[id] = tasks[j]->parents().size();
    if (unprocessed_parents[id] == 0) {
      tasks[j]->set_top_level(tasks[j]->weight());
      tasks_to_visit.push(tasks[j]);
    }
  }
  MS_LOG(DEBUG) << "Top Level: End Initialization";
  MS_LOG(DEBUG) << "Top Level: Start Traversal Loop";
  while (!tasks_to_visit.empty()) {
    const auto &selected_task = tasks_to_visit.front();
    // Update candidate tasks
    for (auto &successor : selected_task->children()) {
      const auto &succ_id = successor->id();
      successor->set_depth(std::max(successor->depth(), selected_task->depth() + 1));
      successor->set_top_level(std::max(successor->top_level(), selected_task->top_level() + successor->weight()));
      unprocessed_parents[succ_id] -= 1;
      if (unprocessed_parents[succ_id] == 0) {
        tasks_to_visit.push(successor);
      }
    }
    tasks_to_visit.pop();
  }
  MS_LOG(DEBUG) << "Top Level: End Traversal Loop";
}

void gpto::ComputeBottomLevelAndWeightedLength(std::vector<std::shared_ptr<Task>> &tasks) {
  MS_LOG(DEBUG) << "Bottom Level: Start Initialization";
  std::unordered_map<TaskId, size_t> unprocessed_children;
  std::unordered_map<TaskId, double> children_sum;
  std::unordered_map<TaskId, double> children_max;
  std::queue<std::shared_ptr<Task>> tasks_to_visit;
  // Initialization loop: bottom and weighted_length already initialized to weight when AssignWeight() is called
  for (auto &task : tasks) {
    const auto &id = task->id();
    unprocessed_children[id] = task->children().size();
    if (unprocessed_children[id] == 0) {
      tasks_to_visit.push(task);
    }
  }
  MS_LOG(DEBUG) << "Bottom Level: End Initialization";
  MS_LOG(DEBUG) << "Bottom Level: Start Traversal Loop";
  while (!tasks_to_visit.empty()) {
    const auto &selected_task = tasks_to_visit.front();
    // Update candidate tasks
    for (auto &predecessor : selected_task->parents()) {
      const auto &pred_id = predecessor.lock()->id();
      predecessor.lock()->set_bottom_level(
        std::max(predecessor.lock()->bottom_level(), selected_task->bottom_level() + predecessor.lock()->weight()));
      children_sum[pred_id] += selected_task->weighted_length();
      children_max[pred_id] = std::max(children_max[pred_id], selected_task->weighted_length());
      unprocessed_children[pred_id] -= 1;
      if (unprocessed_children[pred_id] == 0) {
        if (children_max[pred_id] == 0) {
          MS_LOG(EXCEPTION) << "divisor children_max[pred_id] cannot be 0!";
        }
        predecessor.lock()->set_weighted_length(predecessor.lock()->weight() + children_max[pred_id] +
                                                children_sum[pred_id] / children_max[pred_id]);
        tasks_to_visit.push(predecessor.lock());
      }
    }
    tasks_to_visit.pop();
  }
  MS_LOG(DEBUG) << "Bottom Level: End Traversal Loop";
}

void gpto::ComputePredComm(std::vector<std::shared_ptr<Task>> &tasks) {
  for (auto &task : tasks) {
    task->set_pred_comm(0);
    for (auto &predecessor : task->parents()) {
      if (predecessor.lock()->gpto_type() == kComm) {
        task->set_pred_comm(task->pred_comm() + 1);
      }
    }
  }
}

void gpto::ComputePredCube(std::vector<std::shared_ptr<Task>> &tasks) {
  for (auto &task : tasks) {
    task->set_pred_cube(0);
    for (auto &predecessor : task->parents()) {
      if (predecessor.lock()->gpto_type() == kCube) {
        task->set_pred_cube(task->pred_cube() + 1);
      }
    }
  }
}

void gpto::InitializeMemoryImpact(std::vector<std::shared_ptr<Task>> &tasks) {
  for (auto &task : tasks) {
    Memory out_weight = 0, workspace_weight = 0;
    for (auto &tensor : task->out_tensors()) {
      if (tensor->type() == kWorkspace) {  // out_tensor with no consumers
        workspace_weight += tensor->weight();
      } else {
        out_weight += tensor->weight();
      }
    }
    for (auto &tensor : task->workspace_tensors()) {
      workspace_weight += tensor->weight();
    }
    task->set_workspace_memory(workspace_weight);
    task->set_mem_impact(out_weight + workspace_weight);
    MS_LOG(DEBUG) << " Memory Impact for task " << task->id() << " is " << task->mem_impact() << ", workspace is "
                  << workspace_weight;
  }
}

Time gpto::LowerBoundBottomLevel(std::vector<std::shared_ptr<Task>> &tasks) {
  Time max_bottom_level = 0;
  for (const auto &task : tasks) {
    max_bottom_level = std::max(max_bottom_level, task->bottom_level());
  }
  return max_bottom_level;
}

Time gpto::LowerBoundPEs(std::vector<std::shared_ptr<Task>> &tasks,
                         std::unordered_map<TaskType, int32_t> &type_to_num_cores_map) {
  double lower_bound = 0;

  std::unordered_map<TaskType, Time> type_task_sum;
  for (const auto &task : tasks) {
    type_task_sum[task->gpto_type()] += task->weight();
  }
  for (const auto &type_to_num : type_to_num_cores_map) {
    const auto &type = type_to_num.first;
    const auto &num_cores = type_to_num.second;
    if (num_cores == 0) {
      MS_LOG(EXCEPTION) << "divisor num_cores cannot be 0!";
    }
    lower_bound = std::max(lower_bound, type_task_sum[type] / (1.0 * num_cores));
  }
  return std::ceil(lower_bound);
}

// Main algorithms/subroutines
std::pair<PeId, Time> SelectPEandTime(const Task &task, Time can_start,
                                      std::set<ProcessingElement, SortByLoad> *PEs_ptr) {
  auto &PEs = *PEs_ptr;
  std::pair<PeId, Time> return_pair = std::make_pair(0, 0);
  for (auto it = PEs.begin(); it != PEs.end(); ++it) {
    // unsafe use of const_cast, but we modify only idle list and not key sorting parameters like load, id, etc.
    // cf: https://stackoverflow.com/questions/43340050/modification-of-elements-of-stdset-defined-behavior
    auto &mut_pe = const_cast<ProcessingElement &>(*it);
    // Put in first idle that fits it
    for (auto idle_it = mut_pe.idle.begin(); idle_it != mut_pe.idle.end(); ++idle_it) {
      Time start_time;
      bool case_flag = false;
      // Distinguish cases based on can_start constraint
      if (can_start <= idle_it->first) {
        start_time = idle_it->first;
      } else if (can_start <= idle_it->second) {
        start_time = can_start;
        case_flag = true;
      } else {  // can_start > idle_it->second means we are not allowed to schedule the task here
        continue;
      }
      // If the task fits, then place it here
      if (idle_it->second - start_time >= task.weight()) {
        // Save info to return: start task at time idle_it->first
        return_pair.first = (*it).id;
        return_pair.second = start_time;
        // Update idle list
        if (!case_flag) {
          if (idle_it->second - idle_it->first == task.weight()) {  // whole idle interval is filled in, erase it
            mut_pe.idle.erase(idle_it);
          } else {  // idle_it->second - idle_it->first > task.weight()
            idle_it->first += task.weight();
          }
        } else {  // case_flag = true, idle interval is broken into two sub-blocks [idle_it->first, can_start] and
                  // (maybe empty) [can_start + weight, idle_it->second]
          Time upper = idle_it->second;
          idle_it->second = can_start;
          if (upper - can_start - task.weight() > 0) {
            std::pair<Time, Time> new_idle = std::make_pair(can_start + task.weight(), upper);
            mut_pe.idle.emplace(std::next(idle_it), new_idle);
          }
        }
        // Update load and PEs set
        auto updated_PE = PEs.extract(it);
        updated_PE.value().load += task.weight();
        PEs.insert(std::move(updated_PE));
        return return_pair;
      }
    }
  }
  return return_pair;
}

std::pair<PeId, Time> SelectPEandTimeAvailableStart(const Task &task, Time can_start,
                                                    std::vector<ProcessingElement> *PEs_ptr) {
  auto &PEs = *PEs_ptr;
  // Precompute min first available start for task
  Time min_start = SIZE_MAX;
  bool min_case = false;
  std::vector<ProcessingElement>::iterator min_it;
  std::list<std::pair<Time, Time>>::iterator min_idle_it;
  for (auto it = PEs.begin(); it != PEs.end(); ++it) {
    for (auto idle_it = it->idle.begin(); idle_it != it->idle.end(); ++idle_it) {
      Time start_time;
      bool case_flag = false;
      // Distinguish cases based on can_start constraint
      if (can_start <= idle_it->first) {
        start_time = idle_it->first;
      } else if (can_start <= idle_it->second) {
        start_time = can_start;
        case_flag = true;
      } else {  // can_start > idle_it->second means we are not allowed to schedule the task here
        continue;
      }
      if (idle_it->second - start_time >= task.weight()) {
        if (min_start > start_time) {
          min_start = start_time;
          min_case = case_flag;
          min_it = it;
          min_idle_it = idle_it;
          break;
        }
      }
    }
  }
  // Assign task to min PE
  std::pair<PeId, Time> return_pair = std::make_pair(0, 0);
  // Save info to return: start task at time idle_it->first
  return_pair.first = (*min_it).id;
  return_pair.second = min_start;
  // Update idle list
  if (!min_case) {
    if (min_idle_it->second - min_idle_it->first == task.weight()) {  // whole idle interval is filled in, erase it
      min_it->idle.erase(min_idle_it);
    } else {  // idle_it->second - idle_it->first > task.weight()
      min_idle_it->first += task.weight();
    }
  } else {  // min_case = true, idle interval is broken into two sub-blocks [idle_it->first, can_start] and
            // (maybe empty)[can_start + task.weight(), idle_it->second]
    Time upper = min_idle_it->second;
    min_idle_it->second = can_start;
    if (upper - can_start - task.weight() > 0) {
      std::pair<Time, Time> new_idle = std::make_pair(can_start + task.weight(), upper);
      min_it->idle.emplace(std::next(min_idle_it), new_idle);
    }
  }
  // Update load
  min_it->load += task.weight();
  return return_pair;
}

constexpr TaskSortFunction TASK_SORT[] = {SortByWeightMax,
                                          SortByWeightMin,
                                          SortBySuccDiff,
                                          SortByBottomLevelMax,
                                          SortByBottomLevelMin,
                                          SortByTopLevelMax,
                                          SortByTopLevelMin,
                                          SortByBottomTopLevelMaxSum,
                                          SortByBottomTopLevelMinSum,
                                          SortByBottomTopLevelComposite,
                                          SortByWeightedLength,
                                          SortByDepthMax,
                                          SortByDepthMin,
                                          SortByPredComm,
                                          SortByPredCommDepth,
                                          SortByPredCube,
                                          SortByGreedyHeight};

constexpr std::string_view TASK_SORT_NAMES[] = {"SortByWeightMax",
                                                "SortByWeightMin",
                                                "SortBySuccDiff",
                                                "SortByBottomLevelMax",
                                                "SortByBottomLevelMin",
                                                "SortByTopLevelMax",
                                                "SortByTopLevelMin",
                                                "SortByBottomTopLevelMaxSum",
                                                "SortByBottomTopLevelMinSum",
                                                "SortByBottomTopLevelComposite",
                                                "SortByWeightedLength",
                                                "SortByDepthMax",
                                                "SortByDepthMin",
                                                "SortByPredComm",
                                                "SortByPredCommDepth",
                                                "SortByPredCube",
                                                "SortByGreedyHeight"};

enum class PEsSort { kSortByLoad = 0, kSortByValidStart, kNumPEsSort };

constexpr std::string_view PE_NAME_SORT[] = {"SortByLoad", "SortByValidStart"};

SchedulingOutput gpto::Process(SchedulingInput &input, const std::set<std::shared_ptr<Tensor>> &tensors) {
  std::vector<std::shared_ptr<Task>> *tasks = &(input.tasks);
  auto type_to_num_cores_map = GetPEs();
  SchedulingOutput output{{}, SIZE_MAX, HARD_MEMORY_LIMIT};

  // Optional: verify input task graph is a DAG
#if GPTO_DEBUG == 1
  if (VerifyDAG(*tasks)) {
    MS_LOG(INFO) << "Verification of DAG: SUCCESS";
  } else {
    MS_LOG(INFO) << "Verification of DAG: FAILURE";
  }
#endif

  // Preprocessing: values computation for necessary sorting
  ComputeBottomLevelAndWeightedLength(*tasks);
  // ComputeDepthAndTopLevel(*tasks); // already called earlier, necessary for nested conditional blocks
  ComputePredComm(*tasks);
  if (common::GetEnv("MS_ENABLE_GPTO_MODE") == "3") {
    ComputePredCube(*tasks);
  }

  // Loop over all sorting combinations
  std::unordered_map<std::shared_ptr<Task>, Time> best_start, best_end;  // to use in verify dependencies only
  std::string best_solution = "";
  MS_LOG(DEBUG) << "Start loop multiple scheduling functions";
  for (size_t task_sort = 0; task_sort < static_cast<size_t>(kNumTaskSort); ++task_sort) {
    for (size_t pes_sort = 0; pes_sort < static_cast<size_t>(PEsSort::kNumPEsSort); ++pes_sort) {
      if (common::GetEnv("MS_ENABLE_GPTO_ALGO") != "") {  // force specific heuristic
        if (common::GetEnv("MS_ENABLE_GPTO_ALGO") != TASK_SORT_NAMES[task_sort]) {
          continue;
        }
      }
      MS_LOG(DEBUG) << TASK_SORT_NAMES[task_sort] << " and " << PE_NAME_SORT[pes_sort];
      SchedulingOutput solution = ProcessCore(*tasks, type_to_num_cores_map, TASK_SORT[task_sort],
                                              (pes_sort == static_cast<size_t>(PEsSort::kSortByLoad)));
      if ((solution.makespan < output.makespan ||
           (solution.makespan == output.makespan && solution.memory_peak < output.memory_peak)) &&
          solution.memory_peak + parameter_size <=
            HARD_MEMORY_LIMIT) {  // TODO(someone) : ok for inline; for proper non-inline, we need to modify logic,
                                  // check if the sum of all subgraphs memory_peak values, plus the parameter size of
                                  // root graph, respects the hard memory limit
        output = solution;
        best_solution = TASK_SORT_NAMES[task_sort];
        for (const auto &task : *tasks) {
          best_start[task] = task->start();
          best_end[task] = task->end();
        }
      }
      for (const auto &task : *tasks) {
        task->ResetStartEnd();
      }
    }
  }
  MS_LOG(DEBUG) << "End loop multiple scheduling functions";

  if (best_solution == "") {
    output.makespan = SIZE_MAX;
    return output;
  }

  // Print stats about best solution
  MS_LOG(INFO) << "Memory-aware heuristics with soft memory limit " << SOFT_MEMORY_LIMIT << " and hard memory limit "
               << HARD_MEMORY_LIMIT;
  MS_LOG(INFO) << "Best solution is: " << best_solution;
  MS_LOG(INFO) << "Makespan of best solution is " << output.makespan;
  MS_LOG(INFO) << "Bottom level lower bound is " << LowerBoundBottomLevel(*tasks);
  MS_LOG(INFO) << "Max type lower bound is " << LowerBoundPEs(*tasks, type_to_num_cores_map);
  MS_LOG(INFO) << "Solution relative error is " << std::setprecision(5)
               << ((output.makespan /
                      (1.0 * std::max(LowerBoundBottomLevel(*tasks), LowerBoundPEs(*tasks, type_to_num_cores_map))) -
                    1) *
                   100)
               << "%";
  MS_LOG(INFO) << "Tensor peak memory estimate of best solution " << output.memory_peak << " ("
               << output.memory_peak / (kKilo * kKilo) << " MB)";
  MS_LOG(INFO) << "Parameter memory estimate " << parameter_size << " (" << parameter_size / (kKilo * kKilo) << " MB)";
  MS_LOG(INFO) << "Total memory estimate " << output.memory_peak + parameter_size << " ("
               << (output.memory_peak + parameter_size) / (kKilo * kKilo) << " MB)";
  // Save best solution start/end values
  for (const auto &task : *tasks) {
    task->set_start(best_start[task]);
    task->set_end(best_end[task]);
  }

  return output;
}

void gpto::InitializeTasks(std::vector<std::shared_ptr<Task>> &tasks, std::unordered_map<TaskId, Time> &can_start,
                           std::unordered_map<TaskId, size_t> &unprocessed_parents,
                           std::set<std::shared_ptr<Task>, TaskSortFunction> &candidate_tasks) {
  for (auto &task : tasks) {
    const auto &id = task->id();
    can_start[id] = 0;
    unprocessed_parents[id] = task->parents().size();
    if (unprocessed_parents[id] == 0) {
      candidate_tasks.insert(task);
    }
  }
}

void gpto::InitializeProcessingElement(std::unordered_map<TaskType, int32_t> &type_to_num_cores_map, size_t &count,
                                       std::unordered_map<TaskType, std::set<ProcessingElement, SortByLoad>> &PEs_load,
                                       std::unordered_map<TaskType, std::vector<ProcessingElement>> &PEs_start,
                                       bool pe_load_sort) {
  for (const auto &type_to_num : type_to_num_cores_map) {
    const auto &type = type_to_num.first;
    const auto &num_cores = type_to_num.second;
    for (int i = 0; i < num_cores; ++i) {
      ProcessingElement new_pe;
      new_pe.id = count + i;
      new_pe.gpto_type = type;
      new_pe.load = 0;
      new_pe.idle.emplace_back(0, SIZE_MAX);
      if (pe_load_sort) {
        PEs_load[type].insert(new_pe);
      } else {
        PEs_start[type].push_back(new_pe);
      }
    }
    count += num_cores;
  }
}

TaskPtr SelectTaskToSchedule(Memory cur_mem_peak, std::set<TaskPtr, TaskSortFunction> *candidate_tasks,
                             std::unordered_map<TaskType, Memory> *last_workspace_memory) {
  bool flag = false;
  TaskPtr selected_task;
  for (auto it = (*candidate_tasks).begin(); it != (*candidate_tasks).end(); ++it) {
    selected_task = *it;
    if ((cur_mem_peak + selected_task->mem_impact() - (*last_workspace_memory)[selected_task->gpto_type()] <=
         SOFT_MEMORY_LIMIT) ||
        (selected_task->subgraph_id() < SIZE_MAX)) {  // ignore for conditional
      flag = true;
      break;
    }
  }
  if (flag == false) {
    selected_task = *((*candidate_tasks).begin());
  }
  return selected_task;
}

SchedulingOutput gpto::ProcessCore(std::vector<std::shared_ptr<Task>> &tasks,
                                   std::unordered_map<TaskType, int32_t> &type_to_num_cores_map,
                                   const TaskSortFunction &sortPtr, bool pe_load_sort) {
  SchedulingOutput output{{}, 0, 0};
  // Initializations for tasks
  MS_LOG(INFO) << "Started Task Initialization";
  std::set<std::shared_ptr<Task>, TaskSortFunction> candidate_tasks(sortPtr);
  std::unordered_map<TaskId, Time> can_start;
  std::unordered_map<TaskId, size_t> unprocessed_parents;
  InitializeTasks(tasks, can_start, unprocessed_parents, candidate_tasks);

  // Initialization for memory impact handling
  InitializeMemoryImpact(tasks);
  std::unordered_map<size_t, std::set<std::shared_ptr<Task>>> left_consumers;
  for (auto &task : tasks) {
    for (auto &in_tensor : task->in_tensors()) {
      left_consumers[in_tensor->id()].insert(in_tensor->consumers().begin(), in_tensor->consumers().end());
    }
  }

  MS_LOG(INFO) << "Finished Task Initialization";

  // Initializations for processing elements
  // Pick a sorting for processing elements
  // Implemented: SortByLoad, SortByAvailableStart
  // Only one structure to be used depending on argument; we define both here
  std::unordered_map<TaskType, std::set<ProcessingElement, SortByLoad>> PEs_load;
  std::unordered_map<TaskType, std::vector<ProcessingElement>> PEs_start;
  MS_LOG(INFO) << "Started Processing Element Initialization";
  size_t count = 0;
  InitializeProcessingElement(type_to_num_cores_map, count, PEs_load, PEs_start, pe_load_sort);
  MS_LOG(INFO) << "Finished Processing Element Initialization";

  // Task graph scheduling loop
  MS_LOG(INFO) << "Started Scheduling Main Loop";
  output.memory_peak = 0;
  Memory cur_mem_peak = 0;
  std::unordered_map<TaskType, Memory> last_workspace_memory;  // comp/comm for now
  last_workspace_memory[kComp] = 0;
  last_workspace_memory[kComm] = 0;
  Time last_comm_end = 0;
  while (!candidate_tasks.empty()) {
    // Select task and schedule it (memory-aware), save info for output
    TaskPtr selected_task = SelectTaskToSchedule(cur_mem_peak, &candidate_tasks, &last_workspace_memory);
    const auto &selected_id = selected_task->id();

    // Maintain memory peak information
    cur_mem_peak += selected_task->mem_impact() - last_workspace_memory[selected_task->gpto_type()];
    MS_LOG(DEBUG) << "Current memory peak " << cur_mem_peak << " after task " << selected_task->id();
    last_workspace_memory[selected_task->gpto_type()] = selected_task->workspace_memory();
    output.memory_peak = std::max(output.memory_peak, cur_mem_peak);

    // Selected PE and start time
    std::pair<PeId, Time> PE_and_time;
    if (pe_load_sort) {
      PE_and_time = SelectPEandTime(*selected_task, can_start[selected_id], &PEs_load[selected_task->gpto_type()]);
    } else {
      PE_and_time =
        SelectPEandTimeAvailableStart(*selected_task, can_start[selected_id], &PEs_start[selected_task->gpto_type()]);
    }
    const auto &sigma = PE_and_time.second;

    // Maintenance of task interval
    selected_task->set_start(sigma);
    selected_task->set_end(sigma + selected_task->weight());
    // New interval for task in output
    Interval new_interval{selected_id, selected_task->name(), selected_task->gpto_type(), selected_task->start(),
                          selected_task->end()};
    output.task_times.push_back(new_interval);
    // Update makespan
    output.makespan = std::max(output.makespan, selected_task->end());

    // Update memory impact values (no need for workspace memory removal here)
    for (auto &in_tensor : selected_task->in_tensors()) {
      const size_t &tid = in_tensor->id();
      left_consumers[tid].erase(selected_task);
      if (left_consumers[tid].size() == 1) {
        if (in_tensor->type() == kGraphOutput) {
          continue;
        }
        auto last_consumer = *(left_consumers[tid].begin());
        auto it = candidate_tasks.find(last_consumer);
        if (it != candidate_tasks.end()) {
          auto updated_candidate = candidate_tasks.extract(it);
          updated_candidate.value()->set_mem_impact(updated_candidate.value()->mem_impact() - in_tensor->weight());
          candidate_tasks.insert(std::move(updated_candidate));
        } else {
          last_consumer->set_mem_impact(last_consumer->mem_impact() - in_tensor->weight());
        }
      }
    }
    // Update out-tensors of selected node
    for (auto &out_tensor : selected_task->out_tensors()) {
      if (out_tensor->consumers().size() == 1 && out_tensor->type() != kGraphOutput) {
        auto last_consumer = *(out_tensor->consumers().begin());
        last_consumer->set_mem_impact(last_consumer->mem_impact() - out_tensor->weight());
      }
    }

    // Update candidate tasks
    candidate_tasks.erase(selected_task);

    // Update can_start with special processing for ConditionalSwitch/Gather cases
    if (selected_task->condition_gather()) {
      for (const auto &candidate : candidate_tasks) {
        can_start[candidate->id()] = std::max(can_start[candidate->id()], selected_task->end());
      }
    }

    if (common::AnfAlgo::IsCommunicationOp(selected_task->cnode())) {
      last_comm_end = selected_task->end();
    }

    for (const auto &successor : selected_task->children()) {
      const auto &succ_id = successor->id();
      can_start[succ_id] = std::max(can_start[succ_id], selected_task->end());
      if (successor->condition_switch()) {
        can_start[succ_id] = std::max(can_start[succ_id], last_comm_end);
      }
      unprocessed_parents[succ_id] -= 1;
      if (unprocessed_parents[succ_id] == 0) {
        candidate_tasks.insert(successor);
      }
    }
  }
  MS_LOG(INFO) << "Finished Scheduling Main Loop";
  MS_LOG(INFO) << "Makespan is " << output.makespan;
  MS_LOG(INFO) << "Peak mem is " << output.memory_peak;

  // Verification of scheduling solution (optional)
#if GPTO_DEBUG == 1
  if (VerifyScheduling(tasks)) {
    MS_LOG(INFO) << "Verification of Scheduling: SUCCESS";
  } else {
    MS_LOG(INFO) << "Verification of Scheduling: FAILURE";
  }
#endif

  return output;
}

bool gpto::VerifyScheduling(std::vector<std::shared_ptr<Task>> &tasks) {
  bool flag = true;
  MS_LOG(INFO) << "Start Verification of Scheduling";
  for (auto &task : tasks) {
    // Check if task is scheduled before its children
    for (auto child = task->children().begin(); child != task->children().end(); ++child) {
      if (!(task->start() < task->end() && task->end() <= (*child)->start() &&
            (*child)->start() < (*child)->end())) {  // assume open-rightpoint intervals and non-zero size
        MS_LOG(DEBUG) << "Verification violation: task " << task->id() << " [" << task->start() << "," << task->end()
                      << "] and task " << (*child)->id() << " [" << (*child)->start() << "," << (*child)->end() << "]";
        flag = false;
      }
    }
  }
  MS_LOG(INFO) << "End Verification of Scheduling";
  return flag;
}

bool gpto::VerifyDAG(std::vector<std::shared_ptr<Task>> &tasks) {
  // simple verifier that no directed cycle exists
  std::unordered_map<TaskId, bool> visited;
  std::unordered_map<TaskId, size_t> unprocessed_parents;
  std::deque<std::shared_ptr<Task>> to_visit;
  MS_LOG(INFO) << "Start Verification of DAG";
  for (auto &task : tasks) {
    const auto &id = task->id();
    visited[id] = false;
    unprocessed_parents[id] = task->parents().size();
    if (unprocessed_parents[id] == 0) {
      to_visit.push_back(task);
    }
  }
  while (!to_visit.empty()) {
    const auto selected_task = *(to_visit.begin());
    const auto &selected_id = selected_task->id();
    if (visited[selected_id]) {
      MS_LOG(INFO) << "Cycle including task " << selected_id;
      return false;
    } else {
      visited[selected_id] = true;
    }
    to_visit.pop_front();
    for (const auto &successor : selected_task->children()) {
      const auto &succ_id = successor->id();
      unprocessed_parents[succ_id] -= 1;
      if (unprocessed_parents[succ_id] == 0) {
        to_visit.push_back(successor);
      }
    }
  }
  MS_LOG(INFO) << "End Verification of DAG";

  return true;
}

void gpto::PrintLog(const SchedulingOutput &output, const std::vector<std::pair<TaskId, TaskId>> &dependencies,
                    const KernelGraphPtr &kernel_graph, const std::set<TensorPtr> &tensors) {
  const size_t graph_id = kernel_graph->graph_id();
  std::stringstream ss;
  ss << kernel_graph;
  std::ofstream out_file("gpto_out_" + std::to_string(graph_id) + "_" + ss.str() + ".log",
                         std::ios::out | std::ios::trunc);
  if (!out_file.is_open()) {
    MS_LOG(ERROR) << "Could not open comp_comm_scheduling_out.log";
    return;
  }

  // Print info for tasks
  const auto &tasks = output.task_times;
  for (const auto &task : tasks) {
    out_file << "TASK id=" << std::to_string(task.id) << ", name=" << task.name
             << ", type=" << std::to_string(task.gpto_type) << ", start=" << std::to_string(task.start)
             << ", end=" << std::to_string(task.end) << "\n";
  }
  // Print dependencies (or events depending on function used)
  for (const auto &dependency : dependencies) {
    const auto &source = dependency.first;
    const auto &dst = dependency.second;
    out_file << "DEPENDENCY " << std::to_string(source) << " " << std::to_string(dst) << "\n";
  }
  // Print tensor info
  // Change set of TensorPtr to vector of TensorPtr to be able to sort the list
  std::vector<TensorPtr> tensors_vec;
  std::copy(tensors.begin(), tensors.end(), back_inserter(tensors_vec));
  std::sort(tensors_vec.begin(), tensors_vec.end(),
            [](const TensorPtr lhs, const TensorPtr rhs) { return lhs->id() < rhs->id(); });
  for (const auto &tensor : tensors_vec) {
    std::string consumers = std::accumulate(tensor->consumers().begin(), tensor->consumers().end(), std::string{},
                                            [](std::string consumers_str, const auto &consumer) {
                                              return consumers_str += std::to_string(consumer->id()) + ";";
                                            });

    out_file << "TENSOR id=" << std::to_string(tensor->id()) << ", weight=" << std::to_string(tensor->weight())
             << ", source=" << std::to_string(tensor->source()->id()) << ", consumers=" << consumers << "\n";
  }

  out_file.close();
}

void gpto::PrintLogForILP(const SchedulingInput &input, const SchedulingOutput &output,
                          const KernelGraphPtr &kernel_graph, const Time lower, const std::set<TensorPtr> &tensors) {
  const size_t graph_id = kernel_graph->graph_id();
  std::stringstream ss;
  ss << kernel_graph;
  std::ofstream out_file("gpto_out_ilp_" + std::to_string(graph_id) + "_" + ss.str() + ".log",
                         std::ios::out | std::ios::trunc);
  if (!out_file.is_open()) {
    MS_LOG(ERROR) << "Could not open gpto_out file";
    return;
  }
  // Print info for tasks
  const auto &tasks = input.tasks;
  for (const auto &task : tasks) {
    out_file << "TASK id=" << std::to_string(task->id()) << ", name=" << task->name()
             << ", type=" << std::to_string(task->gpto_type()) << ", cost=" << std::to_string(task->weight())
             << ", top=" << std::to_string(task->top_level() - task->weight())
             << ", bottom=" << std::to_string(task->bottom_level() - task->weight()) << "\n";
  }

  // Print makespan and memory bounds
  out_file << "UPPER " << output.makespan << "\n";
  out_file << "LOWER " << lower << "\n";
  out_file << "SOFT_MEMORY_LIMIT " << SOFT_MEMORY_LIMIT << "\n";
  out_file << "HARD_MEMORY_LIMIT " << HARD_MEMORY_LIMIT << "\n";

  // Print edges
  for (const auto &task : tasks) {
    for (const auto &child : task->children()) {
      out_file << "EDGE " << std::to_string(task->id()) << " " << std::to_string(child->id()) << "\n";
    }
  }

  // Print same-type task pairs which can be executed in parallel
  std::vector<DynamicBitSet> nodes_dependency;
  gpto::ComputeAncestorsDescendants(tasks, nodes_dependency);
  for (size_t i = 0; i < tasks.size(); i++) {
    for (size_t j = i + 1; j < tasks.size(); j++) {
      const auto &task1 = tasks[i];
      const auto &task2 = tasks[j];
      if (task1->gpto_type() != task2->gpto_type()) continue;
      if (nodes_dependency[task2->id()].IsBitTrue(task1->id()) || nodes_dependency[task1->id()].IsBitTrue(task2->id()))
        continue;
      out_file << "NO_OVERLAP " << std::to_string(task1->id()) << " " << std::to_string(task2->id()) << "\n";
    }
  }
  // Print tensor info
  for (const auto &tensor : tensors) {
    std::string consumers = std::accumulate(tensor->consumers().begin(), tensor->consumers().end(), std::string{},
                                            [](std::string consumers_str, const auto &consumer) {
                                              return consumers_str += std::to_string(consumer->id()) + ";";
                                            });
    out_file << "TENSOR id=" << std::to_string(tensor->id()) << ", weight=" << std::to_string(tensor->weight())
             << ", source=" << std::to_string(tensor->source()->id()) << ", consumers=" << consumers << "\n";
  }

  out_file.close();
}

void gpto::ComputeAncestorsDescendants(const std::vector<std::shared_ptr<Task>> &tasks,
                                       std::vector<DynamicBitSet> &nodes_dependency) {
  // Assume tasks are sorted by id (ie in BFS order); if not, sort them
  // Do we need each node to be ancestor/descendant of itself? No (for now)
  size_t count = tasks.back()->id() + 1;
  for (size_t i = 0; i < count; i++) {
    (void)nodes_dependency.emplace_back(count);
  }
  for (const auto &task : tasks) {
    for (const auto &parent : task->parents()) {
      nodes_dependency[task->id()].SetBitTrue(parent.lock()->id());
      Union(&nodes_dependency[task->id()], &nodes_dependency[parent.lock()->id()]);
    }
    // Log message just for debugging
    MS_LOG(DEBUG) << "Task " << task->id() << " has " << nodes_dependency[task->id()].CountOnesNum() << "ancestors";
  }
}

void InsertEdges(const std::vector<CNodePtr> &cnode_vec, std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr) {
  for (size_t i = 0; i < cnode_vec.size(); ++i) {
    for (size_t j = 0; j < cnode_vec[i]->size(); ++j) {
      const auto &input_node = cnode_vec[i]->input(j)->cast<CNodePtr>();
      if ((*cnode_to_task_map_ptr).count(input_node) == 0) continue;

      ((*cnode_to_task_map_ptr)[cnode_vec[i]])->AddParent((*cnode_to_task_map_ptr)[input_node]);
      ((*cnode_to_task_map_ptr)[input_node])->AddChild((*cnode_to_task_map_ptr)[cnode_vec[i]]);
      MS_LOG(DEBUG) << "Edge " << (*cnode_to_task_map_ptr)[input_node]->id() << " "
                    << (*cnode_to_task_map_ptr)[cnode_vec[i]]->id();
      MS_LOG(DEBUG) << "Edge (UniqueName) " << input_node->UniqueName() << " " << cnode_vec[i]->UniqueName();
    }
  }
}

bool IsCubeKernel(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  static const std::unordered_set<std::string> kCubeKernelSet = {
    // matmul
    kMatMulOpName, kMatMulV2OpName, kBatchMatMulOpName, kBatchMatMulV2OpName,
    // conv
    kConv2DOpName, kConv3DOpName,
    // conv dx
    kConv2DBackpropInputOpName, kConv2DBackpropInputDOpName, kConv2DTransposeOpName, kConv2DTransposeDOpName,
    kDepthwiseConv2DBackpropInputOpName, kDepthwiseConv2DBackpropInputDOpName, kConv3DBackpropInputOpName,
    kConv3DBackpropInputDOpName, kConv3DTransposeOpName, kConv3DTransposeDOpName,
    // conv dw
    kConv2DBackpropFilterOpName, kConv2DBackpropFilterDOpName, kDepthwiseConv2DBackpropFilterOpName,
    kDepthwiseConv2DBackpropFilterDOpName, kConv3DBackpropFilterOpName, kConv3DBackpropFilterDOpName};

  auto op_name = common::AnfAlgo::GetCNodeName(node);
  return kCubeKernelSet.find(op_name) != kCubeKernelSet.end();
}

TaskType GetType(const CNodePtr cnode) {
  if (common::GetEnv("MS_ENABLE_GPTO_MODE") == "1") {
    return kComp;
  } else if (common::AnfAlgo::IsCommunicationOp(cnode)) {
    return kComm;
  } else if (common::GetEnv("MS_ENABLE_GPTO_MODE") == "2") {
    return kComp;
  } else {  // common::GetEnv("MS_ENABLE_GPTO_MODE") == "3" && cnode is not KComm
    return IsCubeKernel(cnode) ? kCube : kComp;
  }
}

TaskType GetRealType(const CNodePtr cnode) {
  if (common::AnfAlgo::IsCommunicationOp(cnode)) {
    return kComm;
  } else if (IsCubeKernel(cnode)) {
    return kCube;
  } else {
    return kComp;
  }
}

size_t GetAlignedSize(size_t original_size) {
  constexpr size_t alignment = 512;
  constexpr size_t alignment_complement = 31;
  size_t aligned_size =
    (original_size > 0) ? ((original_size + alignment + alignment_complement) / alignment) * alignment : 0;
  return aligned_size;
}

void ContractUnrealTasks(std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr) {
  MS_LOG(INFO) << "Start ContractUnrealTasks";
  for (auto it = (*cnode_to_task_map_ptr).begin(); it != (*cnode_to_task_map_ptr).end(); /* no increment */) {
    if (AnfUtils::IsRealKernel(it->first)) {
      ++it;
      continue;
    }

    auto &task_to_remove = it->second;
    auto &task_parents = task_to_remove->parents();
    auto &task_children = task_to_remove->children();

    if (task_parents.empty()) {  // Case no parents:  void --> Load --> Add     ==>     void --> Add
      for (auto &task_child : task_children) {
        task_child->RemoveParent(task_to_remove);
      }
      task_to_remove->ClearChildren();
    } else if (task_children
                 .empty()) {  // Case no children: Add --> MakeTuple --> Return --> void     ==>     Add --> void
      for (auto &task_parent : task_parents) {
        task_parent.lock()->RemoveChild(task_to_remove);
      }
      task_to_remove->ClearParents();
    } else {
      for (auto &task_parent : task_parents) {
        task_parent.lock()->RemoveChild(task_to_remove);
        for (auto &task_child : task_children) {
          task_parent.lock()->AddChild(task_child);
          task_child->AddParent(task_parent);
          task_child->RemoveParent(static_cast<std::weak_ptr<Task>>(task_to_remove));
        }
      }
      task_to_remove->ClearParents();
      task_to_remove->ClearChildren();
    }
    it = (*cnode_to_task_map_ptr).erase(it);
  }
  MS_LOG(INFO) << "End ContractUnrealTasks";
}

KernelWithIndex GetVisitKernelWithReturnType(const AnfNodePtr &ori_node, size_t ori_index,
                                             std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr) {
  auto prenode = common::AnfAlgo::VisitKernelWithReturnType(ori_node, ori_index, false);
  while (prenode.first->isa<CNode>() &&
         cnode_to_task_map_ptr->find(prenode.first->cast<CNodePtr>()) == cnode_to_task_map_ptr->end()) {
    auto cnode = prenode.first->cast<CNodePtr>();
    if (!common::AnfAlgo::IsNopNode(cnode) &&
        !(IsPrimitiveCNode(cnode, prim::kPrimMakeTuple) && common::AnfAlgo::GetInputNum(cnode) == 1)) {
      MS_LOG(INTERNAL_EXCEPTION) << "Node[" << ori_node->fullname_with_scope() << "] find input node["
                                 << cnode->fullname_with_scope()
                                 << "] doesn't exist in cnode_to_task map and is not a nop node!";
    }
    prenode = common::AnfAlgo::VisitKernelWithReturnType(cnode->input(1), 0, false);
  }
  return prenode;
}

void ExtractOutputWorkspaceTensors(const SchedulingInput &scheduling_input, std::set<TensorPtr> *tensors,
                                   const std::vector<TaskPtr> &tasks) {
  size_t tensor_count = 0;

  // Looping over tasks to obtain output and workspace tensors (somas style)
  for (auto &task : tasks) {
    const auto &kernel_mod = AnfAlgo::GetKernelMod(task->cnode());
    MS_EXCEPTION_IF_NULL(kernel_mod);

    // Extract each node's output tensors
    for (const auto &size : kernel_mod->GetOutputSizeList()) {
      Time weight = GetAlignedSize(size);
      if (weight == 0) {
        weight = GetAlignedSize(1);
      }
      std::shared_ptr<Tensor> new_tensor = std::make_shared<Tensor>(
        tensor_count, size, weight, task, kWorkspace);  // initially kWorkspace, since no consumers
      task->out_tensors().push_back(new_tensor);
      MS_LOG(DEBUG) << "New output tensor " << tensor_count << " source id " << task->id() << " weight " << weight;
      tensor_count++;
      tensors->insert(new_tensor);
    }

    // Extract each node's workspace tensor
    for (const auto &size : kernel_mod->GetWorkspaceSizeList()) {
      Time weight = GetAlignedSize(size);
      if (weight == 0) {
        weight = GetAlignedSize(1);
      }
      std::shared_ptr<Tensor> new_tensor = std::make_shared<Tensor>(tensor_count, size, weight, task, kWorkspace);
      task->workspace_tensors().push_back(new_tensor);
      MS_LOG(DEBUG) << "New workspace tensor " << tensor_count << " source id " << task->id() << " weight " << weight;
      tensor_count++;
      tensors->insert(new_tensor);
    }
  }
}

void ExtractRealTensors(const SchedulingInput &scheduling_input,
                        std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr, std::set<TensorPtr> *tensors) {
  const auto &tasks = scheduling_input.tasks;
  ExtractOutputWorkspaceTensors(scheduling_input, tensors, tasks);

  // Looping over tasks to obtain input tensors after all outputs have been saved
  parameter_size = 0;
  static std::unordered_set<void *> parameter_set;
  for (auto &task : tasks) {
    const auto &kernel = task->cnode();
    const auto &kernel_mod = AnfAlgo::GetKernelMod(kernel);
    MS_EXCEPTION_IF_NULL(kernel_mod);

    if (common::AnfAlgo::GetCNodeName(kernel) != kMemSetOpName) {  // standard input case
      const auto &input_size_list = AnfAlgo::GetNodeInputSizeList(kernel);
      auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
      for (size_t i = 0; i < input_tensor_num; i++) {
        auto input_node = kernel->input(i + 1);
        MS_EXCEPTION_IF_NULL(input_node);
        KernelWithIndex prenode_index = GetVisitKernelWithReturnType(input_node, 0, cnode_to_task_map_ptr);
        MS_EXCEPTION_IF_NULL(prenode_index.first);
        if (common::AnfAlgo::CheckPrimitiveType(prenode_index.first, prim::kPrimMakeTuple)) {
          MS_LOG(INTERNAL_EXCEPTION) << "Node " << kernel->fullname_with_scope() << "'s input node ["
                                     << input_node->DebugString() << "]'s input " << i << " is MakeTuple";
        }

        if (!AnfUtils::IsRealCNodeKernel(prenode_index.first)) {  // somas input parameter case
          MS_LOG(DEBUG) << "Input  [" << prenode_index.first->fullname_with_scope() << "] is not a real cnode kernel.";
          MS_LOG(DEBUG) << "Checking input parameter";
          auto op_name = common::AnfAlgo::GetCNodeName(kernel);
          TypeId input_origin_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(kernel, i);
          if ((op_name == kDynamicRNNOpName || op_name == kDynamicGRUV2OpName) && input_origin_type == kMetaTypeNone) {
            continue;
          }
          size_t input_size = 0;
          if (i >= input_size_list.size()) {
            MS_LOG(DEBUG) << "Node: " << kernel->fullname_with_scope() << " input idx: " << i
                          << " greater than the size of input_size_list: " << input_size_list.size()
                          << ", so use 0 as parameter size.";
          } else {
            input_size = input_size_list.at(i);
          }
          if (parameter_set.find(prenode_index.first.get()) == parameter_set.end()) {
            parameter_set.insert(prenode_index.first.get());
            parameter_size += input_size;
          }
          continue;
        }
        auto iter = cnode_to_task_map_ptr->find(prenode_index.first->cast<CNodePtr>());
        if (iter == cnode_to_task_map_ptr->end()) {
          MS_LOG(DEBUG) << "Kernel[" << kernel->fullname_with_scope() << "]'s input " << i << " ["
                        << prenode_index.first->fullname_with_scope() << "] not found in tasks";
          continue;
        }
        auto pre_task = iter->second;
        if (prenode_index.second > pre_task->out_tensors().size()) {
          MS_LOG(DEBUG) << "Output index " << prenode_index.second << " exceeds input node ["
                        << prenode_index.first->fullname_with_scope() << "]'s outputs size "
                        << pre_task->out_tensors().size();
          continue;
        }
        auto input_tensor = pre_task->out_tensors()[prenode_index.second];
        MS_EXCEPTION_IF_NULL(input_tensor);
        input_tensor->consumers().insert(task);
        task->in_tensors().push_back(input_tensor);
        MS_LOG(DEBUG) << "Tensor " << input_tensor->id() << " has new consumer " << task->id();
        if (input_tensor->type() == TensorType::kWorkspace) {
          input_tensor->set_type(TensorType::kSimple);
        }
        tensors->insert(input_tensor);  // TODO(someone) : remove eventually
      }
    } else {  // atomic clean input case
      auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
      for (size_t i = 0; i < input_tensor_num; i++) {
        auto pre_node = kernel->input(i + 1)->cast<CNodePtr>();
        MS_EXCEPTION_IF_NULL(pre_node);

        auto iter = cnode_to_task_map_ptr->find(pre_node);
        if (iter == cnode_to_task_map_ptr->end()) {
          MS_LOG(DEBUG) << "Kernel[" << kernel->fullname_with_scope() << "]'s input " << i << " ["
                        << pre_node->fullname_with_scope() << "] not found in tasks";
          continue;
        }
        auto pre_task = iter->second;

        if (common::AnfAlgo::HasNodeAttr(kAttrAtomicOutputIndexs, pre_node)) {  // clean output
          auto clean_output_indexs =
            common::AnfAlgo::GetNodeAttr<std::vector<size_t>>(pre_node, kAttrAtomicOutputIndexs);
          for (auto index : clean_output_indexs) {
            if (index > pre_task->out_tensors().size()) {
              MS_LOG(DEBUG) << "Output index " << index << " exceed input node [" << pre_node->fullname_with_scope()
                            << "]'s outputs size " << pre_task->out_tensors().size();
              continue;  // TODO(someone) : replace above INFO by INTERNAL_EXCEPTION and remove continue (everywhere)
            }
            auto input_tensor = pre_task->out_tensors()[index];
            MS_EXCEPTION_IF_NULL(input_tensor);
            task->in_tensors().push_back(input_tensor);
            //
            if (input_tensor->type() == TensorType::kWorkspace) {
              input_tensor->set_type(TensorType::kSimple);
            }
            input_tensor->consumers().insert(task);
            tensors->insert(input_tensor);  // TODO(someone) : remove eventually
                                            //
          }
        }

        if (common::AnfAlgo::HasNodeAttr(kAttrAtomicWorkspaceIndexs, pre_node)) {  // clean workspace
          auto clean_workspace_indexs =
            common::AnfAlgo::GetNodeAttr<std::vector<size_t>>(pre_node, kAttrAtomicWorkspaceIndexs);
          for (const auto &index : clean_workspace_indexs) {
            if (index > pre_task->out_tensors().size()) {
              MS_LOG(DEBUG) << "Workspace index " << index << " exceed input node [" << pre_node->fullname_with_scope()
                            << "]'s Workspace size " << pre_task->workspace_tensors().size();
              continue;
            }
            auto input_tensor = pre_task->workspace_tensors()[index];
            MS_EXCEPTION_IF_NULL(input_tensor);
            task->in_tensors().push_back(input_tensor);
            //
            if (input_tensor->type() == TensorType::kWorkspace) {
              input_tensor->set_type(TensorType::kSimple);
            }
            input_tensor->consumers().insert(task);
            tensors->insert(input_tensor);  // TODO(someone) : remove eventually (not use extra storage)
                                            //
          }
        }
      }
    }
  }
  parameter_set.clear();  // TODO(someone) : care for parameter_size/set only for root graph in no-inline case?
}

size_t CalculateVectorCost(CNodePtr cnode) {
  Time weight = 0;
  if (common::AnfAlgo::GetInputTensorNum(cnode) == 0) {
    return weight;
  }
  KernelWithIndex kernel_with_index_1 = common::AnfAlgo::GetPrevNodeOutput(cnode, 0);
  ShapeVector shape_1 = common::AnfAlgo::GetOutputInferShape(kernel_with_index_1.first, kernel_with_index_1.second);
  const TypeId type_1 = common::AnfAlgo::GetOutputInferDataType(kernel_with_index_1.first, 0);
  size_t type_size_1 = GetDataTypeSize(type_1);
  size_t compute_count = std::accumulate(shape_1.cbegin(), shape_1.cend(), 1, std::multiplies<size_t>{});
  weight = 0.5 + (compute_count * type_size_1 / 128);
  return weight;
}

size_t CalculateCubeCost(CNodePtr cnode) {
  Time weight = 0;
  // Get info of input 1
  size_t batch = 1;
  KernelWithIndex kernel_with_index_1 = common::AnfAlgo::GetPrevNodeOutput(cnode, 0);
  ShapeVector shape_1 = common::AnfAlgo::GetOutputInferShape(kernel_with_index_1.first, kernel_with_index_1.second);

  // Get info of input 2
  KernelWithIndex kernel_with_index_2 = common::AnfAlgo::GetPrevNodeOutput(cnode, 1);
  ShapeVector shape_2 = common::AnfAlgo::GetOutputInferShape(kernel_with_index_2.first, kernel_with_index_2.second);

  // Get info of output
  ShapeVector shape_out = common::AnfAlgo::GetOutputInferShape(cnode, 0);

  // Remove batch if operator is batchmatmul
  if (IsPrimitiveCNode(cnode, prim::kPrimBatchMatMul) || IsPrimitiveCNode(cnode, prim::kPrimBatchMatMulV2)) {
    batch = shape_1.front();
    if (shape_1.size() == 4) {
      shape_1.erase(shape_1.begin());
      shape_1.erase(shape_1.begin());
      shape_out.erase(shape_out.begin());
      shape_out.erase(shape_out.begin());
    } else {
      shape_1.erase(shape_1.begin());
      shape_2.erase(shape_2.begin());
      shape_out.erase(shape_out.begin());
    }
  }

  // Find MKN
  size_t k = 0;
  size_t m = 0;
  size_t n = 0;
  std::vector<size_t> tmp;
  std::copy(shape_1.begin(), shape_1.end(), back_inserter(tmp));
  for (auto dim : shape_2) {
    bool found_in_input = std::find(tmp.begin(), tmp.end(), dim) != tmp.end();
    bool found_in_output = std::find(shape_out.begin(), shape_out.end(), dim) != shape_out.end();
    if (found_in_input && k == 0 && !found_in_output) {
      k = dim;
      tmp.erase(std::remove(tmp.begin(), tmp.end(), dim), tmp.end());
    } else if (found_in_input && k == 0 && found_in_output && n != 0) {
      k = dim;
    } else {
      n = dim;
    }
  }
  m = tmp[0];

  // Get info of dtype
  const TypeId type_1 = common::AnfAlgo::GetOutputInferDataType(kernel_with_index_1.first, 0);
  size_t type_size_1 = GetDataTypeSize(type_1);

  weight = 21 + batch * m * k * n * type_size_1 / 8192;
  return weight;
}

size_t CalculateCommCost(CNodePtr cnode) {
  Time weight = 0;
  size_t output_num = AnfUtils::GetOutputTensorNum(cnode);
  size_t input_num = common::AnfAlgo::GetInputTensorNum(cnode);

  // For each operator we get the inputs and outputs
  // For each inputs, we multiply the shape to have the total size and we multiply the size by the data type
  // We then sum all inputs
  // If there is more than 1 output, we do the same for the outputs
  // If output == 1 then cost is 0. We then sum all outputs
  // We sum inputs cost + outputs cost
  for (size_t j = 0; j < input_num; j++) {
    KernelWithIndex kernel_with_index = common::AnfAlgo::GetPrevNodeOutput(cnode, j);
    if (dyn_cast<abstract::BaseShape>(kernel_with_index.first->Shape()) == nullptr ||
        dyn_cast<Type>(kernel_with_index.first->Type()) == nullptr) {
      MS_LOG(DEBUG) << "shape or type is nullptr, ignore";
      continue;
    }
    ShapeVector shape = common::AnfAlgo::GetOutputInferShape(kernel_with_index.first, kernel_with_index.second);
    if (shape.size() <= 0) continue;

    const TypeId type = common::AnfAlgo::GetOutputInferDataType(kernel_with_index.first, 0);
    if (type == kObjectTypeUMonad || type == kObjectTypeMonad || type == kObjectTypeFunction) continue;

    size_t type_size = GetDataTypeSize(type);
    weight += std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<size_t>()) * type_size;
  }

  if (output_num > 1) {
    for (size_t j = 0; j < output_num; j++) {
      ShapeVector shape = common::AnfAlgo::GetOutputInferShape(cnode, j);
      if (shape.size() <= 0) continue;

      const TypeId type = common::AnfAlgo::GetOutputInferDataType(cnode, j);
      if (type == kObjectTypeUMonad || type == kObjectTypeMonad || type == kObjectTypeFunction) continue;

      size_t type_size = GetDataTypeSize(type);
      weight += std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<size_t>()) * type_size;
    }
  }

  return weight;
}

size_t CalculateProfilingCost(const CNodePtr &cnode) {
  Time weight = 0;
  std::ifstream file;
  file.open(common::GetEnv("MS_ENABLE_GPTO_PROF_FILE"));

  std::string line;
  while (std::getline(file, line)) {
    std::istringstream s(line);
    std::string field;
    std::vector<std::string> fields;
    while (getline(s, field, ',')) {
      fields.push_back(field);
    }
    if (cnode->fullname_with_scope() == fields[0]) {
      weight = stoi(fields[3]);
      break;
    }
  }
  return weight;
}

void gpto::PrintLogBaseline(const SchedulingInput &input,
                            std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_gpto_map_ptr,
                            const KernelGraphPtr &kernel_graph) {
  const size_t graph_id = kernel_graph->graph_id();
  std::stringstream ss;
  ss << kernel_graph;
  std::ofstream out_file("comp_comm_scheduling_baseline_" + std::to_string(graph_id) + "_" + ss.str() + ".log",
                         std::ios::out | std::ios::trunc);
  if (!out_file.is_open()) {
    MS_LOG(ERROR) << "Could not open comp_comm_scheduling_baseline_" << graph_id << ".log";
    return;
  }

  std::unordered_map<TaskId, Time> taskid_to_end_value;
  std::unordered_map<TaskId, Time> taskid_to_start_value;
  size_t makespan = 0;
  const std::vector<CNodePtr> execution_order = kernel_graph->execution_order();
  for (size_t i = 0; i < execution_order.size(); i++) {
    const auto &cnode = execution_order[i];

    TaskPtr current_task = (*cnode_to_task_gpto_map_ptr)[cnode];

    // Find the latest executed task which has the same type as the current task
    TaskPtr last_task = nullptr;
    MS_LOG(DEBUG) << "Current value loop: " << i << " with node: " << execution_order[i]->UniqueName();
    for (int j = i - 1; j >= 0; j--) {
      MS_LOG(DEBUG) << "Current value loop j: " << j;
      TaskPtr tmp_task = (*cnode_to_task_gpto_map_ptr)[execution_order[j]];
      MS_LOG(DEBUG) << "With node: " << tmp_task->name();
      if (tmp_task->gpto_type() == current_task->gpto_type()) {
        MS_LOG(DEBUG) << "Found node same type";
        last_task = tmp_task;
        break;
      }
    }

    // Find the latest parent of the current task
    for (const auto &parent : (*cnode_to_task_gpto_map_ptr)[cnode]->parents()) {
      if (last_task == nullptr || taskid_to_end_value[parent.lock()->id()] >= taskid_to_end_value[last_task->id()]) {
        last_task = parent.lock();
        MS_LOG(DEBUG) << "Find parent " << last_task->name();
      }
    }

    if (last_task == nullptr) {
      last_task = current_task;
      taskid_to_start_value[current_task->id()] = 0;
      taskid_to_end_value[current_task->id()] = 0 + current_task->weight();
    } else {
      taskid_to_start_value[current_task->id()] = taskid_to_end_value[last_task->id()];
      taskid_to_end_value[current_task->id()] = taskid_to_start_value[current_task->id()] + current_task->weight();
    }

    size_t current_task_end = taskid_to_end_value[current_task->id()];

    if (current_task_end > makespan) {
      makespan = taskid_to_end_value[current_task->id()];
    }
    out_file << "TASK id=" << std::to_string(current_task->id()) << ", name=" << current_task->name()
             << ", type=" << std::to_string(current_task->gpto_type())
             << ", start=" << std::to_string(taskid_to_start_value[current_task->id()])
             << ", end=" << std::to_string(current_task_end) << "\n";
  }
  MS_LOG(INFO) << "Makespan of baseline is " + std::to_string(makespan);
  out_file.close();
}

void InitializeTaskInlineCondition(const CNodePtr &cnode, TaskPtr *task,
                                   std::unordered_map<TaskPtr, std::pair<size_t, size_t>> *switch_attribute_ids,
                                   std::unordered_map<TaskPtr, std::pair<size_t, size_t>> *gather_attribute_ids,
                                   size_t i) {
  (*task)->set_original_order(i);
  if (cnode->HasAttr(kInlineSubGraphName)) {  // ConditionSwitch
    (*task)->set_condition_switch(true);
    std::string s = cnode->GetAttr(kInlineSubGraphName)->ToString();
    std::string s1 = s.substr(s.find('(') + 1, s.find(',') - 1);
    std::string s2 = s.substr(s.find(',') + 1, s.find(')') - 1);
    (*switch_attribute_ids)[(*task)] = std::make_pair(std::stoll(s1.substr(s1.find("kernel_graph") + 12)),
                                                      std::stoll(s2.substr(s2.find("kernel_graph") + 12)));
    MS_LOG(DEBUG) << "Task ConditionSwitch " << (*task)->id() << " with attribute kInlineSubGraphName" << s;
  } else if (cnode->HasAttr(kAttrBranchGraphName)) {  // ConditionGather
    (*task)->set_condition_gather(true);
    std::string s = cnode->GetAttr(kAttrBranchGraphName)->ToString();
    std::string s1 = s.substr(s.find('(') + 1, s.find(',') - 1);
    std::string s2 = s.substr(s.find(',') + 1, s.find(')') - 1);
    (*gather_attribute_ids)[(*task)] = std::make_pair(std::stoll(s2.substr(s2.find("kernel_graph") + 12)),
                                                      std::stoll(s1.substr(s1.find("kernel_graph") + 12)));
    MS_LOG(DEBUG) << "Task ConditionGather " << (*task)->id() << " with attribute kAttrBranchGraphName" << s;
  }
}

struct Comp {
  bool operator()(const TaskPtr t1, const TaskPtr t2) const {
    return t1->depth() < t2->depth() || (t1->depth() == t2->depth() && t1->id() < t2->id());
  }
};

void UpdateTasksInlineCondition(std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr,
                                std::map<TaskPtr, TaskPtr, Comp> *switch_gather) {
  size_t count_condition = SIZE_MAX - 1;
  std::unordered_map<size_t, size_t> unprocessed_parents;
  std::queue<TaskPtr> tasks_to_visit;

  for (const auto &key_val : *cnode_to_task_map_ptr) {
    auto &task = key_val.second;
    unprocessed_parents[task->id()] = task->parents().size();
  }

  for (auto &it : (*switch_gather)) {
    const auto &switch_task = it.first;
    const auto &gather_task = it.second;
    MS_LOG(DEBUG) << "Assign subgraph id " << count_condition << " to tasks under ConditionSwitch task "
                  << switch_task->id() << " name " << switch_task->name()
                  << " up to (and including) ConditionGather task " << gather_task->id() << " name "
                  << gather_task->name();

    for (auto child : switch_task->children()) {
      if (child == gather_task) {
        child->set_subgraph_id(count_condition);
        MS_LOG(DEBUG) << "Assign subgraph id " << count_condition << " to task " << gather_task->id() << " name "
                      << gather_task->name();
      } else {
        tasks_to_visit.push(child);
      }
    }

    while (!tasks_to_visit.empty()) {
      const auto &selected_task = tasks_to_visit.front();
      selected_task->set_subgraph_id(count_condition);
      MS_LOG(DEBUG) << "Assign subgraph id " << count_condition << " to task " << selected_task->id() << " name "
                    << selected_task->name();
      if (selected_task->name().find("ConditionSwitch") != std::string::npos) {
        for (auto gather_child : (*switch_gather)[selected_task]->children()) {
          unprocessed_parents[gather_child->id()] -= 1;
          if (unprocessed_parents[gather_child->id()] == 0) {
            if (gather_child != gather_task) {
              tasks_to_visit.push(gather_child);
            } else {
              if (gather_task->subgraph_id() != count_condition) {
                gather_task->set_subgraph_id(count_condition);
                MS_LOG(DEBUG) << "Assign subgraph id " << count_condition << " to task " << gather_task->id()
                              << " name " << gather_task->name();
              }
            }
          }
        }
      } else {
        for (auto &child : selected_task->children()) {
          unprocessed_parents[child->id()] -= 1;
          if (unprocessed_parents[child->id()] == 0) {
            if (child != gather_task) {
              tasks_to_visit.push(child);
            } else {
              if (gather_task->subgraph_id() != count_condition) {
                gather_task->set_subgraph_id(count_condition);
                MS_LOG(DEBUG) << "Assign subgraph id " << count_condition << " to task " << gather_task->id()
                              << " name " << gather_task->name();
              }
            }
          }
        }
      }
      tasks_to_visit.pop();
    }
    count_condition--;
  }
}

SchedulingInput gpto::ExtractSchedulingInput(const std::vector<CNodePtr> &cnode_vec,
                                             std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr,
                                             std::set<std::shared_ptr<Tensor>> *tensors) {
  SchedulingInput scheduling_input;  // to fill in and return
  std::unordered_map<TaskPtr, std::pair<size_t, size_t>> switch_attribute_ids, gather_attribute_ids;

  // Create a task per node
  for (size_t i = 0; i < cnode_vec.size(); ++i) {
    const auto &cnode = cnode_vec[i];

    std::shared_ptr<Task> task =
      std::make_shared<Task>(i, GetRealType(cnode), GetType(cnode), cnode->fullname_with_scope());
    task->set_cnode(cnode);
    Time weight = 0;
    if (common::GetEnv("MS_ENABLE_GPTO_PROF_FILE") != "") {
      weight = CalculateProfilingCost(cnode);
    } else {
      if (!AnfUtils::IsRealKernel(cnode)) {  // CASE 1: not real kernel node
        weight = 1;
      } else if (task->real_type() == kComp) {  // CASE 2: comp node of type Vector
        weight = CalculateVectorCost(cnode);
      } else if (task->real_type() == kCube) {  // CASE 3: comp node of type Cube
        weight = CalculateCubeCost(cnode);
      } else {  // CASE 4: comm node
        weight = CalculateCommCost(cnode);
      }
    }

    task->AssignWeight(weight);

    // Start Step 1 ConditionSwitch/Gather for inline: save attributes
    InitializeTaskInlineCondition(cnode, &task, &switch_attribute_ids, &gather_attribute_ids, i);
    // End Step 1 ConditionSwitch/Gather for inline

    (*cnode_to_task_map_ptr)[cnode] = task;

    MS_LOG(DEBUG) << "Task " << task->id() << " with name " << cnode->UniqueName() << " and CNodePtr " << cnode
                  << " with weight " << task->weight() << " and type " << GetType(cnode);

    if (AnfUtils::IsRealKernel(
          cnode)) {  // only maintain real kernels in vector of tasks, the rest will be contracted later
      scheduling_input.tasks.push_back(task);
    }
  }

  InsertEdges(cnode_vec, cnode_to_task_map_ptr);
  ContractUnrealTasks(cnode_to_task_map_ptr);
  ExtractRealTensors(scheduling_input, cnode_to_task_map_ptr, tensors);

  // Start Step 2 ConditionSwitch/Gather for inline: identify matching switch/gather pairs

  ComputeDepthAndTopLevel(scheduling_input.tasks);  // if kept here, do not call again later in Process()

  std::map<TaskPtr, TaskPtr, Comp> switch_gather;
  for (auto &switch_it : switch_attribute_ids) {
    const auto &switch_task = switch_it.first;
    auto switch_pair = switch_it.second;

    std::unordered_map<TaskPtr, std::pair<size_t, size_t>>::iterator gather_it;
    for (gather_it = gather_attribute_ids.begin(); gather_it != gather_attribute_ids.end(); ++gather_it) {
      if (gather_it->second == switch_pair) {
        break;
      }
    }
    if (gather_it == gather_attribute_ids.end()) {
      MS_LOG(INTERNAL_EXCEPTION) << "Could not find matching ConditionGather for a given ConditionSwitch "
                                 << switch_pair;
    }
    const auto &gather_task = gather_it->first;
    switch_gather[switch_task] = gather_task;
    MS_LOG(DEBUG) << "Mapped ConditionSwitch task " << switch_task->id() << " to ConditionGather task "
                  << gather_task->id();
  }
  // End Step 2 ConditionSwitch/Gather for inline
  UpdateTasksInlineCondition(cnode_to_task_map_ptr, &switch_gather);
  // Start Step 3 ConditionSwitch/Gather for inline: traverse each Condition/Switch gather block to assign proper ids
  // for scheduling Assumption 1: switch and nodes before gather have no predecessors/descendants outside the block
  // Assumption 2: conditional switch does not have conditional gather as a child

  // End Step 3 ConditionSwitch/Gather for inline

  return scheduling_input;
}

Memory gpto::MemoryLowerBound(std::vector<std::shared_ptr<Task>> &tasks, std::vector<DynamicBitSet> &nodes_dependency,
                              std::set<std::shared_ptr<Tensor>> &tensors) {
  Memory max_lb = 0;

  for (const auto &task : tasks) {
    Memory task_lb = 0;
    for (const auto &tensor : tensors) {
      if (tensor->ref_out() || tensor->weight() == 0) {
        continue;
      }
      const auto &source = tensor->source();
      const auto &consumers = tensor->consumers();

      if (task == source || consumers.count(task) > 0) {  // tensor is source or consumer of task
        task_lb += tensor->weight();
      } else {
        if (nodes_dependency[task->id()].IsBitTrue(source->id())) {
          if (tensor->type() == kGraphOutput) {  // semilifelong end logic
            task_lb += tensor->weight();
          } else {
            if (std::any_of(consumers.cbegin(), consumers.cend(),
                            [&](auto &consumer) { return nodes_dependency[consumer->id()].IsBitTrue(task->id()); })) {
              task_lb += tensor->weight();
              break;
            }
          }
        }
      }
    }
    task->set_lower_bound(task_lb);
    max_lb = std::max(max_lb, task_lb);
  }
  MS_LOG(INFO) << "Memory Lower bound for tensors " << max_lb << " (" << max_lb / (kKilo * kKilo) << " MB)";
  return max_lb;
}

void gpto::GraphOutputProcess(const KernelGraphPtr &graph,
                              std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr) {
  size_t count = 0;
  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(graph->output());
  auto &cnode_to_task_map = *cnode_to_task_map_ptr;
  for (auto &output : outputs) {
    auto output_with_index = common::AnfAlgo::FetchRealNodeSkipMonadControl(output);
    auto output_kernel = output_with_index.first;
    MS_EXCEPTION_IF_NULL(output_kernel);
    while (AnfUtils::IsRealCNodeKernel(output_kernel) &&
           cnode_to_task_map.find(output_kernel->cast<CNodePtr>()) == cnode_to_task_map.end()) {
      auto cnode = output_kernel->cast<CNodePtr>();
      if (!common::AnfAlgo::IsNopNode(cnode)) {
        MS_LOG(INTERNAL_EXCEPTION) << "Node[" << cnode->fullname_with_scope()
                                   << "] doesn't exist in cnode_to_task_map and is not a nop node!!!";
      }
      output_with_index = common::AnfAlgo::VisitKernelWithReturnType(cnode->input(1), 0, false);
      output_kernel = output_with_index.first;
    }

    if (!AnfUtils::IsRealCNodeKernel(output_kernel)) {
      continue;
    }

    auto output_index = output_with_index.second;
    auto iter = cnode_to_task_map.find(output_kernel->cast<CNodePtr>());
    if (iter != cnode_to_task_map.end()) {
      auto &node = iter->second;
      MS_EXCEPTION_IF_NULL(node);
      if (output_index <= node->out_tensors().size()) {
        auto &tensor = node->out_tensors()[output_index];
        tensor->set_type(kGraphOutput);  // if need_reuse_graph_output (default is true), then treat as semilifelong
                                         // end, otherwise set to 0
        MS_LOG(DEBUG) << "GPTO Tensor " << tensor->id() << " with size " << tensor->weight() << " is kGraphOutput";
        count++;
      } else {
        MS_LOG(INTERNAL_EXCEPTION) << "Graph's output node " << output_kernel->fullname_with_scope()
                                   << "'s output index" << output_index << " is larger than its output tensor number "
                                   << node->out_tensors().size();
      }
    } else {
      MS_LOG(INTERNAL_EXCEPTION) << "Can't find task for graph output node " << output_kernel->fullname_with_scope();
    }
  }
  MS_LOG(INFO) << "Found " << count << " graph output tensors for GPTO";
}

void gpto::RefNodeProcess(const KernelGraphPtr &graph, std::unordered_map<CNodePtr, TaskPtr> *cnode_to_task_map_ptr) {
  auto &cnode_to_task_map = *cnode_to_task_map_ptr;
  auto &kernel_cnodes = graph->execution_order();
  size_t total_output_size = 0;
  size_t total_input_size = 0;
  std::vector<std::pair<TensorPtr, TensorPtr>> in_out_vector;

  // Loop to obtain ref node pairs
  for (const auto &kernel : kernel_cnodes) {
    auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
    if (kernel_mod == nullptr) {
      MS_LOG(WARNING) << "Kernel mode is NULL Of " << kernel->fullname_with_scope();
      continue;
    }
    auto output_sizes = kernel_mod->GetOutputSizeList();
    size_t output_index = 0;
    for (const auto &size : output_sizes) {
      auto out_index = output_index;
      output_index++;
      session::AnfWithOutIndex out_pair(kernel, out_index);
      if (graph->IsInRefOutputMap(out_pair)) {
        auto origin_pair = graph->GetRefCorrespondOutput(out_pair);
        MS_EXCEPTION_IF_NULL(origin_pair.first);
        auto &node = cnode_to_task_map[kernel];
        MS_EXCEPTION_IF_NULL(node);
        auto output_tensor = node->out_tensors()[out_index];
        MS_EXCEPTION_IF_NULL(output_tensor);
        total_output_size += size;

        if (!AnfUtils::IsRealCNodeKernel(origin_pair.first)) {
          output_tensor->set_type(kGraphInput);
          output_tensor->set_weight(0);
          continue;
        }

        if (cnode_to_task_map.find(origin_pair.first->cast<CNodePtr>()) == cnode_to_task_map.end()) {
          auto cnode = origin_pair.first->cast<CNodePtr>();
          if (!common::AnfAlgo::IsNopNode(cnode)) {
            MS_LOG(INTERNAL_EXCEPTION) << "Node[" << origin_pair.first->fullname_with_scope() << "] find input node["
                                       << cnode->fullname_with_scope()
                                       << "] doesn't exist in nodes_map and is not a nop node!!!!";
          }
          origin_pair = common::AnfAlgo::VisitKernelWithReturnType(cnode->input(1), 0, false);
        }
        if (!origin_pair.first->isa<CNode>()) {
          MS_LOG(INTERNAL_EXCEPTION) << "The origin_pair.first is not a cnode. Info origin_pair.first: "
                                     << origin_pair.first->DebugString();
        }
        auto ori_node = origin_pair.first->cast<CNodePtr>();
        auto ori_index = origin_pair.second;
        if (cnode_to_task_map.find(ori_node.get()->cast<CNodePtr>()) == cnode_to_task_map.end()) {
          MS_LOG(EXCEPTION)
            << "The ori_node is not included in cnode_to_task_map constructed from exec_order of graph. Info ori_node: "
            << ori_node->DebugString();
        }
        auto &repeat_node = cnode_to_task_map[ori_node];
        MS_EXCEPTION_IF_NULL(repeat_node);
        auto input_tensor = repeat_node->out_tensors()[ori_index];
        MS_EXCEPTION_IF_NULL(input_tensor);
        output_tensor->set_ref_out(true);
        if (output_tensor->source()->id() == 755) {
          MS_LOG(DEBUG) << "REFOUT " << output_tensor->id() << " " << output_tensor->type() << " "
                        << output_tensor->source()->id();
        }
        input_tensor->set_ref_in(true);
        output_tensor->set_ref_in_tensor(input_tensor);
        input_tensor->ref_out_tensors().insert(output_tensor);
        input_tensor->ref_out_tensors_sources().insert(output_tensor->source());
        in_out_vector.push_back(std::make_pair(input_tensor, output_tensor));
        total_input_size += input_tensor->weight();

        MS_LOG(DEBUG) << "RefNode: input " << input_tensor->id() << " output " << output_tensor->id();
      }
    }
  }

  // Loop to update ref node tensor sizes and update graph logic
  for (auto &in_out : in_out_vector) {
    auto input_tensor = in_out.first;
    auto output_tensor = in_out.second;

    if (input_tensor->original_weight() == 0 || output_tensor->original_weight() == 0) {
      input_tensor->set_weight(0);
      output_tensor->set_weight(0);
    } else if (input_tensor->weight() < output_tensor->weight()) {
      // input_tensor->set_weight(output_tensor->weight()); // TODO(someone) : optimize peak memory estimate special
      // cases
      output_tensor->set_weight(0);
    }

    for (auto &out_consumer : output_tensor->consumers()) {
      input_tensor->consumers().insert(out_consumer);
      auto it = std::find(out_consumer->in_tensors().begin(), out_consumer->in_tensors().end(), output_tensor);
      if (it != out_consumer->in_tensors().end()) {
        out_consumer->in_tensors().erase(it);
      }
      out_consumer->in_tensors().push_back(input_tensor);
    }
    auto it = std::find(output_tensor->source()->out_tensors().begin(), output_tensor->source()->out_tensors().end(),
                        output_tensor);
    output_tensor->source()->out_tensors().erase(it);
  }
  MS_LOG(DEBUG) << "Special Tensor total size: RefNode: input " << total_input_size << " output " << total_output_size;
}

void GPTO(const KernelGraphPtr &kernel_graph, std::vector<std::pair<CNodePtr, CNodePtr>> *events) {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);

  if (common::GetEnv("MS_ENABLE_GPTO_MEMORY_LIMIT") != "") {
    SOFT_MEMORY_LIMIT = static_cast<Memory>(stoll(common::GetEnv("MS_ENABLE_GPTO_MEMORY_LIMIT")) * kGBToByte);
  } else {
    SOFT_MEMORY_LIMIT = static_cast<Memory>(context->get_param<float>(MS_CTX_MAX_DEVICE_MEMORY) * kGBToByte);
  }
  HARD_MEMORY_LIMIT = static_cast<Memory>(context->get_param<float>(MS_CTX_MAX_DEVICE_MEMORY) * kGBToByte);

  MS_LOG(INFO) << "Soft Memory value: " << SOFT_MEMORY_LIMIT;
  MS_LOG(INFO) << "Hard Memory value: " << HARD_MEMORY_LIMIT;

  MS_EXCEPTION_IF_NULL(kernel_graph);

  MS_LOG(INFO) << "Start Scheduling Subgraph " << kernel_graph << " with id " << kernel_graph->graph_id()
               << " and Execution order size " << kernel_graph->execution_order().size();

  std::list<CNodePtr> cnode_list = kernel_graph->GetOrderedCnodes();
  std::vector<CNodePtr> cnode_vec(cnode_list.cbegin(), cnode_list.cend());
  std::unordered_map<CNodePtr, TaskPtr> cnode_to_task;
  std::set<std::shared_ptr<Tensor>> tensors;  // TODO(someone) : remove this data structure eventually to save
                                              // memory/time: only use out_tensors/in_tensors within tasks

  MS_LOG(INFO) << "Start ExtractSchedulingInput";
  SchedulingInput scheduling_input = gpto::ExtractSchedulingInput(cnode_vec, &cnode_to_task, &tensors);
  MS_LOG(INFO) << "End ExtractSchedulingInput";
  if (scheduling_input.tasks.size() == 0) {
    MS_LOG(WARNING) << "Scheduling input doesn't have tasks to continue... skip";
    return;
  }

  MS_LOG(INFO) << "Start Graph Output Process";
  gpto::GraphOutputProcess(kernel_graph,
                           &cnode_to_task);  //  kGraphOutput: "semilifelong end" functionality by default in memory
                                             //  estimated in source's memory impact and never "deallocated"
  MS_LOG(INFO) << "End Graph Output Process";

  MS_LOG(INFO) << "Start Ref Node Process";
  gpto::RefNodeProcess(kernel_graph, &cnode_to_task);
  MS_LOG(INFO) << "End Ref Node Process";

  MS_LOG(INFO) << "Start GPTO Process";
  auto scheduling_output = gpto::Process(scheduling_input, tensors);
  MS_LOG(INFO) << "End GPTO Process";

  if (scheduling_output.makespan == SIZE_MAX) {
    MS_LOG(EXCEPTION)
      << "Hard memory limit is not satisfied by any solution's memory estimate, exiting GPTO...";  // TODO(someone) :
                                                                                                   // return
                                                                                                   // success/failure
                                                                                                   // flag, and, if
                                                                                                   // failure, continue
                                                                                                   // withe base
                                                                                                   // scheduling and
                                                                                                   // event generation
    return;
  }

#if GPTO_DEBUG == 1
  MS_LOG(INFO) << "Start Baseline Greedy Scheduling";
  gpto::PrintLogBaseline(scheduling_input, &cnode_to_task, kernel_graph);
  MS_LOG(INFO) << "End Baseline Greedy Scheduling";

  // Memory lower bound (optional: for analysis only)
  std::vector<DynamicBitSet> nodes_dependency;

  MS_LOG(INFO) << "Start Compute Ancestors Descendants";
  gpto::ComputeAncestorsDescendants(scheduling_input.tasks, nodes_dependency);
  MS_LOG(INFO) << "End Compute Ancestors Descendants";

  MS_LOG(INFO) << "Start Memory Lower Bound";
  gpto::MemoryLowerBound(scheduling_input.tasks, nodes_dependency, tensors);
  MS_LOG(INFO) << "End Memory Lower Bound";
#endif

  // Update execution order based on computed schedule
  std::vector<Interval> task_times = scheduling_output.task_times;
  std::sort(task_times.begin(), task_times.end(),
            [](Interval x, Interval y) { return x.start < y.start || (x.start == y.start && x.end < y.end); });
  std::vector<CNodePtr> new_order;
  std::transform(task_times.cbegin(), task_times.cend(), std::back_inserter(new_order),
                 [&cnode_vec](const auto &interval) { return cnode_vec[interval.id]; });

  kernel_graph->set_execution_order(new_order);

  // Get dependencies (events) corresponding to computed schedule
  std::vector<std::pair<TaskId, TaskId>> dependencies = gpto::ScheduleToEvents(scheduling_output);
  std::transform(dependencies.cbegin(), dependencies.cend(), std::back_inserter((*events)),
                 [&cnode_vec](const auto &dep) { return std::make_pair(cnode_vec[dep.first], cnode_vec[dep.second]); });

#if GPTO_DEBUG == 1
  MS_LOG(INFO) << "Start GPTO PrintGraphExecuteOrder";
  kernel_graph->PrintGraphExecuteOrder();
  MS_LOG(INFO) << "End GPTO PrintGraphExecuteOrder";

  // Output log file with all info (scheduling and events)
  MS_LOG(INFO) << "Start printing output log file";
  gpto::PrintLog(scheduling_output, dependencies, kernel_graph, tensors);
  MS_LOG(INFO) << "End printing output log file";
#endif
}
}  // namespace opt
}  // namespace mindspore
