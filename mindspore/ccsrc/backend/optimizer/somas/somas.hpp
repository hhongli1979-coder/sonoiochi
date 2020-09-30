/**
 * Copyright 2020 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_HPP_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_HPP_

#include "somas_solver.hpp"
#include <string>
#include <algorithm>
#include <vector>
#include "fast_heuristic.hpp"

namespace mindspore {
namespace somas {
class Solver {
 private:
  /// Calculate the upper bound of the memory usage given the input tensors
  std::unordered_map<size_t, SomasSolverTensorDesc *> &m_tensors;
  vector<BlockTensor> m_blockTensors_v;
  Array *m_pConstraints;
  size_t m_upperbound;
  size_t m_timing;
  size_t m_lifelongmemory;
  bool m_bverify;
  bool m_ball;
  uint m_bestSol;
  uint m_best_sort;
  uint m_best_branching;
  uint m_sort_strategy;
  uint m_branching_strategy;
  uint m_sol_count;
  uint m_algorithm;

  size_t FindSolutions();
  size_t Search(Footprint *pFootprint, std::chrono::time_point<std::chrono::system_clock> &startimer);
  void AppendLifelongTensors();
  void Destroy(Footprint *pFootprint);

 public:
  /// Interface Function: receive parameters, creates the model to solve and then save the result
  Solver(std::unordered_map<size_t, SomasSolverTensorDesc *> &tensors, Array *pConstraints)
      : m_tensors(tensors),
        m_pConstraints(pConstraints),
        m_upperbound(SIZE_MAX),
        m_lifelongmemory(0),
        m_ball(true),
        m_bestSol(0),
        m_sort_strategy(0),
        m_branching_strategy(0),
        m_sol_count(0),
        m_algorithm(0) {}
  ~Solver(){};
  // Solver()=default;
  Status memory_allocation_solver();
  Status Verify();
  bool Verify(const size_t &upperbound);
  Status Verify(unordered_map<size_t, SomasSolverTensorDesc *> *pTensor_map);
  void VerifySolution(const bool bverify) { m_bverify = bverify; }
  void sortTensors();
  void buildBlocks();
  void Clean();
  size_t upperBound() { return m_upperbound; }
  void setBestSolution() { restoreSolution(m_bestSol); };
  void restoreSolution(uint sol_id);
  void setSortingStrategy(uint sort_strategy) { m_sort_strategy = sort_strategy; }
  void setOffsetStrategy(uint branching_strategy) { m_branching_strategy = branching_strategy; }
  void setAlgorithmStrategy(uint algorithm_strategy) { m_algorithm = algorithm_strategy; }
  void setAllStrategies(bool bst) { m_ball = bst; }
};
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_HPP_
