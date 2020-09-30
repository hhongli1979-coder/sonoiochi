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

#include "cstdio"
#include <string>
#include <vector>
#include <algorithm>
#include "somas.hpp"
#include <ctime>
#include <chrono>
#include "fast_heuristic.hpp"

using namespace std;
namespace mindspore {
namespace somas {
string sorting[5] = {"only sizes      ", "size & smaller index", "size & smaller constr.", "size & greater index",
                     "size & greater constr."};
string branching[4] = {"bestfit", "smallest", "largest", "worstfit"};
string algorithm_type[2] = {"Shared Objects", "Single Object"};

Status Solver::memory_allocation_solver() {
  auto start = std::chrono::system_clock::now();

  Status retval = SUCCESS;
  size_t best = SIZE_MAX;
  size_t worst = 0;
  size_t best_timing = SIZE_MAX;
  uint best_branching = 0;
  uint best_sorting = 0;
  uint best_algorithm = 0;
  uint best_sol = 0;

  if (m_ball) {  // loop over 40 heuristics
    buildBlocks();
    Clean();
    printf("\n\033[1;38mtime\tSol#\tResult\t\t\t\tAlgorithm\tSorting Strategy\tOffset Strategy\033[0m");
    for (m_algorithm = 0; m_algorithm < 2; m_algorithm++)
      for (m_sort_strategy = 0; m_sort_strategy < 5; m_sort_strategy++) {
        sortTensors();
        for (m_branching_strategy = 0; m_branching_strategy < 4; m_branching_strategy++) {
          Clean();
#ifdef DEBUG_TIMING
          std::cout << "\nTiming Start " << m_tensors.size() << " Tensors";
          auto start = std::chrono::system_clock::now();
#endif
          m_upperbound = FindSolutions();
#ifdef DEBUG_TIMING
          std::cout
            << "\nElapsed time of upper bound testing: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count()
            << " ms";
          start = std::chrono::system_clock::now();
#endif
          if (m_upperbound > worst) {
            worst = m_upperbound;
          }
          // if (m_upperbound < best || (m_upperbound == best && m_timing < best_timing)) {
          if (m_upperbound < best || m_upperbound == best) {
            best = m_upperbound;
            best_algorithm = m_algorithm;
            best_branching = m_branching_strategy;
            best_sorting = m_sort_strategy;
            best_sol = m_sol_count;
            best_timing = m_timing;
          }
          Verify();
          m_sol_count++;
        }
      }

    m_upperbound = best;
    auto end = std::chrono::system_clock::now();

    size_t total_time = std::chrono::duration_cast<std::chrono::milliseconds>((end - start)).count();

    printf("\n\n\033[1;38mSOMAS SOLVER RESUME:\033[0m");
    printf("\n\033[1;38mBest Solution\033[0m:[%d/%d] ", 1 + best_sol, m_sol_count);
    printf("\n\033[1;38mBest result\033[0m:%zu Bytes %4.3f GB (%4.3f GB + %4.3f GB from lifelong tensors)", best,
           (best) / (1024. * 1024. * 1024.), (best - m_lifelongmemory) / (1024. * 1024. * 1024),
           m_lifelongmemory / (1024. * 1024. * 1024.));
    printf("\n\033[1;38mBest timing\033[0m:%zu ms", best_timing);
    printf("\n\033[1;38mBest algorithm\033[0m: %s", algorithm_type[best_algorithm].c_str());
    printf("\n\033[1;38mBest sorting strategy\033[0m: %s", sorting[best_sorting].c_str());
    printf("\n\033[1;38mBest offset strategy\033[0m: %s", branching[best_branching].c_str());
    printf("\n\033[1;38mTime elapsed\033[0m: %zu ms\n", total_time);
    printf("\n\033[1;38mspread:\033[0m% 4.2f %%", (double)((worst - best) / (double)best * 100.));
    m_bestSol = best_sol;
    setBestSolution();
  } else {
    printf("\nAlgorithm strategy:%s", algorithm_type[m_algorithm].c_str());
    printf("\nSorting strategy:%s", sorting[m_sort_strategy].c_str());
    printf("\nOffset stratey:%s", branching[m_branching_strategy].c_str());
    buildBlocks();
    sortTensors();
    m_upperbound = FindSolutions();
    Verify();
  }
  return retval;
}

Status Solver::Verify() {
  Status retval = SUCCESS;
  if (m_bverify) {
    printf("\nVerifying solution..");

    if (!Verify(m_upperbound)) {
      printf("\n\033[1;31mSolver Allocation Memory Check FAILS\033[0m");
      retval = FAILED;
    } else {
      printf("\n\033[1;32mSolver Allocation Memory Check SUCCESS !!\033[0m");
      printf("\n\033[1;32mResult :%zu (%4.3f GB)\033[0m", m_upperbound, (m_upperbound) / (1024. * 1024. * 1024.));
      retval = SUCCESS;
    }
  }

  return retval;
}

Status Solver::Verify(unordered_map<size_t, SomasSolverTensorDesc *> *pTensor_map) {
  Status retval = SUCCESS;
  if (NULL == pTensor_map) return retval;
  printf("\nVerifying HQ Solution..");
  printf("\nChecking tensors id, sizes..");

  for (auto ptensor : *pTensor_map) {
    if (m_tensors.count(ptensor.first) == 0)
      printf("\nHQ Tensor id %zu does not exists", ptensor.first);
    else if (m_tensors[ptensor.first]->size_ != ptensor.second->size_) {
      size_t HQ_index = ptensor.first;
      size_t HQ_size = ptensor.second->size_;
      size_t index = ptensor.first;
      size_t size = m_tensors[ptensor.first]->size_;
      printf("HQ Tensor Id: %zu with size: %zu is different from Tensor Id: %zu size: %zu", HQ_index, HQ_size, index,
             size);
    }
  }

  printf("\nChecking HQ Solution..");
  m_tensors = *pTensor_map;
  retval = Verify(m_upperbound) == 0 ? FAILED : SUCCESS;
  return retval;
}
bool Solver::Verify(const size_t &upperbound) {
#ifdef DEBUG_TIMING
  auto start = std::chrono::system_clock::now();
#endif
  bool retval = true;
  size_t result = 0;
  SomasSolverTensorDesc *t1;
  SomasSolverTensorDesc *t2;

  for (auto t1_ : m_tensors) {
    // skip output tensors
    //    if (t1_.second->output_) continue;
    // check alignment
    result = std::max(result, t1_.second->size_ + t1_.second->offset_);
    for (auto t2_ : m_tensors) {
      t1 = t1_.second;
      t2 = t2_.second;
      if (t1->index_ == t2->index_) continue;
      //      if (t2->output_) continue;
      bool blifelong = (t1->blifelong_ || t2->blifelong_) && (t1->index_ != t2->index_);
      if ((*m_pConstraints)(t1->index_, t2->index_) == 2) {  // continusous
        // t1 must be continous to t2
        bool bcontinuous = t1->offset_ == (t2->offset_ + t2->size_);
        if (!bcontinuous) {
          printf("\ncContinuous constraint violation in tensors %ld and %ld", t1->index_, t2->index_);
          printf("\noff_%zu(%zu)==off_%zu(%zu)+size_%zu(%zu)==%zu", t1->index_, t1->offset_, t2->index_, t2->offset_,
                 t2->index_, t2->size_, t2->offset_ + t2->size_);
          retval = false;
          // assert(false);
        }
      } else if (blifelong || (*m_pConstraints)(t1->index_, t2->index_) == 1) {  // non overlap constraint
        size_t t1_ub = t1->offset_ + t1->size_;
        size_t t2_ub = t2->offset_ + t2->size_;
        bool b_overlap_lb = ((t2->offset_ >= t1->offset_) && (t2->offset_ < t1_ub));
        bool b_overlap_ub = ((t2_ub > t1->offset_) && (t2_ub < t1_ub));
        bool b_overlap = b_overlap_lb || b_overlap_ub;
        bool biszerosized = t1->size_ == 0 || t2->size_ == 0;
        if (b_overlap && !biszerosized /*&&!bistensorfiltered*/) {
          printf("\nNon-overlap constraint violation in tensors %ld and %ld", t1->index_, t2->index_);
          retval = false;
        }
      }
    }
  }
  if (upperbound != result) {
    printf("\nERROR Invalid upperbound result --> Footprint Result:%zu Tensor Result:%zu", m_upperbound,
           result + m_lifelongmemory);
    retval = false;
  }
#ifdef DEBUG_TIMING
  std::cout << "\nElapsed time of Fast Heuristic Check: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count()
            << " ms";
  start = std::chrono::system_clock::now();
#endif

  return retval;
}

void Solver::buildBlocks() {
  // build block tensors lists
#ifdef DEBUG_VERBOSE
  printf("\n-----------------------------------------------------------------------");
  printf("\n Building block of tensors");
  printf("\n-----------------------------------------------------------------------");
#endif

  m_lifelongmemory = 0;
  ulong tensors_block_count = 0;
  for (auto tensor : m_tensors) {
    SomasSolverTensorDesc *pTensor = tensor.second;
    if (pTensor->bblocked_) continue;
    //    if (pTensor->output_) {
    //      pTensor->offset_ = 0;
    //      continue;
    //    }
    if (pTensor->blifelong_) {
      m_lifelongmemory += pTensor->size_;
      continue;
    }
    // move to the left
    while (pTensor->pleft_) pTensor = pTensor->pleft_;

    // set start tensor
    BlockTensor bTensor;
    bTensor.m_breallocate = true;
    bTensor.m_pStartTensor = pTensor;
    // find size
    bTensor.m_size = 0;

    do {
      bTensor.m_size += pTensor->size_;
      pTensor->bblocked_ = true;
      pTensor = pTensor->pright_;
      tensors_block_count++;
    } while (NULL != pTensor);

    // add to the list
    this->m_blockTensors_v.emplace_back(bTensor);
  }

  if (tensors_block_count != m_tensors.size())
    printf("\n%d lifelong tensors found", (int)(m_tensors.size() - tensors_block_count));
#ifdef DEBUG_VERBOSE
  for (auto &b : m_blockTensors_v) b.log();
#endif
}

void Solver::Clean() {
  for (auto &block : m_blockTensors_v) {
    block.m_breallocate = true;
    auto pTensor = block.m_pStartTensor;
    while (pTensor) {
      pTensor->offset_ = 0;
      pTensor = pTensor->pright_;
    }
  }
  m_upperbound = SIZE_MAX;
}
void Solver::sortTensors() {  // need to sort the tensors for Fast Heuristic

  // sort blocktensors

#ifdef DEBUG_VERBOSE

  printf("\n-----------------------------------------------------------------------");
  printf("\nSorting Blocks of tensor, strategy: %s", sorting[m_sort_strategy].c_str());
  printf("\n-----------------------------------------------------------------------");
#endif
  switch (m_sort_strategy) {
    case 0: {  // sizes
      sort(m_blockTensors_v.begin(), m_blockTensors_v.end(),
           [](const BlockTensor &t1, const BlockTensor &t2) { return t1.m_size > t2.m_size; });
      break;
    }
    case 1: {  // sizes and smaller index
      sort(m_blockTensors_v.begin(), m_blockTensors_v.end(), [](const BlockTensor &t1, BlockTensor &t2) {
        return t1.m_size > t2.m_size ||
               (t1.m_size == t2.m_size && t1.m_pStartTensor->index_ < t2.m_pStartTensor->index_);
      });
      break;
    }
    case 2: {  // sizes and smaller constraints
      sort(m_blockTensors_v.begin(), m_blockTensors_v.end(), [](const BlockTensor &t1, BlockTensor &t2) {
        return t1.m_size > t2.m_size ||
               (t1.m_size == t2.m_size && t1.m_pStartTensor->constraints_ < t2.m_pStartTensor->constraints_);
      });
      break;
    }
    case 3: {  // sizes and greater index
      sort(m_blockTensors_v.begin(), m_blockTensors_v.end(), [](const BlockTensor &t1, BlockTensor &t2) {
        return t1.m_size > t2.m_size ||
               (t1.m_size == t2.m_size && t1.m_pStartTensor->index_ > t2.m_pStartTensor->index_);
      });
      break;
    }
    case 4: {  // sizes and greater constraints
      sort(m_blockTensors_v.begin(), m_blockTensors_v.end(), [](const BlockTensor &t1, BlockTensor &t2) {
        return t1.m_size > t2.m_size ||
               (t1.m_size == t2.m_size && t1.m_pStartTensor->constraints_ > t2.m_pStartTensor->constraints_);
      });
      break;
    }
  }
#if DEBUG_VERBOSE
  for (auto &block : m_blockTensors_v) block.log();
#endif
}

void Solver::restoreSolution(uint sol_id) {
  // printf("\nBest solution found id--->%d",m_bestSol);

  for (auto block : m_blockTensors_v) {
    if (block.offsets.count(sol_id) == 0) assert(0);
    size_t bestOffset = block.offsets[sol_id];
    size_t offset = bestOffset;
    SomasSolverTensorDesc *pTensor = block.m_pStartTensor;

    while (pTensor) {
      pTensor->offset_ = offset;
      offset += pTensor->size_;
      pTensor = pTensor->pright_;
    }
  }
}
size_t Solver::Search(Footprint *pFootprint, std::chrono::time_point<std::chrono::system_clock> &startimer) {
  size_t retval = 0;
  // find solution

  std::chrono::time_point<std::chrono::system_clock> endtimer;
  FastHeuristic fh;
  char aux[255];
  // printf("\nCalling FastSolver Search for %ld tensors ",m_blockTensors_v.size());
  auto start = std::chrono::system_clock::now();
  if (fh.Eval(m_tensors, m_blockTensors_v, pFootprint, m_pConstraints)) {
    retval = pFootprint->Result();
    auto end = std::chrono::system_clock::now();
    m_timing = std::chrono::duration_cast<std::chrono::milliseconds>((end - start)).count();
    if (m_ball) {
      sprintf(aux,
              "\n%zu ms\t%02d/40\t\033[1;32m%ld\033[0m Bytes (%4.3f "
              "GB)\t\033[1;38m%s\033[0m\t\033[1;38m%s\033[0m\t\033[1;38m%s\033[0m",
              m_timing, m_sol_count + 1, retval, retval / 1073741824., algorithm_type[m_algorithm].c_str(),
              sorting[m_sort_strategy].c_str(), branching[m_branching_strategy].c_str());
      printf("%s", aux);
    }
  } else {
    sprintf(aux, "\033[1;31mFastSolver could not find solution\033[0m");
    printf("\n%s", aux);
  }
  endtimer = std::chrono::system_clock::now();

  if (retval < m_upperbound) {
    m_upperbound = retval;
    m_bestSol = pFootprint->m_solId;
    m_best_branching = m_branching_strategy;
    m_best_sort = m_sort_strategy;
  }

  return m_upperbound;
}

void Solver::AppendLifelongTensors() {
#ifdef DEBUG_VERBOSE
  printf("\n-----------------------------------------------------------------------------------------------------");
  printf("\nAppending lifelong tensors to solution");
  printf("\n-----------------------------------------------------------------------------------------------------");
#endif
  size_t offset = m_upperbound;
  for (auto t_ : m_tensors) {
    SomasSolverTensorDesc *pTensor = t_.second;
    if (pTensor->blifelong_) {
      pTensor->offset_ = offset;
      offset += pTensor->size_;
    }
  }
  m_upperbound += m_lifelongmemory;
#ifdef DEBUG_VERBOSE
  printf("\n%zu Bytes from lifelong tensors added to solution", m_lifelongmemory);
#endif
}
size_t Solver::FindSolutions() {
#ifdef DEBUG_VERBOSE
  printf("\n--------------------------------------------------------------------------------");
  printf("\nstart allocating blocks,offset strategy:%s", branching[m_branching_strategy].c_str());
  printf("\n--------------------------------------------------------------------------------");
#endif
  std::chrono::time_point<std::chrono::system_clock> starttimer;
  starttimer = std::chrono::system_clock::now();

  Footprint *pFootprint = new Footprint();
  pFootprint->setBranchingStrategy(m_branching_strategy);
  pFootprint->setCurrentSol(m_sol_count);
  pFootprint->setAlgortihm(m_algorithm);
  Search(pFootprint, starttimer);
  AppendLifelongTensors();
  Destroy(pFootprint);
  return m_upperbound;
}
void Solver::Destroy(Footprint *pFootprint) {
  while (NULL != pFootprint) {
    if (NULL != pFootprint->Next()) {
      Footprint *p = pFootprint;
      pFootprint = pFootprint->Next();
      delete p;
      p = NULL;

    } else {
      delete pFootprint;
      pFootprint = NULL;
    }
  }
}

}  // namespace somas
}  // namespace mindspore
