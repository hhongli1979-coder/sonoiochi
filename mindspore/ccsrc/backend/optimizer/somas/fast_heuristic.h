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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_FAST_HEURISTIC_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_FAST_HEURISTIC_H_

#include <cstddef>
#include <list>
#include <cstring>
#include <cassert>
#include <numeric>
#include <vector>
#include <stack>
#include <set>
#include <unordered_map>
#include <chrono>
#include <algorithm>
#include <utility>

#include "backend/optimizer/somas/somas_solver.h"
#include "utils/ms_context.h"

using std::pair;
using std::set;
using std::stack;
using std::unordered_map;
using std::vector;

namespace mindspore {
namespace somas {
class Interval {
 private:
  size_t m_a;
  size_t m_b;

 public:
  Interval() { m_a = m_b = 0; }
  explicit Interval(SomasSolverTensorDesc *t) {
    m_a = t->offset_;
    m_b = m_a + t->size_;
  }
  Interval(const size_t &a, const size_t &b) {
    m_a = a;
    m_b = b;
  }
  bool intersect(const Interval &i) { return (in(i.m_a) || in(i.m_b)); }
  bool in(const size_t &a) { return ((a > m_a) && (a < m_b)); }
  Interval intersection(const Interval &i) {
    if (m_a < i.m_a)
      return Interval(m_a, i.m_b);
    else
      return Interval(i.m_a, m_b);
  }
  void merge(const Interval &i) {
    m_a = std::min(m_a, i.m_a);
    m_b = std::max(m_b, i.m_b);
  }
  size_t &lb() { return m_a; }
  size_t &ub() { return m_b; }
  bool contains(size_t width) { return (m_b - m_a) >= width; }
  bool contains(const Interval &a) { return ((a.m_a >= m_a) && (a.m_b <= m_b)); }
  Interval &operator=(const Interval &in) {
    m_a = in.m_a;
    m_b = in.m_b;
    return *this;
  }
};

class BlockTensor {
 public:
  SomasSolverTensorDesc *m_pStartTensor;
  unordered_map<uint32_t,
                std::set<pair<size_t, size_t>, bool (*)(const pair<size_t, size_t> &, const pair<size_t, size_t> &)>>
    offsetscandidates;
  uint32_t m_currentSol;
  bool m_breallocate;
  unordered_map<uint32_t, size_t> offsets;
  size_t m_size;
  BlockTensor()
      : m_pStartTensor(NULL), offsetscandidates(), m_currentSol(0), m_breallocate(true), offsets(), m_size(0) {}

  BlockTensor &operator=(const BlockTensor &bt) {
    m_breallocate = bt.m_breallocate;
    m_currentSol = 0;
    m_pStartTensor = bt.m_pStartTensor;
    offsetscandidates = bt.offsetscandidates;
    offsets = bt.offsets;
    m_size = bt.m_size;
    return *this;
  }
  void log() {
    SomasSolverTensorDesc *p = m_pStartTensor;
    MS_LOG(DEBUG) << "Block of Tensors [" << m_pStartTensor->index_ << "]\nsize:  " << m_size << "Tensors:";
    while (p) {
      MS_LOG(DEBUG) << "[" << p->index_ << "," << p->size_ << "]";
      p = p->pright_;
    }
  }
  bool Alone() const { return ((NULL == m_pStartTensor->pright_) && (NULL == m_pStartTensor->pleft_)); }
};

class Footprint {
 private:
  size_t m_offset;
  vector<BlockTensor *> m_starts;
  Footprint *m_pnext;
  size_t m_alignment;
  uint32_t m_branching_strategy;
  uint32_t m_algorithm;

 public:
  uint32_t m_solId;

  Footprint() : m_offset(0), m_starts(), m_pnext(NULL), m_alignment(0), m_branching_strategy(0), m_algorithm(0) {}
  void setAlignment(const size_t &a) { m_alignment = a; }
  void setBranchingStrategy(uint32_t bs) { m_branching_strategy = bs; }
  //    void getBranchingStrategy(){return m_branching_strategy;}
  void setCurrentSol(uint32_t solId) { m_solId = solId; }
  void setAlgortihm(uint32_t algorithm) { m_algorithm = algorithm; }
  void addStart(BlockTensor *elemIndex) {  // for(auto t:m_starts){if(t->m_pStartTensor->index_ ==
                                           // elemIndex->m_pStartTensor->index_) { assert(false); }};
    m_starts.push_back(elemIndex);
  }
  void addElem(BlockTensor *block, const size_t &offset);
  Footprint *Next() { return m_pnext; }
  vector<BlockTensor *> &getStarts() { return m_starts; }
  void Destroy();
  const size_t getOffset() { return m_offset; }
  void setOffset(const size_t &offset) { m_offset = offset; }
  bool findOffset(Array *constraints, const BlockTensor &block, size_t *offset);
  void ConstrainedBLocks(Array *constraints, const BlockTensor &b1, const BlockTensor &b2,
                         vector<Interval> *oInterval_l);
  void Merge(vector<Interval> *l_interval, stack<Interval> *l_merged);
  bool findFirst(stack<Interval> *merged, const BlockTensor &block, size_t *offset);
  size_t Result();
  void printStats();
};

class FastHeuristic {
 private:
  size_t m_alignment;
  size_t m_TensorsAllocated;

 public:
  FastHeuristic() {
    m_TensorsAllocated = 0;
    m_alignment = 512;
  }
  void setAlignment(const size_t &a) { m_alignment = a; }
  void Destroy();
  bool Eval(  // unordered_map<size_t, SomasSolverTensorDesc *> &tensors_m,
    vector<BlockTensor> *block_tensors_v, Footprint *pFootprint, Array *pConstraints);
};
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_FAST_HEURISTIC_H_
