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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_FAST_HEURISTIC_H
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_FAST_HEURISTIC_H

#include "backend/optimizer/somas/fast_heuristic.h"

#include <stack>
#include <algorithm>
#include <utility>

namespace mindspore {
namespace somas {
// offset picking heuristics
bool SmallestFit(const pair<size_t, size_t> &a, const pair<size_t, size_t> &b) {
  return a.first < b.first || (a.first == b.first && a.second < b.second);
}
bool LargestFit(const pair<size_t, size_t> &a, const pair<size_t, size_t> &b) {
  return a.first > b.first || (a.first == b.first && a.second < b.second);
}
bool BestFit(const pair<size_t, size_t> &a, const pair<size_t, size_t> &b) {
  return a.second < b.second || (a.second == b.second && a.first < b.first);
}
bool WorstFit(const pair<size_t, size_t> &a, const pair<size_t, size_t> &b) {
  return a.second > b.second || (a.second == b.second && a.first < b.first);
}
size_t SharedObjects(Footprint *p) { return p->Next()->getOffset(); }
size_t SingleObject(Footprint *p) { return SIZE_MAX; }
const size_t fittings_number = 4;
const size_t algorithms_number = 2;
bool (*g_pBranching[fittings_number])(const pair<size_t, size_t> &a, const pair<size_t, size_t> &b) = {
  BestFit, SmallestFit, LargestFit, WorstFit};
size_t (*algorithm[algorithms_number])(Footprint *p) = {SharedObjects, SingleObject};

size_t Footprint::Result() {
  std::shared_ptr<Footprint> pFootprint = shared_from_this();
  size_t upperbound = 0;
  uint32_t total_footprints = 0;
  while (NULL != pFootprint) {
    pFootprint->printStats();

    upperbound = pFootprint->getOffset();
    pFootprint = pFootprint->Next();
    total_footprints++;
  }

  MS_LOG(DEBUG) << total_footprints << " footprints allocated";

  return upperbound;
}
bool Footprint::findFirst(stack<Interval> *merged, const BlockTensor &block, size_t *offset) {
  bool bfound = false;
  std::set<pair<size_t, size_t>, bool (*)(const pair<size_t, size_t> &a, const pair<size_t, size_t> &b)>
    offsetcandidates(g_pBranching[m_branching_strategy]);
  size_t gap = 0;

  Interval a;
  Interval it;

  a.ub() = algorithm[m_algorithm](this);
  while (!(*merged).empty()) {
    it = (*merged).top();
    (*merged).pop();
    a.lb() = it.ub();
    if (a.contains(block.m_size)) {
      gap = a.ub() - a.lb() - block.m_size;
      offsetcandidates.emplace(pair<size_t, size_t>(a.lb(), gap));
    }
    a.ub() = it.lb();
  }
  a.lb() = m_offset;
  gap = a.ub() - a.lb() - block.m_size;
  if (a.contains(block.m_size)) offsetcandidates.emplace(pair<size_t, size_t>(a.lb(), gap));

  if (offsetcandidates.size() > 0) {
    *offset = (*offsetcandidates.begin()).first;
    m_pnext->m_offset = std::max(m_pnext->m_offset, *offset + block.m_size);
    offsetcandidates.erase(offsetcandidates.begin());
    bfound = true;
  }

  return bfound;
}
void Footprint::Merge(vector<Interval> *interval_v, stack<Interval> *s) {
  sort((*interval_v).begin(), (*interval_v).end(),
       [](Interval &i1, Interval &i2) { return (i1.lb() < i2.lb()) || (i1.lb() == i2.lb() && i1.ub() < i2.ub()); });
  (*s).push((*interval_v)[0]);

  for (size_t i = 1; i < (*interval_v).size(); i++) {
    Interval &top = (*s).top();
    Interval &b = (*interval_v)[i];
    if (top.ub() < b.lb())
      (*s).push(b);

    else if (top.ub() < b.ub())
      top.ub() = b.ub();
  }

  return;
}
void Footprint::ConstrainedBLocks(const std::shared_ptr<Array> &constraints, const BlockTensor &b1,
                                  const BlockTensor &b2, vector<Interval> *oInterval) {
  // propagate
  size_t acum = m_offset;

  for (SomasSolverTensorDesc *p1 = b1.m_pStartTensor; NULL != p1; p1 = p1->pright_) {
    for (SomasSolverTensorDesc *p2 = b2.m_pStartTensor; NULL != p2; p2 = p2->pright_) {
      if ((*constraints)(p1->index_, p2->index_) == 1) {
        Interval a = Interval(acum, acum + p1->size_);
        Interval b = Interval(p2);
        if (a.lb() < b.ub()) {
          (*oInterval).emplace_back(b);
        }
      }
    }
    acum += p1->size_;
  }
}
bool Footprint::findOffset(const std::shared_ptr<Array> &constraints, const BlockTensor &block, size_t *offset) {
  bool bretval = true;
  vector<Interval> l_interval;

  const size_t intervals_estimation = 1000;
  l_interval.reserve(intervals_estimation * sizeof(Interval));

  *offset = m_offset;
  bretval = true;

  // transform constrained tensors in non eligible intervals
  for (size_t i = 0; i < m_starts.size(); i++) {
    if (block.Alone() && m_starts[i]->Alone() &&
        (*constraints)(block.m_pStartTensor->index_, m_starts[i]->m_pStartTensor->index_)) {
      if (m_algorithm != 1 && i == 0) return false;
      Interval It = Interval(m_starts[i]->m_pStartTensor);
      l_interval.emplace_back(It);
    } else {
      ConstrainedBLocks(constraints, block, *m_starts[i], &l_interval);  // solve multiple tensor blocks
    }
  }
  // merge non-eligible intervals and find a slot to allocate the tensor block
  if (!l_interval.empty()) {
    stack<Interval> l_mergedIntervals;
    Merge(&l_interval, &l_mergedIntervals);
    bretval = findFirst(&l_mergedIntervals, block, offset);
  }

  return bretval;
}
void Footprint::addElem(BlockTensor *block, const size_t &offset) {
  if (m_pnext == NULL) {
    m_pnext = std::make_shared<Footprint>();
    size_t newoffset = m_offset + block->m_size;
    m_pnext->setOffset(newoffset);
    m_pnext->setAlignment(m_alignment);
    m_pnext->m_solId = m_solId;
    m_starts.clear();
    MS_LOG(DEBUG) << "Creating footprint at offset: " << m_offset;
  }

  addStart(block);
  size_t offset1 = offset;
  SomasSolverTensorDesc *tensor = block->m_pStartTensor;
  MS_LOG(DEBUG) << "Allocating block: " << tensor->index_ << " in offset: " << offset;
  pair<uint32_t, size_t> sol_offset;
  sol_offset.first = block->m_currentSol;
  sol_offset.second = offset;
  if (block->offsets.count(sol_offset.first))
    MS_LOG(WARNING) << "Warning addElem: Offset overwritten at solution " << block->m_currentSol << " for block "
                    << block->m_pStartTensor->index_;
  block->offsets.insert(sol_offset);
  while (tensor) {
    tensor->offset_ = offset1;
    offset1 += tensor->size_;

    MS_LOG(DEBUG) << tensor->index_ << " " << tensor->size_ << " " << tensor->offset_;
    tensor = tensor->pright_;
  }
}
void Footprint::printStats() { MS_LOG(DEBUG) << "Footprint blocks: " << m_starts.size() << " \toffset: " << m_offset; }
bool FastHeuristic::Eval(  // unordered_map<size_t, SomasSolverTensorDesc *> &tensors_m,
  vector<BlockTensor> *block_tensors_v, std::shared_ptr<Footprint> pFootprint,
  const std::shared_ptr<Array> &pConstraints) {
  auto start = std::chrono::system_clock::now();

  std::shared_ptr<Footprint> p = pFootprint;
  bool bpushed = false;
  uint32_t startscount = 0;
  size_t offset = pFootprint->getOffset();
  m_TensorsAllocated = 0;
  SomasSolverTensorDesc *tensor = NULL;

  for (size_t i = 0; i < (*block_tensors_v).size(); i++) {
    BlockTensor &block = (*block_tensors_v)[i];
    if (block.m_breallocate == false) {
      offset = block.m_pStartTensor->offset_;
      pair<uint32_t, size_t> aux;
      aux.first = pFootprint->m_solId;
      aux.second = block.m_pStartTensor->offset_;
      if (block.offsets.count(aux.first)) {
        MS_LOG(WARNING) << "Warning: Offset overwritten at solution " << aux.first << " for block "
                        << block.m_pStartTensor->index_;
      }
      block.offsets.insert(aux);
      continue;
    }
    bpushed = false;
    p = pFootprint;
    block.m_currentSol = pFootprint->m_solId;
    while (!bpushed) {
      if (p->findOffset(pConstraints, block, &offset)) {
        p->addElem(&block, offset);
        startscount++;
        tensor = block.m_pStartTensor;
        while (tensor) {
          m_TensorsAllocated++;
          tensor = tensor->pright_;
        }
        bpushed = true;
        break;
      }
      // go to the next footprint slot
      if (NULL != p->Next()) {
        p = p->Next();
      } else if (bpushed == false) {  // something went wrong
        MS_LOG(WARNING) << "Could not allocate memory for tensor: " << tensor->index_;
        return false;
      }
    }
  }

  MS_LOG(DEBUG)
    << "\nElapsed time of Fast Heuristic search: "
    << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count() << " ms";
  return true;
}
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_FAST_HEURISTIC_H
