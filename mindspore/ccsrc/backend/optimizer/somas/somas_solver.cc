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

#include <cstdio>
#include <utility>
#include <string>

#include "backend/optimizer/somas/somas_solver.h"
#include "backend/optimizer/somas/somas.h"

namespace mindspore {
namespace somas {

Status SomasSolver::Solving(std::unordered_map<size_t, SomasSolverTensorDesc *> *pHQtensors,
                            std::unordered_map<size_t, SomasSolverTensorDesc *> *ptensors, Array *pConstraints,
                            const vector<vector<size_t>> &continuous_v, bool bVerifySolution, bool ball,
                            uint32_t sorting, uint32_t offsetpicking, uint32_t algorithm) {
  Status retval = SUCCESS;

  Solver *pSolver = NULL;

  try {
    size_t maxIndex = 0;
    std::unordered_map<size_t, SomasSolverTensorDesc *> &tensors = *ptensors;
    std::unordered_map<size_t, SomasSolverTensorDesc *>::iterator max =
      std::max_element(tensors.begin(), tensors.end(),
                       [](const std::pair<size_t, SomasSolverTensorDesc *> &a,
                          const std::pair<size_t, SomasSolverTensorDesc *> &b) { return a.first < b.first; });
    maxIndex = max->first;
    if (maxIndex > pConstraints->Rows() - 1) {
      MS_LOG(WARNING) << "ERROR: MaxIndex invalid, MaxIndex " << maxIndex << ", Rows " << pConstraints->Rows();
      return FAILED;
    }
    MS_LOG(INFO) << "Filling in constraints matrix..";
    uint32_t continuous_cnt = 0;

    // creating S Lists
    for (auto &aux : continuous_v) {
      for (uint32_t i = 0; i < aux.size() - 1; i++) {
        uint32_t index1 = aux[i];
        uint32_t index2 = aux[i + 1];
        if (NULL == tensors[index1]) {
          MS_LOG(WARNING) << "NULL tensor received in continuous constraint (tensor index " << index1 << ")";
          Finalize(pSolver, pConstraints);
          return FAILED;
        }
        if (NULL == tensors[index2]) {
          MS_LOG(WARNING) << "NULL tensor received in continuous constraint (tensor index " << index2 << ")";
          Finalize(reinterpret_cast<void *>(pSolver), reinterpret_cast<void *>(pConstraints));
          return FAILED;
        }

        (*pConstraints)(index1, index2) = 0;  // if the are continuous, they cannot overlap
        (*pConstraints)(index2, index1) = 2;
        if (tensors[index1]->pright_)
          MS_LOG(WARNING) << "Warning:tensor " << index1
                          << " already has a right tensor (id: " << tensors[index1]->pright_->index_;
        if (tensors[index2]->pleft_)
          MS_LOG(WARNING) << "Warning:tensor " << index2
                          << " already has a left tensor (id: " << tensors[index2]->pleft_->index_;

        tensors[index1]->pright_ = tensors[index2];
        tensors[index2]->pleft_ = tensors[index1];
        continuous_cnt++;
      }
    }
    continuous_cnt++;

    pSolver = new Solver(tensors, pConstraints);
    pSolver->SetAlgorithmStrategy(algorithm);
    pSolver->SetSortingStrategy(sorting);
    pSolver->SetOffsetStrategy(offsetpicking);
    pSolver->SetAllStrategies(ball);

    if (NULL == pSolver) {
      MS_LOG(WARNING) << "SomasSolver::Solving could not allocate memory for Solver* pointer";
      Finalize(pSolver, pConstraints);
      return FAILED;

    } else {
      pSolver->VerifySolution(bVerifySolution);

      if (SUCCESS == (pSolver->Memory_allocation_solver())) {
        max_offset_ = pSolver->GetUpperbound();
        MS_LOG(INFO) << "SomasSolver::Solving SUCCESS";
        MS_LOG(INFO) << "SomasSolver::Solving RESULT: " << max_offset_ << " (" << max_offset_ / (1024. * 1024. * 1024.)
                     << " GB)";
      }

      Log(tensors, pConstraints, continuous_v);  // uncomment if needed
      pSolver->Verify(pHQtensors);
      Finalize(pSolver, pConstraints);
    }
  } catch (const std::exception &e) {
    MS_LOG(EXCEPTION) << "SomasSolver::Solving FAILED: " << e.what();
    Finalize(pSolver, pConstraints);
    retval = FAILED;
  }

  return retval;
}

void SomasSolver::Finalize(void *pSolver, void *pConstraints) {
  if (pSolver) {
    delete reinterpret_cast<Solver *>(pSolver);
    // pSolver = NULL;
  }
}
void SomasSolver::Log(const unordered_map<size_t, SomasSolverTensorDesc *> &tensors, Array *pConstraints,
                      const vector<vector<size_t>> &continuous_v) {
  MS_LOG(INFO) << "SomasSolver::Log Writing somas-input.txt..";
  FILE *fi = fopen("somas-input.txt", "w");

  for (auto &t : tensors) fprintf(fi, "T %zu %zu %d\n", t.second->index_, t.second->size_, t.second->blifelong_);

  for (auto &t1 : tensors) {
    // if(t1.second->blifelong_==1)
    //   continue;
    for (auto &t2 : tensors) {
      // if(t2.second->blifelong_==1)
      // continue;
      size_t idx1 = t1.first;
      size_t idx2 = t2.first;
      if ((idx1 != idx2) && (*pConstraints)(idx1, idx2) == 1) fprintf(fi, "C %zu %zu\n", idx1, idx2);
    }
  }
  char buff[256];
  for (auto &s : continuous_v) {
    fprintf(fi, "S");
    std::string str;
    for (auto idx : s) {
      snprintf(buff, sizeof(buff), " %zu", idx);
      str += buff;
    }
    fprintf(fi, "%s\n", str.c_str());
  }
  fclose(fi);

  MS_LOG(INFO) << "SomasSolver::Log Writing somas-output.txt..";
  FILE *fo = fopen("somas-output.txt", "w");

  for (auto &t : tensors) {
    SomasSolverTensorDesc *tensor = t.second;
    int continuous = 0;
    if (tensor->pleft_ == NULL && tensor->pright_ != NULL)
      continuous = 1;
    else if (tensor->pleft_ != NULL && tensor->pright_ != NULL)
      continuous = 2;
    else if (tensor->pleft_ != NULL && tensor->pright_ == NULL)
      continuous = 3;
    bool sized_aligned = tensor->size_ % 512 == 0;
    bool offset_aligned = tensor->offset_ % 512 == 0;

    fprintf(fo, "\ntensor_id=%zu\tsize=%zu\toffset=%zu\tcontinuous=%d\tsized_aligned=%d\toffset_aligned=%d",
            tensor->index_, tensor->size_, tensor->offset_, continuous, sized_aligned, offset_aligned);
  }
  fclose(fo);

  MS_LOG(INFO) << "SomasSolver::Log done";
}
}  // namespace somas
}  // namespace mindspore
