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
#include "somas_solver.hpp"
#include "somas.hpp"

namespace mindspore {
namespace somas {

Status SomasSolver::Solving(std::unordered_map<size_t, SomasSolverTensorDesc *> *pHQtensors,
                            std::unordered_map<size_t, SomasSolverTensorDesc *> &tensors, Array *pConstraints,
                            vector<vector<size_t>> &continuous_v, bool bVerifySolution, bool ball, uint sorting,
                            uint offsetpicking, uint algorithm) {
  Status retval = SUCCESS;

  Solver *pSolver = NULL;

  try {
    size_t maxIndex = 0;
    std::unordered_map<size_t, SomasSolverTensorDesc *>::iterator max =
      std::max_element(tensors.begin(), tensors.end(),
                       [](const std::pair<size_t, SomasSolverTensorDesc *> &a,
                          const std::pair<size_t, SomasSolverTensorDesc *> &b) { return a.first < b.first; });
    maxIndex = max->first;
    if (maxIndex > pConstraints->Rows() - 1) {
      printf("\nERROR: Constraints matrix invalid. MaxIndex invalid, MaxIndex %zu, Indexi %zu", maxIndex,
             pConstraints->Rows());
      return FAILED;
    }
    printf("\nFilling constraints matrix..");
    uint continuous_cnt = 0;

    // creating S Lists
    for (auto &aux : continuous_v) {
      for (uint i = 0; i < aux.size() - 1; i++) {
        uint index1 = aux[i];
        uint index2 = aux[i + 1];
        if (NULL == tensors[index1]) {
          printf("\nNULL tensor received in continuous constraint (tensor index %d)", index1);
          finalize(pSolver, pConstraints);
          return FAILED;
        }
        if (NULL == tensors[index2]) {
          printf("\nNULL tensor received in continous constraint (tensor index %d)", index2);
          finalize((void *)pSolver, (void *)pConstraints);
          return FAILED;
        }

        (*pConstraints)(index1, index2) = 0;  // if the are continuous, they cannot overlap
        (*pConstraints)(index2, index1) = 2;
        if (tensors[index1]->pright_)
          printf("\nWarning:tensor %d already has a right tensor (id:%zu)\n", index1, tensors[index1]->pright_->index_);
        if (tensors[index2]->pleft_)
          printf("\nWarning:tensor %d already has a left tensor (id:%zu)\n", index2, tensors[index2]->pleft_->index_);

        tensors[index1]->pright_ = tensors[index2];
        tensors[index2]->pleft_ = tensors[index1];
        continuous_cnt++;
      }
    }
    continuous_cnt++;

    pSolver = new Solver(tensors, pConstraints);
    pSolver->setAlgorithmStrategy(algorithm);
    pSolver->setSortingStrategy(sorting);
    pSolver->setOffsetStrategy(offsetpicking);
    pSolver->setAllStrategies(ball);

    if (NULL == pSolver) {
      printf("\nSomasSolver::Solving could not allocate memory for Solver* pointer");
      finalize(pSolver, pConstraints);
      return FAILED;

    } else {
      pSolver->VerifySolution(bVerifySolution);

      if (SUCCESS == (pSolver->memory_allocation_solver())) {
        max_offset_ = pSolver->upperBound();
        printf("\nSomasSolver::Solving SUCCESS");
        printf("\nSomasSolver::Solving RESULT:%zu (%f4.3 GB)\n", max_offset_, max_offset_ / (1024. * 1024. * 1024.));
      }

      log(tensors, pConstraints, continuous_v);  // uncomment if needed
      pSolver->Verify(pHQtensors);
      finalize(pSolver, pConstraints);
    }
  } catch (const std::exception &e) {
    printf("\nSomasSolver::Solving FAILED: %s", e.what());
    finalize(pSolver, pConstraints);
    retval = FAILED;
  }

  return retval;
}

void SomasSolver::finalize(void *pSolver, void *pConstraints) {
  if (pSolver) {
    delete (Solver *)pSolver;
    pSolver = NULL;
  }
}
void SomasSolver::log(unordered_map<size_t, SomasSolverTensorDesc *> &tensors, Array *pConstraints,
                      vector<vector<size_t>> &continuous_v) {
  printf("\nSomasSolver::log Writing somas-input.txt..");
  FILE *fi = fopen("somas-input.txt", "w");

  for (auto &t : tensors) fprintf(fi, "T %zu %zu %d\n", t.second->index_, t.second->size_, t.second->blifelong_);

  for (auto &t1 : tensors) {
    // if(t1.second->blifelong_==1)
    //	 continue;
    for (auto &t2 : tensors) {
      //	if(t2.second->blifelong_==1)
      //		continue;
      size_t idx1 = t1.first;
      size_t idx2 = t2.first;
      if ((idx1 != idx2) && (*pConstraints)(idx1, idx2) == 1) fprintf(fi, "C %zu %zu\n", idx1, idx2);
    }
  }
  char buff[256];
  for (auto &s : continuous_v) {
    fprintf(fi, "S");
    string str;
    for (auto idx : s) {
      sprintf(buff, " %zu", idx);
      str += buff;
    }
    fprintf(fi, "%s\n", str.c_str());
  }
  fclose(fi);

  printf("\nSomasSolver::log Writing somas-output.txt..");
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

  printf("\nSomasSolver::log done!!");
}
}  // namespace somas
}  // namespace mindspore
