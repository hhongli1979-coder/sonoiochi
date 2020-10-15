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
#include <memory>

#include "backend/optimizer/somas/somas_solver.h"
#include "backend/optimizer/somas/somas.h"

namespace mindspore {
namespace somas {
Status SomasSolver::Solving(const session::KernelGraph *graph,
                            std::unordered_map<size_t, SomasSolverTensorDesc *> *pHQtensors,
                            std::unordered_map<size_t, SomasSolverTensorDesc *> *ptensors,
                            std::shared_ptr<Array> pConstraints, const vector<vector<size_t>> &continuous_v,
                            bool bVerifySolution, bool ball, uint32_t sorting, uint32_t offsetpicking,
                            uint32_t algorithm) {
  Status retval = SUCCESS;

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
          return FAILED;
        }
        if (NULL == tensors[index2]) {
          MS_LOG(WARNING) << "NULL tensor received in continuous constraint (tensor index " << index2 << ")";
          return FAILED;
        }

        const size_t continuous = 2;
        (*pConstraints)(index2, index1) = continuous;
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

    std::unique_ptr<Solver> pSolver(new Solver(tensors, pConstraints));
    pSolver->SetAlgorithmStrategy(algorithm);
    pSolver->SetSortingStrategy(sorting);
    pSolver->SetOffsetStrategy(offsetpicking);
    pSolver->SetAllStrategies(ball);
    pSolver->VerifySolution(bVerifySolution);

    if (SUCCESS == (pSolver->Memory_allocation_solver())) {
      max_offset_ = pSolver->GetUpperbound();
      const double giga = 1024. * 1024. * 1024.;
      MS_LOG(INFO) << "SomasSolver::Solving SUCCESS";
      MS_LOG(INFO) << "SomasSolver::Solving RESULT: " << max_offset_ << " (" << max_offset_ / (giga) << " GB)";
    }
    auto context_ptr = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context_ptr);
    bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
    if (save_graphs) {
      Log(graph, tensors, pConstraints, continuous_v);  // uncomment if needed
    }
    pSolver->Verify(pHQtensors);
  } catch (const std::exception &e) {
    MS_LOG(EXCEPTION) << "SomasSolver::Solving FAILED: " << e.what();
    retval = FAILED;
  }
  return retval;
}

void SomasSolver::Log(const session::KernelGraph *graph, const unordered_map<size_t, SomasSolverTensorDesc *> &tensors,
                      const std::shared_ptr<Array> &pConstraints, const vector<vector<size_t>> &continuous_v) {
  MS_LOG(INFO) << "SomasSolver::Log Writing somas-input.txt..";

  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto save_graphs_path = context_ptr->get_param<std::string>(MS_CTX_SAVE_GRAPHS_PATH);
  std::string filename = save_graphs_path + "/" + "somas_solver_input_" + std::to_string(graph->graph_id()) + ".ir";
  if (filename.size() > PATH_MAX) {
    MS_LOG(ERROR) << "File path " << filename << " is too long.";
    return;
  }
  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, filename.c_str(), PATH_MAX) == nullptr) {
    MS_LOG(DEBUG) << "dir " << filename << " does not exit.";
  }
#else
  if (realpath(filename.c_str(), real_path) == nullptr) {
    MS_LOG(DEBUG) << "Dir " << filename << " does not exit.";
  }
#endif

  FILE *fi = fopen(filename.c_str(), "w");

  for (auto &t : tensors) fprintf(fi, "T %zu %zu %d\n", t.second->index_, t.second->size_, t.second->blifelong_);

  for (auto &t1 : tensors) {
    for (auto &t2 : tensors) {
      size_t idx1 = t1.first;
      size_t idx2 = t2.first;
      if ((idx1 != idx2) && (*pConstraints)(idx1, idx2) == 1) fprintf(fi, "C %zu %zu\n", idx1, idx2);
    }
  }
  for (auto &s : continuous_v) {
    fprintf(fi, "S");
    for (auto idx : s) {
      fprintf(fi, " %zu", idx);
    }
    fprintf(fi, "\n");
  }
  fclose(fi);

  MS_LOG(INFO) << "SomasSolver::Log Writing somas-output.txt..";
  std::string out_filename =
    save_graphs_path + "/" + "somas_solver_output_" + std::to_string(graph->graph_id()) + ".ir";
  if (out_filename.size() > PATH_MAX) {
    MS_LOG(ERROR) << "File path " << out_filename << " is too long.";
    return;
  }
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, out_filename.c_str(), PATH_MAX) == nullptr) {
    MS_LOG(DEBUG) << "dir " << out_filename << " does not exit.";
  }
#else
  if (realpath(out_filename.c_str(), real_path) == nullptr) {
    MS_LOG(DEBUG) << "Dir " << out_filename << " does not exit.";
  }
#endif
  FILE *fo = fopen(out_filename.c_str(), "w");

  for (auto &t : tensors) {
    SomasSolverTensorDesc *tensor = t.second;
    int continuous = 0;
    if (tensor->pleft_ == NULL && tensor->pright_ != NULL)
      continuous = 1;
    else if (tensor->pleft_ != NULL && tensor->pright_ != NULL)
      continuous = 2;
    else if (tensor->pleft_ != NULL && tensor->pright_ == NULL)
      continuous = 3;
    const size_t alignment = 512;
    bool sized_aligned = tensor->size_ % alignment == 0;
    bool offset_aligned = tensor->offset_ % alignment == 0;

    fprintf(fo, "\ntensor_id=%zu\tsize=%zu\toffset=%zu\tcontinuous=%d\tsized_aligned=%d\toffset_aligned=%d",
            tensor->index_, tensor->size_, tensor->offset_, continuous, sized_aligned, offset_aligned);
  }
  fclose(fo);

  MS_LOG(INFO) << "SomasSolver::Log done";
}
}  // namespace somas
}  // namespace mindspore
