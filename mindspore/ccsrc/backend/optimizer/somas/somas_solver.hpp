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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_SOLVER_HPP_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_SOLVER_HPP_

#include <cstddef>
#include <cstring>
#include <vector>
#include <stack>
#include <iostream>
#include <map>
#include <algorithm>
#include <cassert>
#include <unordered_map>

using namespace std;
namespace mindspore {
namespace somas {

enum Status { FAILED, SUCCESS };
enum e_Algorithm { Shared_Objects = 0, Single_Object };
enum e_Sorting {
  Only_Sizes = 0,
  Size_Smaller_Index,
  Size_Smaller_Constraints,
  Size_Greater_Index,
  Size_Greater_Constraints
};
enum e_Offset { BestFit = 0, Smallest, Largest, WorstFit };

class Array {
 private:
  size_t m_rows;
  size_t m_cols;
  int *m_p;

 public:
  Array(const size_t &rows, const size_t &cols) {
    m_p = new int[rows * cols];
    for (uint i = 0; i < rows * cols; i++) {
      m_p[i] = 1;
    };
    m_rows = rows;
    m_cols = cols;
  }
  int &operator()(const size_t &i, const size_t &j) {
    assert((i * m_cols + j) < (m_rows * m_cols));
    return m_p[i * m_cols + j];
  }
  ~Array() {
    if (m_p) {
      delete[] m_p;
      m_p = NULL;
    }
  }
  const size_t &Rows() { return m_rows; }
  const size_t &Cols() { return m_cols; }
};

struct SomasSolverTensorDesc {
  size_t index_;
  size_t size_;
  size_t offset_;
  bool blifelong_;
  bool output_;
  size_t constraints_;
  SomasSolverTensorDesc *pright_;
  SomasSolverTensorDesc *pleft_;
  bool bblocked_;
  
  SomasSolverTensorDesc() = default;

  SomasSolverTensorDesc(size_t index, size_t size, size_t offset, bool blifelong, bool output)
      : index_(index),
        size_(size),
        offset_(offset),
        blifelong_(blifelong),
        output_(output)
		{   
			constraints_ = 0;
			pright_ = NULL;
			pleft_ = NULL;
      bblocked_ = false;
		}

  void Update(size_t index, size_t size, size_t offset, bool blifelong, bool output, size_t constraints) {
    index_ = index;
    size_ = size;
    offset_ = offset;
    blifelong_ = blifelong;
    output_ = output;
	constraints_ = constraints;
  }

  friend std::ostream &operator<<(std::ostream &out, const SomasSolverTensorDesc *n) {
    out << n->index_ << " " << n->size_ << " " << n->offset_ << "\n";
    return out;
  };
  friend std::istream &operator>>(std::istream &in, SomasSolverTensorDesc *n) {
    in >> n->index_ >> n->size_ >> n->offset_;
    return in;
  };
};

class SomasSolver {
 public:
  SomasSolver() = default;
  ~SomasSolver() = default;

  SomasSolver(const SomasSolver &) = delete;
  SomasSolver &operator=(const SomasSolver &) = delete;

  size_t GetMaxOffset() { return max_offset_; }

  Status Solving(
    std::unordered_map<size_t, SomasSolverTensorDesc*> *pHQtensors,
    std::unordered_map<size_t, SomasSolverTensorDesc*> &tensors, Array *pConstraints,
    vector<vector<size_t>> &continuous_v,
    bool bVerifySolution,  		// true -> Check continuous and non overlapping constraints Solution when solver finish
    bool ball = true,  			// true -> run full set of heuristics, false run heuristic specifed in sorting, offsetpicking and
								// algorithm parameters.
    uint sorting =
      0,  						// sorting strategy for the tensors:
								// Only_Sizes=0,Size_Smaller_Index=1,Size_Smaller_Constraints=2,Size_Greater_Index=3,Size_Greater_Constraints=4
    uint offsetpicking = 0,  	// offset picking strategy: BestFit=0,Smallest=1,Largest+2,WorstFit=3
    uint algoritm = 0);      	// algorithm: Shared_objects=0, Single_objects=1

  void log(unordered_map<size_t, SomasSolverTensorDesc*> &tensors, Array *pConstraints_v,
           vector<vector<size_t>> &continuous_v);
  void CheckHQSolution() {}

 private:
  size_t max_offset_;
  void finalize(void *pSolver, void *pConstraints);
};
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_SOLVER_HPP_
