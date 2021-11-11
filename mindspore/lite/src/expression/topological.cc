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

#include "src/expression/topological.h"

namespace mindspore {
namespace lite {

TGraph::TGraph(int V) {
  V_ = V;
  adj_ = new std::list<int>[V];
}

void TGraph::addEdge(int s, int d) { adj_[s].push_back(d); }

void TGraph::topologicalSortUtil(int v, bool visited[], std::stack<int> &Stack) {
  visited[v] = true;
  for (auto i : adj_[v])
    if (!visited[i]) topologicalSortUtil(i, visited, Stack);

  Stack.push(v);
}

std::vector<int> TGraph::topologicalSort() {
  std::stack<int> Stack;

  // Mark all the vertices as not visited
  bool *visited = new bool[V_];
  for (int i = 0; i < V_; i++) visited[i] = false;

  for (int i = 0; i < V_; i++)
    if (visited[i] == false) topologicalSortUtil(i, visited, Stack);

  std::vector<int> res;
  while (Stack.empty() == false) {
    res.push_back(Stack.top());
    Stack.pop();
  }
  delete [] visited;
  return res;
}
}  // namespace expression
}  // namespace mindspore
