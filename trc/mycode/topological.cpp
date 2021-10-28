
#include "topological.hpp"

TGraph::TGraph(int V)
{
    V_ = V;
    adj_ = new std::list<int>[V];
}
 
void TGraph::addEdge(int s, int d)
{
    adj_[s].push_back(d);
}
 
void TGraph::topologicalSortUtil(int v, bool visited[],
                                std::stack<int>& Stack)
{
    visited[v] = true;
    for (auto i : adj_[v])
        if (!visited[i])
            topologicalSortUtil(i, visited, Stack);
 
    Stack.push(v);
}
 
std::vector<int> TGraph::topologicalSort()
{
    std::stack<int> Stack;
 
    // Mark all the vertices as not visited
    bool* visited = new bool[V_];
    for (int i = 0; i < V_; i++)
        visited[i] = false;
 
    for (int i = 0; i < V_; i++)
        if (visited[i] == false)
            topologicalSortUtil(i, visited, Stack);

    std::vector<int> res;
    while (Stack.empty() == false) {
      res.push_back(Stack.top());
      Stack.pop();
    }
    return res;
}


