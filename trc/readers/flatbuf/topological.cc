// A C++ program to print topological
// sorting of a DAG
#include "topological.h"

TopoGraph::TopoGraph(int V)
{
    this->V = V;
    adj = new std::list<int>[V];
}
 
void TopoGraph::addEdge(int v, int w)
{
    // Add w to v’s list.
    adj[v].push_back(w);
}
 
// A recursive function used by topologicalSort
void TopoGraph::topologicalSortUtil(int v, bool visited[],
                                std::stack<int>& Stack)
{
    // Mark the current node as visited.
    visited[v] = true;
 
    // Recur for all the vertices
    // adjacent to this vertex
    std::list<int>::iterator i;
    for (i = adj[v].begin(); i != adj[v].end(); ++i)
        if (!visited[*i])
            topologicalSortUtil(*i, visited, Stack);
 
    // Push current vertex to stack
    // which stores result
    Stack.push(v);
}
 
// The function to do Topological Sort.
// It uses recursive topologicalSortUtil()
std::vector<int> TopoGraph::topologicalSort()
{
    std::stack<int> Stack;
 
    // Mark all the vertices as not visited
    bool* visited = new bool[V];
    for (int i = 0; i < V; i++)
        visited[i] = false;
 
    // Call the recursive helper function
    // to store Topological
    // Sort starting from all
    // vertices one by one
    for (int i = 0; i < V; i++)
        if (visited[i] == false)
            topologicalSortUtil(i, visited, Stack);

    std::vector<int> res;
    while (Stack.empty() == false) {
      res.push_back(Stack.top());
      Stack.pop();
    }
    return res;
    // Print contents of stack
    // while (Stack.empty() == false) {
    //     cout << Stack.top() << " ";
    //     Stack.pop();
    //}
}
