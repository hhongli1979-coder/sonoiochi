#include <iostream>
#include <list>
#include <stack>
#include <vector>
 
// Class to represent a graph
class TopoGraph {
    // No. of vertices'
private:    
    int V;
 
    // Pointer to an array containing adjacency listsList
    std::list<int>* adj = nullptr;
 
    // A function used by topologicalSort
    void topologicalSortUtil(int v, bool visited[],
                             std::stack<int>& Stack);
 
public:
    // Constructor
    explicit TopoGraph(int V);
    // ~TopoGraph() { delete adj; }
    // function to add an edge to graph
    void addEdge(int v, int w);
 
    // prints a Topological Sort of
    // the complete graph
    std::vector<int> topologicalSort();

};