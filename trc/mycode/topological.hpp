#ifndef __TOPOLOGICAL_HPP__
#define __TOPOLOGICAL_HPP__


#include <iostream>
#include <list>
#include <stack>
#include <vector>
 
class TGraph {
private:    
    int V_;
    std::list<int>* adj = nullptr;
    void topologicalSortUtil(int v, bool visited[],
                             std::stack<int>& Stack);
 
public:
    explicit TGraph(int V);
    void addEdge(int s, int d);
    std::vector<int> topologicalSort();
};
#endif // __TOPOLOGICAL_HPP__