
#ifndef __VARP_HPP__
#define __VARP_HPP__
#include <vector>
class Node;

class VARP {
 public:
  VARP() { 
  }
  void printDot();
  Node *node_;
  std::vector<VARP *> params_;
 private:
   bool visited=false;
   void Print(VARP *v);
};
#endif  // __VARP_HPP__
