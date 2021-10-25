
#ifndef __VARP_HPP__
#define __VARP_HPP__
#include <vector>
class Node;

class EXPR {
 public:
  EXPR() { 
  }
  void printDot();
  Node *node_;
  std::vector<EXPR *> params_;
 private:
   bool visited=false;
   void Print(EXPR *e);
   void Clear(EXPR *e);
};
#endif  // __VARP_HPP__
