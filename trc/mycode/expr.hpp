
#ifndef __VARP_HPP__
#define __VARP_HPP__
#include <vector>
#include <functional>

class Node;

class EXPR {
 public:
  EXPR() { 
  id_ = id_idx_;
  id_idx_++;
  }
  void printDot();
   void Travers(EXPR *e, std::function<void(EXPR *e, EXPR *itr)>cb);
  int id() {return id_;}
  std::string name();
  Node *node_;
  std::vector<EXPR *> params_;
 private:
   static int id_idx_;
   int id_;
   bool visited=false;
   void Clear(EXPR *e);
};
#endif  // __VARP_HPP__
