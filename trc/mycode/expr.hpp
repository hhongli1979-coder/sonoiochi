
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
  static void printDot(std::vector<EXPR *> vec);
  void Travers(std::function<void(EXPR *e, EXPR *itr)> cb);
  int id() { return id_; }
  std::string name();
  Node *node_;
  std::vector<EXPR *> params_;
  static int ItemCount() { return id_idx_;}
 private:
  static int id_idx_;
  int id_;
  bool visited = false;
  void Clear();
};
#endif  // __VARP_HPP__
