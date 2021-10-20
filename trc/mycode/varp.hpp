
#ifndef __VARP_HPP__
#define __VARP_HPP__
#include <vector>
class ModuleIns;

class VARP {
 public:
  void print(int level = 0);
  ModuleIns *modins_;
  std::vector<VARP *> params_;
};
#endif  // __VARP_HPP__
