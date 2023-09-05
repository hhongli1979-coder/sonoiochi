#include <iostream>
#include "base/base.h"
// aliased g++ms='g++ -std=c++17 -I../../../../../core/ -I../../../../../../third_party/securec/include
// -I../../../../../../akg/third_party/fwkacllib/inc -DLOCALTEST'

class C : public std::enable_shared_from_this<C> {
 public:
  explicit C(int a) : a_(a) {}
  // void func() { std::cout << "func : " << shared_from_this()->a_ << std::endl; }
  void func() { std::cout << "func : " << a_ << std::endl; }
  int a_;
};

int main() {
  // std::cout << sizeof(mindspore::Base) << std::endl;
  // std::cout << sizeof(std::weak_ptr<mindspore::Base>) << std::endl;
  // std::cout << sizeof(std::unique_ptr<mindspore::Base>) << std::endl;
  // std::cout << sizeof(std::enable_shared_from_this<mindspore::Base>) << std::endl;
  // std::make_shared<C>(10)->func();
  // C c(20);
  // c.func();

  return 0;
}
