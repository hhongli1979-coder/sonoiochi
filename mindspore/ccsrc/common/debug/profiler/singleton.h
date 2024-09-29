#ifndef COMMON_SINGLETON_SINGLETON_H_
#define COMMON_SINGLETON_SINGLETON_H_

namespace mindspore {
namespace profiler {
namespace ascend {
template <class T>
T &GetSingleton() {
  static T instance;
  return instance;
}
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
#endif