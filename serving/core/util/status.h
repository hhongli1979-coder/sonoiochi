#ifndef MINDSPORE_STATUS_H
#define MINDSPORE_STATUS_H
namespace mindspore {
namespace serving {
using Status = uint32_t;
enum ServingStatus { SUCCESS = 0, FAILED };
}  // namespace serving
}  // namespace mindspore

#endif  // MINDSPORE_STATUS_H
