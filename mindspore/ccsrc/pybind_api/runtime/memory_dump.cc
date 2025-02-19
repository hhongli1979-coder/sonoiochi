#include "include/common/pybind_api/api_register.h"

#include <jemalloc/jemalloc.h>

#include "utils/log_adapter.h"


namespace mindspore {
namespace hal {
bool DumpMemory() {
  MS_LOG(WARNING) << "JEMALLOC - Start to dump memory info.";
  auto ret = mallctl("prof.dump", nullptr, nullptr, nullptr, 0);
  if (ret != 0) {
    MS_LOG(WARNING) << "JEMALLOC - Failed to dump memory info, ret : " << ret;
  }
  return ret;
}

void RegDumpMemory(py::module *m) { (void)m->def("_dump_memory", &DumpMemory); }
}  // namespace hal
}  // namespace mindspore