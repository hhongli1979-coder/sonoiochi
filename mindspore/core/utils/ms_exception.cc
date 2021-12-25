#include <memory>
#include <utility>
#include <mutex>
#include <thread>
#include "utils/ms_exception.h"

namespace mindspore {

MsException &MsException::Instance() {
  static MsException instance{};
  return instance;
}

StaticAnalysisException &StaticAnalysisException::Instance() {
  static StaticAnalysisException instance{};
  return instance;
}

}