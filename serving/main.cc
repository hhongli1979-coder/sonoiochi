#include <iostream>
#include "core/server.h"
#define private public
#include "core/util/option_parser.h"
#undef private

using mindspore::serving::Options;

int main(int argc, char **argv) {
  auto flag = Options::Instance().ParseCommandLine(argc, argv);
  if (!flag) {
    return 0;
  }
  mindspore::serving::Server server;
  server.BuildAndStart();
  return 0;
}
