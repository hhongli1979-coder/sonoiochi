#include "src/expression/param.h"
#include <random>
#include <algorithm>
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace lite {
int Param::Fill(Mode mode) {
  std::default_random_engine engine{static_cast<unsigned int>(0)};
  std::vector<float> data(size_);
  switch (mode) {
    case NORMAL: {
      constexpr float scale = 0.01;
      std::normal_distribution<float> n{0, 1};
      std::generate_n(data.begin(), size_, [&]() { return n(engine);});
      std::transform(data.begin(),data.end(),data.begin(), [](float x) {return x * scale;});
      break;
    }
    case UNIFORM: {
      constexpr float scale = 0.07;
      std::uniform_real_distribution<float> u{-1.0, 1.0};
      std::generate_n(data.begin(), size_, [&]() { return u(engine)*scale; });
      break;
    }
    case ZEROS:
      std::fill_n(data.begin(), size_, 0.);
      break;
    case ONES:
      std::fill_n(data.begin(), size_, 1.);
      break;
    case NOT_SUPPORTED:
      return RET_ERROR;
  }
  Copy(data);
  return RET_OK;
}


Param::Mode Param::String2Enum(std::string mode) {
  std::transform(mode.begin(), mode.end(), mode.begin(), ::tolower);
  if (mode == "normal") return NORMAL;
  if (mode == "uniform") return UNIFORM;
  if (mode == "ones") return ONES;
  if (mode == "zeors") return ZEROS;
  return NOT_SUPPORTED;
}

}  // namespace lite
}  // namespace mindspore
