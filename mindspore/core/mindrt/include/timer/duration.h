/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: time define
 * Author: l00353849
 * Create: 2019-2-25
 */

#ifndef __LITEBUS_DURATION_HPP__
#define __LITEBUS_DURATION_HPP__
#ifdef USE_FUSE_CAL
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <string>
#include <thread>
#include "async/spinlock.h"

namespace mindspore {
using Duration = uint64_t;
}
#endif
#endif
