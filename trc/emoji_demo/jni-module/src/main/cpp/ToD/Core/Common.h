/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_COMMON_H
#define TOD_CORE_COMMON_H
#include <android/log.h>

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <cstddef>
#include <string>

static char const * TAG = "ToD CPP LOG:";

extern bool g_preemptiveModeFlag;

#define TICK(c_start) clock_gettime(CLOCK_MONOTONIC, &c_start)
#define TOCK(c_start)                                                                                      \
    ({                                                                                                     \
        struct timespec c_end;                                                                             \
        clock_gettime(CLOCK_MONOTONIC, &c_end);                                                            \
        ((c_end.tv_sec * 1000000000) + c_end.tv_nsec) - ((c_start.tv_sec * 1000000000) + c_start.tv_nsec); \
    })  // nano second

#endif  // TOD_CORE_COMMON_H
