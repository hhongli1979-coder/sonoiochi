//
// Created by root on 5/22/20.
//

#ifndef MSPREDICT_MS_ATOMIC_H
#define MSPREDICT_MS_ATOMIC_H

#include <string.h>
#include <malloc.h>
#include <pthread.h>

#ifdef MS_USE_ARM
#include <stdatomic.h>
#else
#include <atomic>
#endif


namespace mindspore {
namespace predict_c {

#ifdef MS_USE_ARM
#define ms_atomic_load_explicit(PTR, MO) atomic_load_explicit(PTR, MO)
#define ms_atomic_store_explicit(PTR, VAL, MO) atomic_store_explicit(PTR, VAL, MO)
typedef atomic_bool ms_atomic_bool;
typedef atomic_int ms_atomic_int;
#define MS_ATOMIC_VAL_INIT(t) t
#else

#define ms_atomic_load_explicit(PTR, MO) std::atomic_load_explicit(PTR, MO)
#define ms_atomic_store_explicit(PTR, VAL, MO) std::atomic_store_explicit(PTR, VAL, MO)
typedef std::atomic_bool ms_atomic_bool;
typedef std::atomic_int ms_atomic_int;
#define MS_ATOMIC_VAL_INIT(t) {t}
#endif

};  // namespace predict_c
}  // namespace mindspore

#endif  // MSPREDICT_MS_LIST_H
