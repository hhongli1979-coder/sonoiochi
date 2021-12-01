include(CheckLanguage)
check_language(Fortran)
if(NOT CMAKE_Fortran_COMPILER)
    message(FATAL_ERROR "No Fortran compiler found, please check the fortran compiler. "
            "if not installed, please follow the instructions from "
            "https://fortran-lang.org/learn/os_setup/install_gfortran")
endif()

execute_process(
    COMMAND gcc -Xlinker --verbose
    COMMAND grep SEARCH
    COMMAND sed [=[s/SEARCH_DIR("=\?\([^"]\+\)"); */\1\n/g]=]
    COMMAND grep -vE '^$'
    OUTPUT_VARIABLE FORTRAN_SEARCH_PATH)

string(REGEX REPLACE "[ \t\r\n]" ";" BLAS_LIST "${FORTRAN_SEARCH_PATH}")
message("BLAS_LIST: " "${BLAS_LIST}")

find_file(FORTRAN_PATH names libgfortran.so libgfortran.so.4 libgfortran.so.4.0.00
    PATHS ${BLAS_LIST} ENV LD_LIBRARY_PATH)
if(${FORTRAN_PATH} STREQUAL "FORTRAN_PATH-NOTFOUND")
    message(FATAL_ERROR "Failed to find libgfortran.so, "
            "please add it's path to environment variable LD_LIBRARY_PATH")
endif()

get_filename_component(REAL_FORTRAN_PATH "${FORTRAN_PATH}" REALPATH)
message("FORTRAN_PATH: " ${REAL_FORTRAN_PATH})

if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/OpenBLAS/repository/archive/v0.3.13.tar.gz")
    set(MD5 "687356304348a350ad5c78e2425c4285")
else()
    set(REQ_URL "https://github.com/xianyi/OpenBLAS/archive/refs/tags/v0.3.13.tar.gz")
    set(MD5 "2ca05b9cee97f0d1a8ab15bd6ea2b747")
endif()

# Bypass the gcc bug about AVX512 on windows described in https://github.com/xianyi/OpenBLAS/issues/1708
if(ENABLE_CPU AND CMAKE_SYSTEM_NAME MATCHES "Windows")
    set(openblas_CFLAGS "-fno-asynchronous-unwind-tables")
endif()

mindspore_add_pkg(openblas
        VER 0.3.13
        URL ${REQ_URL}
        MD5 ${MD5}
        LIBS openblas
        PATCHES
        # Fix skylakex AVX512 bug in gcc-7.3 described in https://github.com/xianyi/OpenBLAS/issues/2949
        ${CMAKE_SOURCE_DIR}/third_party/patch/openblas/openblas.patch01
        # Fix target detection issue on some platform
        ${CMAKE_SOURCE_DIR}/third_party/patch/openblas/openblas.patch02
        CMAKE_OPTION -DBUILD_TESTING=OFF -DNO_AFFINITY=ON -DBUILD_SHARED_LIBS=ON
        # The OpenBLAS multi-threading may conflict with mindspore since it's already multi-threading.
        # Also, multi-threading of OpenBLAS would make importing _c_expression much slower.
        -DUSE_THREAD=0
        # Mindspore is parallelized by OpenMP
        -DUSE_OPENMP=1
        )

include_directories(${openblas_INC})
set_property(TARGET openblas::openblas PROPERTY IMPORTED_GLOBAL TRUE)
add_library(mindspore::openblas ALIAS openblas::openblas)
