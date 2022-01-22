set(OpenBLAS_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2")
set(OpenBLAS_CFLAGS "-D_FORTIFY_SOURCE=2 -O2")

include(CheckLanguage)
check_language(Fortran)
if(NOT CMAKE_Fortran_COMPILER)
    message(FATAL_ERROR "No Fortran compiler found, please check the fortran compiler")
endif()

if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/OpenBLAS/repository/archive/v0.3.13.tar.gz")
    set(MD5 "687356304348a350ad5c78e2425c4285")
else()
    set(REQ_URL "https://github.com/xianyi/OpenBLAS/archive/refs/tags/v0.3.13.tar.gz")
    set(MD5 "2ca05b9cee97f0d1a8ab15bd6ea2b747")
endif()

# due to gcc bug about AVX512 on windows described in https://github.com/xianyi/OpenBLAS/issues/1708
# turn off AVX512 to avoid skylakex build, but may lower the efficiency in some circumstances
if(ENABLE_CPU AND CMAKE_SYSTEM_NAME MATCHES "Windows")
    set(OPENBLAS_OPTION -DBUILD_TESTING=OFF -DNO_AVX512=ON -DSSSSSSSSS=OFF)
else()
    set(OPENBLAS_OPTION -DBUILD_TESTING=OFF -DSSSSSSSSS=OFF)
endif()

message("OPENBLAS_NUM_THREADS=$ENV{OPENBLAS_NUM_THREADS}")
set(ENV{OPENBLAS_NUM_THREADS} "1")
message("OPENBLAS_NUM_THREADS=$ENV{OPENBLAS_NUM_THREADS}")

mindspore_add_pkg(OpenBLAS
        VER 0.3.13
        URL ${REQ_URL}
        MD5 ${MD5}
        PATCHES
        # fix skylakex AVX512 bug in gcc-7.3 described in https://github.com/xianyi/OpenBLAS/issues/2949
        ${CMAKE_SOURCE_DIR}/third_party/patch/openblas/openblas.patch01
        # fix target detection issue on some platform
        ${CMAKE_SOURCE_DIR}/third_party/patch/openblas/openblas.patch02
        CMAKE_OPTION ${OPENBLAS_OPTION})

include_directories(${openblas_INC})
set_property(TARGET OpenBLAS::OpenBLAS PROPERTY IMPORTED_GLOBAL TRUE)
add_library(mindspore::openblas ALIAS OpenBLAS::OpenBLAS)
