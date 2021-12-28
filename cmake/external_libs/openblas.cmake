set(OpenBLAS_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2")
set(OpenBLAS_CFLAGS "-D_FORTIFY_SOURCE=2 -O2")

include(CheckLanguage)
check_language(Fortran)
if(NOT CMAKE_Fortran_COMPILER)
    message(FATAL_ERROR "No Fortran compiler found, please check the fortran compiler")
endif()


if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/OpenBLAS/repository/archive/v0.3.19.tar.gz")
    set(MD5 "687356304348a350ad5c78e2425c4285")
else()
    set(REQ_URL "https://github.com/xianyi/OpenBLAS/archive/refs/tags/v0.3.19.tar.gz")
    set(MD5 "9721d04d72a7d601c81eafb54520ba2c")
endif()

if(ENABLE_CPU AND CMAKE_SYSTEM_NAME MATCHES "Windows")
    # due to the bug in gcc-7.3 described in https://github.com/xianyi/OpenBLAS/issues/2949
    # turn off AVX512 to avoid skylakex build, but may lower the efficiency in some circumstances -DNO_AVX512=ON
    message("Windows Windows Windows")
    mindspore_add_pkg(OpenBLAS
            VER 0.3.19
            URL ${REQ_URL}
            MD5 ${MD5}
            PATCHES ${CMAKE_SOURCE_DIR}/third_party/patch/openblas/openblas.patch03
            CMAKE_OPTION -DBUILD_TESTING=OFF -DNO_AVX512=ON)
else()
    mindspore_add_pkg(OpenBLAS
            VER 0.3.19
            URL ${REQ_URL}
            MD5 ${MD5}
            PATCHES ${CMAKE_SOURCE_DIR}/third_party/patch/openblas/openblas.patch03
            CMAKE_OPTION -DBUILD_TESTING=OFF)
endif()

include_directories(${openblas_INC})
set_property(TARGET OpenBLAS::OpenBLAS PROPERTY IMPORTED_GLOBAL TRUE)
add_library(mindspore::openblas ALIAS OpenBLAS::OpenBLAS)
