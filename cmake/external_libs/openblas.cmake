include(CheckLanguage)
check_language(Fortran)
if(NOT CMAKE_Fortran_COMPILER)
    message(FATAL_ERROR "No Fortran compiler found, please check the fortran compiler. "
            "If not installed, please follow the instructions from "
            "https://fortran-lang.org/learn/os_setup/install_gfortran")
endif()


enable_language(Fortran)
if(NOT CMAKE_Fortran_COMPILER_ID MATCHES "GNU")
    message(FATAL_ERROR "Fortran compiler is not gfortran, please check the fortran compiler. "
            "If not installed, please follow the instructions from "
            "https://fortran-lang.org/learn/os_setup/install_gfortran")
endif()

include(CMakeForceCompiler)
CMAKE_FORCE_Fortran_COMPILER(gfortran GNU)

MESSAGE(STATUS "operation system is ${CMAKE_SYSTEM}")
if(CMAKE_SYSTEM_NAME MATCHES "Linux")
    set(FORTRAN_LIB_NAME libgfortran.so)
elseif(CMAKE_SYSTEM_NAME MATCHES "Darwin")
    set(FORTRAN_LIB_NAME libgfortran.dylib)
elseif(CMAKE_SYSTEM_NAME MATCHES "Windows")
    set(FORTRAN_LIB_NAME libgfortran-4.dll)
else()
    MESSAGE(FATAL_ERROR "other platform: ${CMAKE_SYSTEM_NAME}")
endif()

execute_process(
        COMMAND ${CMAKE_Fortran_COMPILER} -print-file-name=${FORTRAN_LIB_NAME}
        OUTPUT_VARIABLE FORTRAN_REF_FILE)

string(REGEX REPLACE "[ \t\r\n]" "" FORTRAN_REF_FILE "${FORTRAN_REF_FILE}")

message(STATUS "FORTRAN_REF_FILE: " ${FORTRAN_REF_FILE})
if(${FORTRAN_REF_FILE} STREQUAL ${FORTRAN_LIB_NAME})
    MESSAGE(FATAL_ERROR "Failed to find libgfortran, "
            "please check if the fortran compiler is correctly installed.")
endif()

get_filename_component(FORTRAN_REAL_FILE "${FORTRAN_REF_FILE}" REALPATH)
message(STATUS "FORTRAN_REAL_FILE: " ${FORTRAN_REAL_FILE})

get_filename_component(FORTRAN_NAME_VERSIONED "${FORTRAN_REAL_FILE}" NAME)
message(STATUS "REAL_FORTRAN_NAME: " ${FORTRAN_NAME_VERSIONED})

#get_filename_component(FORTRAN_REF_DIR "${FORTRAN_REF_FILE}" DIRECTORY)
#message(STATUS "FORTRAN_REF_DIR: " ${FORTRAN_REF_DIR})

if(WIN32)
    set(FORTRAN_LIB ${FORTRAN_LIB_NAME})
    set(FORTRAN_SINGLE_VERSIONED ${FORTRAN_LIB_NAME})
    message(STATUS "FORTRAN_SINGLE_VERSIONED: " ${FORTRAN_SINGLE_VERSIONED})
else()
    set(FORTRAN_LIB ${FORTRAN_REAL_FILE})
    string(REGEX MATCH "([a-z])*.so.([0-9]+)" FORTRAN_SINGLE_VERSIONED ${FORTRAN_NAME_VERSIONED})
    message(STATUS "FORTRAN_SINGLE_VERSIONED: " ${FORTRAN_SINGLE_VERSIONED})
endif()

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
        CMAKE_OPTION -DBUILD_TESTING=OFF -DNO_AFFINITY=ON
        -DBUILD_SHARED_LIBS=ON
        # The OpenBLAS multi-threading may conflict with mindspore since it's already multi-threading.
        # Also, multi-threading of OpenBLAS would make importing _c_expression much slower.
        -DUSE_THREAD=0
        # Mindspore is parallelized by OpenMP
        -DUSE_OPENMP=1
        )

include_directories(${openblas_INC})
#link_directories(${FORTRAN_REF_DIR})
set_property(TARGET openblas::openblas PROPERTY IMPORTED_GLOBAL TRUE)
add_library(mindspore::openblas ALIAS openblas::openblas)
