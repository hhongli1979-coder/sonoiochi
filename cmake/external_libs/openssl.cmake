set(VER 1.1.1m)

# patch 'm' -> 0d -> 13 ('a' -> 01 -> 1, 'f' -> 06 -> 6, 'p' -> 10 -> 16, etc.)
set(VER_FOR_COMP 1.1.1.13)

string(REPLACE "." "_" _url_ver ${VER})

if(ENABLE_GITEE)
  set(REQ_URL "https://gitee.com/mirrors/openssl/repository/archive/OpenSSL_${_url_ver}.tar.gz")
  set(MD5 "710c2368d28f1a25ab92e25b5b9b11ec")
else()
  set(REQ_URL "https://github.com/openssl/openssl/archive/refs/tags/OpenSSL_${_url_ver}.tar.gz")
  set(MD5 "710c2368d28f1a25ab92e25b5b9b11ec")
endif()

if(BUILD_LITE)
  if(PLATFORM_ARM64 AND ANDROID_NDK_TOOLCHAIN_INCLUDED)
    set(OpenSSL_USE_STATIC_LIBS OFF)
    set(ANDROID_NDK_ROOT $ENV{ANDROID_NDK})
    set(PATH ${ANDROID_NDK_ROOT}/toolchains/llvm/prebuilt/linux-x86_64/bin:
      ${ANDROID_NDK_ROOT}/toolchains/arm-linux-androideabi-4.9/prebuilt/linux-x86_64/bin: $ENV{PATH})
    set(CONFIGURE_COMMAND ./Configure android-arm64 -D__ANDROID_API__=29 no-zlib)
  elseif(PLATFORM_ARM32 AND ANDROID_NDK_TOOLCHAIN_INCLUDED)
    set(ANDROID_NDK_ROOT $ENV{ANDROID_NDK})
    set(PATH ${ANDROID_NDK_ROOT}/toolchains/llvm/prebuilt/linux-x86_64/bin:
      ${ANDROID_NDK_ROOT}/toolchains/arm-linux-androideabi-4.9/prebuilt/linux-x86_64/bin: $ENV{PATH})
    set(CONFIGURE_COMMAND ./Configure android-arm -D__ANDROID_API__=19 no-zlib)
  elseif(${CMAKE_SYSTEM_NAME} MATCHES "Linux" OR APPLE)
    set(CONFIGURE_COMMAND ./config no-zlib)
  else()
    message(FATAL_ERROR "openssl does not support compilation for the current environment.")
  endif()
else()
  if(${CMAKE_SYSTEM_NAME} MATCHES "Linux" OR APPLE)
    set(CONFIGURE_COMMAND ./config no-zlib no-shared)
  endif()
endif()

if(NOT "${CONFIGURE_COMMAND}" STREQUAL "")
  mindspore_add_pkg(
    OpenSSL
    VER ${VER_FOR_COMP}
    LIBS SSL Crypto
    URL ${REQ_URL}
    MD5 ${MD5}
    CONFIGURE_COMMAND ${CONFIGURE_COMMAND}
    GEN_CMAKE_CONFIG
    TARGET_ALIAS mindspore::ssl OpenSSL::SSL
    TARGET_ALIAS mindspore::crypto OpenSSL::Crypto)
endif()
