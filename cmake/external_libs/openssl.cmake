if(ENABLE_GITEE)
  set(REQ_URL "https://gitee.com/mirrors/openssl/repository/archive/openssl-3.0.7.tar.gz")
  set(SHA256 "e8f73590815846db286d215950fdef9b882bb6b886d50acb431c0285782fe35b")
else()
  set(REQ_URL "https://github.com/openssl/openssl/archive/refs/tags/openssl-3.0.7.tar.gz")
  set(SHA256 "e8f73590815846db286d215950fdef9b882bb6b886d50acb431c0285782fe35b")
endif()

if(BUILD_LITE)
  set(OPENSSL_PATCH_ROOT ${TOP_DIR}/third_party/patch/openssl)
else()
  set(OPENSSL_PATCH_ROOT ${CMAKE_SOURCE_DIR}/third_party/patch/openssl)
endif()

if(BUILD_LITE)
    if(PLATFORM_ARM64 AND ANDROID_NDK_TOOLCHAIN_INCLUDED)
        set(openssl_USE_STATIC_LIBS OFF)
        set(ANDROID_NDK_ROOT $ENV{ANDROID_NDK})
        set(PATH
            ${ANDROID_NDK_ROOT}/toolchains/llvm/prebuilt/linux-x86_64/bin:
            ${ANDROID_NDK_ROOT}/toolchains/arm-linux-androideabi-4.9/prebuilt/linux-x86_64/bin:
            $ENV{PATH})
        mindspore_add_pkg(openssl
                VER 3.0.7
                LIB_PATH lib64
                LIBS ssl crypto
                URL ${REQ_URL}
                SHA256 ${SHA256}
                CONFIGURE_COMMAND ./Configure android-arm64 -D__ANDROID_API__=29 no-zlib
                )
    elseif(PLATFORM_ARM32 AND ANDROID_NDK_TOOLCHAIN_INCLUDED)
        set(openssl_USE_STATIC_LIBS OFF)
        set(ANDROID_NDK_ROOT $ENV{ANDROID_NDK})
        set(PATH
            ${ANDROID_NDK_ROOT}/toolchains/llvm/prebuilt/linux-x86_64/bin:
            ${ANDROID_NDK_ROOT}/toolchains/arm-linux-androideabi-4.9/prebuilt/linux-x86_64/bin:
            $ENV{PATH})
        mindspore_add_pkg(openssl
                VER 3.0.7
                LIB_PATH lib64
                LIBS ssl crypto
                URL ${REQ_URL}
                SHA256 ${SHA256}
                CONFIGURE_COMMAND ./Configure android-arm -D__ANDROID_API__=19 no-zlib
                )
    elseif(${CMAKE_SYSTEM_NAME} MATCHES "Linux" OR APPLE)
        set(openssl_CFLAGS -fvisibility=hidden)
        mindspore_add_pkg(openssl
                VER 3.0.7
                LIB_PATH lib64
                LIBS ssl crypto
                URL ${REQ_URL}
                SHA256 ${SHA256}
                CONFIGURE_COMMAND ./config no-zlib no-shared
                )
    else()
        MESSAGE(FATAL_ERROR "openssl does not support compilation for the current environment.")
    endif()
    include_directories(${openssl_INC})
    add_library(mindspore::ssl ALIAS openssl::ssl)
    add_library(mindspore::crypto ALIAS openssl::crypto)
else()
    if(${CMAKE_SYSTEM_NAME} MATCHES "Linux" OR APPLE)
        set(openssl_CFLAGS -fvisibility=hidden)
        mindspore_add_pkg(openssl
                VER 3.0.7
                LIB_PATH lib64
                LIBS ssl crypto
                URL ${REQ_URL}
                SHA256 ${SHA256}
                CONFIGURE_COMMAND ./config no-zlib no-shared
                )
        include_directories(${openssl_INC})
        add_library(mindspore::ssl ALIAS openssl::ssl)
        add_library(mindspore::crypto ALIAS openssl::crypto)
    endif()
endif()