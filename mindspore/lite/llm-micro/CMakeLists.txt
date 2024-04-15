cmake_minimum_required(VERSION 3.14)

project(llm-micro LANGUAGES C CXX ASM)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

message(STATUS "Build for system: " ${CMAKE_SYSTEM_NAME})
message(STATUS "Build for processor: " ${CMAKE_SYSTEM_PROCESSOR})

# Build options
option(MSLITELLM_ENABLE_TEST "Enable CppKit test?" ON)
message(STATUS "Enable ut test? " ${MSLITELLM_ENABLE_TEST})

# Configure CCache to accelerate compiling if available.
find_program(CCACHE_FOUND ccache)
if(CCACHE_FOUND)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ccache)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK ccache)
endif()

# Set global compiler options.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    if(CMAKE_SYSTEM_NAME MATCHES "Android")
        add_compile_options(-march=armv8.2-a+fp16fml) # use armv8 fp16 feature.
    else()
        # Linux aarch64
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv8-a+fp16")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8-a+fp16")
    endif()
endif()

# third party dependencies
add_subdirectory(third_party)

# source
add_subdirectory(src)

# tests
if(MSLITELLM_ENABLE_TEST)
    include(CTest)
    enable_testing()
    add_subdirectory(test)
endif()

