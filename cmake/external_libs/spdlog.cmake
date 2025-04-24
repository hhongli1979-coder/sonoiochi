set(REQ_URL "https://github.com/gabime/spdlog/archive/refs/tags/v1.15.2.tar.gz")
set(SHA256 "7a80896357f3e8e920e85e92633b14ba0f229c506e6f978578bdc35ba09e9a5d")

mindspore_add_pkg(spdlog
        VER 1.15.2
        LIBS spdlog
        URL ${REQ_URL}
        SHA256 ${SHA256}
        CMAKE_OPTION " ")
include_directories(${spdlog_INC})
add_library(mindspore::spdlog ALIAS spdlog::spdlog)
