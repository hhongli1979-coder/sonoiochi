set(FFMPEG_FLAGS
        --disable-programs
        --disable-doc
        --disable-postproc
        --disable-decoder=av1
        --disable-libxcb
        --disable-hwaccels
        --disable-static
        --enable-shared
        --disable-x86asm
        )

set(REQ_URL "https://ffmpeg.org/releases/ffmpeg-5.1.2.tar.gz")
set(SHA256 "87fe8defa37ce5f7449e36047171fed5e4c3f4bb73eaccea8c954ee81393581c")

if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    set(FFMPEG_DLL_DIR $ENV{FFMPEG_CACHE_DIR})
    add_library(mindspore::avcodec SHARED IMPORTED GLOBAL)
    add_library(mindspore::avdevice SHARED IMPORTED GLOBAL)
    add_library(mindspore::avfilter SHARED IMPORTED GLOBAL)
    add_library(mindspore::avformat SHARED IMPORTED GLOBAL)
    add_library(mindspore::avutil SHARED IMPORTED GLOBAL)
    add_library(mindspore::swresample SHARED IMPORTED GLOBAL)
    add_library(mindspore::swscale SHARED IMPORTED GLOBAL)
    set_target_properties(mindspore::avcodec PROPERTIES IMPORTED_IMPLIB_RELEASE ${FFMPEG_DLL_DIR}/bin/avcodec.lib)
    set_target_properties(mindspore::avdevice PROPERTIES IMPORTED_IMPLIB_RELEASE ${FFMPEG_DLL_DIR}/bin/avdevice.lib)
    set_target_properties(mindspore::avfilter PROPERTIES IMPORTED_IMPLIB_RELEASE ${FFMPEG_DLL_DIR}/bin/avfilter.lib)
    set_target_properties(mindspore::avformat PROPERTIES IMPORTED_IMPLIB_RELEASE ${FFMPEG_DLL_DIR}/bin/avformat.lib)
    set_target_properties(mindspore::avutil PROPERTIES IMPORTED_IMPLIB_RELEASE ${FFMPEG_DLL_DIR}/bin/avutil.lib)
    set_target_properties(mindspore::swresample PROPERTIES IMPORTED_IMPLIB_RELEASE ${FFMPEG_DLL_DIR}/bin/swresample.lib)
    set_target_properties(mindspore::swscale PROPERTIES IMPORTED_IMPLIB_RELEASE ${FFMPEG_DLL_DIR}/bin/swscale.lib)
    include_directories(${FFMPEG_DLL_DIR}/include)
else()
    mindspore_add_pkg(ffmpeg
            VER 5.1.2
            LIBS avcodec avdevice avfilter avformat avutil swresample swscale
            URL ${REQ_URL}
            SHA256 ${SHA256}
            CONFIGURE_COMMAND ./configure ${FFMPEG_FLAGS}
            )

    include_directories(${ffmpeg_INC})

    if(CMAKE_SYSTEM_NAME MATCHES "Darwin")
        add_custom_target(
                link_ffmpeg ALL
                COMMAND echo hhhhhhhhhhhhhhhhhhhhhhh
                COMMENT "install tool name"
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -id @rpath/libavutil.57.dylib $<TARGET_FILE:ffmpeg::avutil>
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -id @rpath/libswresample.4.dylib $<TARGET_FILE:ffmpeg::swresample>
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -id @rpath/libswscale.6.dylib $<TARGET_FILE:ffmpeg::swscale>
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -id @rpath/libavformat.59.dylib $<TARGET_FILE:ffmpeg::avformat>
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -id @rpath/libavfilter.8.dylib $<TARGET_FILE:ffmpeg::avfilter>
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -id @rpath/libavdevice.59.dylib $<TARGET_FILE:ffmpeg::avdevice>
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -id @rpath/libavcodec.59.dylib $<TARGET_FILE:ffmpeg::avcodec>
                VERBATIM
        )
        
        # depend
        add_custom_command(
                TARGET link_ffmpeg
                COMMAND sh -c "otool -L $<TARGET_FILE:ffmpeg::swscale> | grep 'libavutil' | sed 's/^[[:space:]]*//' | sed -n 's|\\(.*\/lib\\)/.*|\\1|p' > ffmpegpath.txt"
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}/build"
                VERBATIM
        )

        MESSAGE(11111 ffmpeg_LIBPATH ${ffmpeg_LIBPATH})
        set(FFMPEG_PATH ${ffmpeg_LIBPATH})
        
        # swresample
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavutil.57.dylib @rpath/libavutil.57.dylib $<TARGET_FILE:ffmpeg::swresample>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        # swscale
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavutil.57.dylib @rpath/libavutil.57.dylib $<TARGET_FILE:ffmpeg::swscale>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        # avformat
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavutil.57.dylib @rpath/libavutil.57.dylib $<TARGET_FILE:ffmpeg::avformat>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libswresample.4.dylib @rpath/libswresample.4.dylib $<TARGET_FILE:ffmpeg::avformat>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavcodec.59.dylib @rpath/libavcodec.59.dylib $<TARGET_FILE:ffmpeg::avformat>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        # avfilter
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavutil.57.dylib @rpath/libavutil.57.dylib $<TARGET_FILE:ffmpeg::avfilter>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libswresample.4.dylib @rpath/libswresample.4.dylib $<TARGET_FILE:ffmpeg::avfilter>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavcodec.59.dylib @rpath/libavcodec.59.dylib $<TARGET_FILE:ffmpeg::avfilter>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavformat.59.dylib @rpath/libavformat.59.dylib $<TARGET_FILE:ffmpeg::avfilter>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libswscale.6.dylib @rpath/libswscale.6.dylib $<TARGET_FILE:ffmpeg::avfilter>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        # avdevice
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavutil.57.dylib @rpath/libavutil.57.dylib $<TARGET_FILE:ffmpeg::avdevice>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libswresample.4.dylib @rpath/libswresample.4.dylib $<TARGET_FILE:ffmpeg::avdevice>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavcodec.59.dylib @rpath/libavcodec.59.dylib $<TARGET_FILE:ffmpeg::avdevice>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavformat.59.dylib @rpath/libavformat.59.dylib $<TARGET_FILE:ffmpeg::avdevice>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libswscale.6.dylib @rpath/libswscale.6.dylib $<TARGET_FILE:ffmpeg::avdevice>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavfilter.8.dylib @rpath/libavfilter.8.dylib $<TARGET_FILE:ffmpeg::avdevice>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        # avcodec
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libavutil.57.dylib @rpath/libavutil.57.dylib $<TARGET_FILE:ffmpeg::avcodec>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
        add_custom_command(
                TARGET link_ffmpeg
                POST_BUILD
                COMMAND install_name_tool -change ${FFMPEG_PATH}/libswresample.4.dylib @rpath/libswresample.4.dylib $<TARGET_FILE:ffmpeg::avcodec>
                DEPENDS ${ffmpeg-some-file}
                VERBATIM
        )
    endif()

    add_library(mindspore::avcodec ALIAS ffmpeg::avcodec)
    add_library(mindspore::avdevice ALIAS ffmpeg::avdevice)
    add_library(mindspore::avfilter ALIAS ffmpeg::avfilter)
    add_library(mindspore::avformat ALIAS ffmpeg::avformat)
    add_library(mindspore::avutil ALIAS ffmpeg::avutil)
    add_library(mindspore::swresample ALIAS ffmpeg::swresample)
    add_library(mindspore::swscale ALIAS ffmpeg::swscale)
endif()
