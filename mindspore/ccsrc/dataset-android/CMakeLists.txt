message("ANTHONY, in dataset-android CMakeLists")
add_subdirectory(util)

set( object_files
  $<TARGET_OBJECTS:dataset-android-utils>)

add_library( dataset-lib
  SHARED
  ${object_files} )

target_link_libraries( dataset-lib
  PRIVATE
  mindspore
  securec )
