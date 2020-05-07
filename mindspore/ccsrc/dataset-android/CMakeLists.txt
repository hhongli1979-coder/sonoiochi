add_subdirectory(util)

set( object_files
  $<TARGET_OBJECTS:dataset-android-utils>
  $<TARGET_OBJECTS:_mindspore_common_obj>)

add_library( dataset-lib
  SHARED
  ${object_files} )

target_link_libraries( dataset-lib
          securec )
