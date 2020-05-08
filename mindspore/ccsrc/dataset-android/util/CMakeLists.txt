message("ANTHONY, in dataset-android/util/CMakeLists.txt")
add_library(dataset-android-utils OBJECT
    arena.cc
    circular_pool.cc
    memory_pool.cc
    cond_var.cc
    intrp_service.cc
    task.cc
    task_manager.cc
    service.cc
    services.cc
    lock.cc
    status.cc
    path.cc
    wait_post.cc
    sig_handler.cc
    random.cc)
