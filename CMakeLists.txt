cmake_minimum_required(VERSION 3.14)
project(MyNNProject)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

add_compile_definitions(_USE_MATH_DEFINES)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/heads/main.zip
)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

set(OpenCV_DIR C:/opencv/opencv/build)
find_package(OpenCV REQUIRED)

add_executable(run_interval_nn
    train.cpp
)
target_link_libraries(run_interval_nn PRIVATE
    ${OpenCV_LIBS}
)

enable_testing()
add_subdirectory(tests)