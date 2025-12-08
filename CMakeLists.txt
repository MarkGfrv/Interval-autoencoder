cmake_minimum_required(VERSION 3.14)
project(MyNNProject)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

set(OpenCV_DIR C:/opencv/opencv/build)

find_package(OpenCV REQUIRED)

add_executable(run_interval_nn
    train.cpp
)

target_link_libraries(run_interval_nn PRIVATE
    ${OpenCV_LIBS}
)