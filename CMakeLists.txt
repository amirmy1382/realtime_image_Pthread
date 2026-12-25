cmake_minimum_required(VERSION 3.16)


project(RealtimeImageProcessing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_executable(realtime_image
    src/main.cpp
)

target_include_directories(realtime_image PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(realtime_image PRIVATE ${OpenCV_LIBS})
