cmake_minimum_required(VERSION 3.16)

# Use the Apple toolchain to match MacPorts' C++ ABI.
if(APPLE)
    set(CMAKE_CXX_COMPILER "/usr/bin/c++" CACHE FILEPATH "C++ compiler" FORCE)
endif()

project(RealtimeImageProcessing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE AND EXISTS "/opt/local/libexec/opencv4/cmake/OpenCVConfig.cmake")
    set(OpenCV_DIR "/opt/local/libexec/opencv4/cmake" CACHE PATH
        "MacPorts OpenCV package directory")
endif()
find_package(OpenCV REQUIRED)

add_executable(realtime_image
    src/main.cpp
)

target_include_directories(realtime_image PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(realtime_image PRIVATE ${OpenCV_LIBS})
