cmake_minimum_required(VERSION 3.16)
project(realtime_image_pthread LANGUAGES CXX)


if(APPLE)
    set(CMAKE_CXX_COMPILER "/usr/bin/c++" CACHE FILEPATH "C++ compiler" FORCE)
endif()


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

if(APPLE AND EXISTS "/opt/local/libexec/opencv4/cmake/OpenCVConfig.cmake")
    set(OpenCV_DIR "/opt/local/libexec/opencv4/cmake" CACHE PATH
        "MacPorts OpenCV package directory" FORCE)
endif()
find_package(OpenCV REQUIRED)

add_executable(realtime_image_pthread
  src/main.cpp
  src/App.cpp
  src/CaptureVideo.cpp
  src/FilterImage.cpp
  src/DetectMotion.cpp
  src/ComposeImage.cpp
  src/RecordVideo.cpp
  src/Display.cpp
  src/processing.cpp
)
target_include_directories(realtime_image_pthread PRIVATE include)
target_link_libraries(realtime_image_pthread PRIVATE
  Threads::Threads
  ${OpenCV_LIBS}
)
