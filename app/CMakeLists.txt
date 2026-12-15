cmake_minimum_required(VERSION 3.16)
project(shitgpt LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Inference engine: plain C.
add_library(shitgpt_engine STATIC shitgpt.c)
target_include_directories(shitgpt_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(shitgpt_engine PRIVATE -O3 -march=native -ffast-math -Wall -Wextra)
target_link_libraries(shitgpt_engine PUBLIC m)

add_executable(shitgpt-cli cli.c)
target_link_libraries(shitgpt-cli PRIVATE shitgpt_engine)

# Desktop app: Qt 6 Widgets.
find_package(Qt6 COMPONENTS Widgets)
if(Qt6_FOUND)
  qt_standard_project_setup()
  add_executable(shitgpt-gui main.cpp)
  target_link_libraries(shitgpt-gui PRIVATE shitgpt_engine Qt6::Widgets)
else()
  message(WARNING "Qt6 Widgets not found: building only shitgpt-cli (install qt6-base-dev)")
endif()
