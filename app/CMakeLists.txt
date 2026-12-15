cmake_minimum_required(VERSION 3.21)
project(shitgpt VERSION 1.1 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -march=native makes faster binaries that only run on CPUs like the build machine's.
# Fine for local builds; release builds leave it off.
option(SHITGPT_NATIVE "Optimize for this machine's CPU (binaries won't be portable)" OFF)
# Path to a model .bin to compile into the portable app. Empty = no portable target.
set(SHITGPT_EMBED_MODEL "" CACHE FILEPATH "Model .bin to build into shitgpt-portable")

# ---- inference engine: plain C ----
add_library(shitgpt_engine STATIC shitgpt.c)
target_include_directories(shitgpt_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(MSVC)
  target_compile_options(shitgpt_engine PRIVATE /O2 /fp:fast /W3)
  target_compile_definitions(shitgpt_engine PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(shitgpt_engine PRIVATE -O3 -ffast-math -Wall -Wextra)
  if(SHITGPT_NATIVE)
    target_compile_options(shitgpt_engine PRIVATE -march=native)
  endif()
  target_link_libraries(shitgpt_engine PUBLIC m)
endif()

add_executable(shitgpt-cli cli.c)
target_link_libraries(shitgpt-cli PRIVATE shitgpt_engine)
if(MSVC)
  target_compile_definitions(shitgpt-cli PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# ---- desktop app: Qt 6 Widgets ----
find_package(Qt6 COMPONENTS Widgets)
if(NOT Qt6_FOUND)
  message(WARNING "Qt6 Widgets not found: building only shitgpt-cli (install qt6-base-dev)")
  return()
endif()
qt_standard_project_setup()

function(shitgpt_gui target title)
  add_executable(${target} WIN32 MACOSX_BUNDLE main.cpp)
  target_link_libraries(${target} PRIVATE shitgpt_engine Qt6::Widgets)
  if(WIN32 OR APPLE)  # "shitGPT.exe" / "shitGPT Portable.app" for end users
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${title}")
  endif()
  set_target_properties(${target} PROPERTIES
    MACOSX_BUNDLE_BUNDLE_NAME "${title}"
    MACOSX_BUNDLE_GUI_IDENTIFIER "io.github.1stwbsm.${target}"
    MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}")
endfunction()

shitgpt_gui(shitgpt-gui "shitGPT")

if(SHITGPT_EMBED_MODEL)
  if(NOT EXISTS "${SHITGPT_EMBED_MODEL}")
    message(FATAL_ERROR "SHITGPT_EMBED_MODEL not found: ${SHITGPT_EMBED_MODEL}")
  endif()
  shitgpt_gui(shitgpt-portable "shitGPT Portable")
  target_compile_definitions(shitgpt-portable PRIVATE SHITGPT_EMBEDDED_MODEL)
  set_source_files_properties("${SHITGPT_EMBED_MODEL}" PROPERTIES QT_RESOURCE_ALIAS shitgpt.bin)
  # BIG_RESOURCES puts the 40+ MB blob straight into an object file instead of a giant .cpp.
  qt_add_resources(shitgpt-portable model
    PREFIX "/"
    BIG_RESOURCES
    OPTIONS -no-compress
    FILES "${SHITGPT_EMBED_MODEL}")
endif()
