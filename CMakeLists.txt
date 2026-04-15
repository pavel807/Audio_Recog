cmake_minimum_required(VERSION 3.10)
project(AcousticLetterRecognition VERSION 1.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic -O2)
elseif(MSVC)
    add_compile_options(/W4 /O2)
endif()

# Detect platform
if(APPLE)
    set(IS_MACOS TRUE)
    message(STATUS "Building for macOS")
elseif(UNIX)
    set(IS_LINUX TRUE)
    message(STATUS "Building for Linux/Unix")
elseif(WIN32)
    set(IS_WINDOWS TRUE)
    message(STATUS "Building for Windows")
endif()

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Platform-specific source files
set(SOURCES src/main.cpp)

if(IS_MACOS)
    list(APPEND SOURCES src/audio_capture_macos.mm)
    message(STATUS "Adding macOS audio capture module (Core Audio)")
endif()

# Main executable
add_executable(acoustic_recognizer ${SOURCES})

# Link pthread for threading support (Linux/macOS)
find_package(Threads REQUIRED)
target_link_libraries(acoustic_recognizer Threads::Threads)

# macOS-specific frameworks
if(IS_MACOS)
    # Core Audio framework for audio capture
    target_link_libraries(acoustic_recognizer 
        "-framework CoreAudio"
        "-framework AudioToolbox"
        "-framework AudioUnit"
        "-framework Foundation"
    )
    message(STATUS "Linked macOS frameworks: CoreAudio, AudioToolbox, AudioUnit, Foundation")
endif()

# Installation
install(TARGETS acoustic_recognizer DESTINATION bin)

# Print configuration summary
message(STATUS "")
message(STATUS "=== Acoustic Letter Recognition Configuration ===")
message(STATUS "Version: ${PROJECT_VERSION}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Platform: ${CMAKE_SYSTEM_NAME}")
message(STATUS "Install prefix: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "")
