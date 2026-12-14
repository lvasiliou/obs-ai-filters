cmake_minimum_required(VERSION 3.24)
project(obs-ai-background VERSION 0.2.0 LANGUAGES CXX)

if(NOT WIN32)
  message(FATAL_ERROR "obs-ai-background currently targets Windows (DirectML, WinHTTP, WIC).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Populated by scripts/fetch-deps.ps1
set(DEPS_DIR "${CMAKE_SOURCE_DIR}/deps" CACHE PATH "Folder holding libobs headers, obs.lib and ONNX Runtime")

foreach(required
    "${DEPS_DIR}/obs-studio/libobs/obs-module.h"
    "${DEPS_DIR}/obs-lib/obs.lib"
    "${DEPS_DIR}/onnxruntime/include/onnxruntime_cxx_api.h"
    "${DEPS_DIR}/onnxruntime/lib/onnxruntime.lib")
  if(NOT EXISTS "${required}")
    message(FATAL_ERROR "Missing ${required}. Run scripts/fetch-deps.ps1 first.")
  endif()
endforeach()

add_library(obs-ai-background MODULE
  src/plugin-main.cpp
  src/background-filter.cpp
  src/inference-worker.cpp
  src/inference-worker.h
  src/onnx-segmenter.cpp
  src/http-segmenter.cpp
  src/segmenter.h
  src/speech-enhancer.cpp
  src/speech-enhancer.h
  src/studio-audio-filter.cpp
  src/voice-chain.h)

target_include_directories(obs-ai-background PRIVATE
  "${DEPS_DIR}/obs-studio/libobs"
  "${DEPS_DIR}/generated"
  "${DEPS_DIR}/onnxruntime/include")

target_link_libraries(obs-ai-background PRIVATE
  "${DEPS_DIR}/obs-lib/obs.lib"
  "${DEPS_DIR}/onnxruntime/lib/onnxruntime.lib"
  winhttp windowscodecs shlwapi ole32 oleaut32)

target_compile_definitions(obs-ai-background PRIVATE
  UNICODE _UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
  PLUGIN_VERSION="${PROJECT_VERSION}")

target_compile_options(obs-ai-background PRIVATE /utf-8 /W3 /EHsc /permissive-)

# Staged layout: dist/obs-ai-background/{bin/64bit,data}
set(STAGE "${CMAKE_SOURCE_DIR}/dist/obs-ai-background")
install(TARGETS obs-ai-background LIBRARY DESTINATION "${STAGE}/bin/64bit")
install(FILES
  "${DEPS_DIR}/onnxruntime/bin/onnxruntime.dll"
  "${DEPS_DIR}/directml/bin/DirectML.dll"
  DESTINATION "${STAGE}/bin/64bit")
install(DIRECTORY "${CMAKE_SOURCE_DIR}/data/" DESTINATION "${STAGE}/data")
install(DIRECTORY "${DEPS_DIR}/models/" DESTINATION "${STAGE}/data/models" OPTIONAL)
install(DIRECTORY "${DEPS_DIR}/models-audio/" DESTINATION "${STAGE}/data/audio-models" OPTIONAL)
