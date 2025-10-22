cmake_minimum_required(VERSION 3.23)  # FILE_SET HEADERS needs 3.23
project(gaussian_splat CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Auto-pick vcpkg toolchain if available
if(DEFINED ENV{VCPKG_ROOT} AND EXISTS "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
  set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" CACHE STRING "" FORCE)
  # set(VCPKG_TARGET_TRIPLET "x64-windows" CACHE STRING "")
endif()

# ------- Options -------
option(GS_WITH_CERES "Enable Ceres (Local BA)" OFF)
# Turn ONNX ON since you want to use a local SDK
option(GS_WITH_ONNX  "Enable ONNX Runtime (depth mask)" OFF)

# Your local ONNX Runtime (CPU) root; can be overridden at configure time
set(ONNXRUNTIME_DIR "C:/Users/Public/digital_forestry/onnx/onnxruntime-win-x64-1.23.1"
    CACHE PATH "Root folder of ONNX Runtime SDK (must contain include/, lib/ and/or bin/)")

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

if(GS_WITH_CERES)
  find_package(Ceres QUIET)
endif()

# ------- ONNX Runtime detection (prefer manual dir you provided) -------
set(HAVE_ONNXRUNTIME OFF)
set(ONNXRUNTIME_IMPORTED_TARGET "")

if(GS_WITH_ONNX)
  # Prefer manual SDK when ONNXRUNTIME_DIR points to a valid header
  if(EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
    set(HAVE_ONNXRUNTIME ON)
    message(STATUS "ONNX Runtime: using manual directory: ${ONNXRUNTIME_DIR}")
  else()
    # Fallback: try vcpkg (in case user later switches)
    find_package(onnxruntime CONFIG QUIET)
    if(onnxruntime_FOUND)
      set(HAVE_ONNXRUNTIME ON)
      set(ONNXRUNTIME_IMPORTED_TARGET onnxruntime::onnxruntime)
      message(STATUS "ONNX Runtime: found via find_package(onnxruntime)")
    else()
      message(WARNING "ONNX Runtime not found. Checked ${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h and vcpkg; disabling SLAM_USE_ONNX.")
    endif()
  endif()
endif()

# ------- Target -------
add_executable(gaussian_splat
  src/main.cpp
  # add other .cpp files here (e.g., if you split implementations)
)

target_include_directories(gaussian_splat PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(gaussian_splat PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
)

# Ceres (optional)
if(Ceres_FOUND)
  target_link_libraries(gaussian_splat PRIVATE Ceres::ceres)
  target_compile_definitions(gaussian_splat PRIVATE GAUSSIAN_SPLAT_WITH_CERES)
else()
  message(STATUS "Ceres: NOT found (Local BA disabled)")
endif()

# ONNX (manual or vcpkg)
if(HAVE_ONNXRUNTIME)
  if(ONNXRUNTIME_IMPORTED_TARGET)
    # vcpkg path
    target_link_libraries(gaussian_splat PRIVATE ${ONNXRUNTIME_IMPORTED_TARGET})
  else()
    # Manual folder setup (your provided path)
    target_include_directories(gaussian_splat PRIVATE "${ONNXRUNTIME_DIR}/include")
    if(MSVC)
      # Typical layout: lib/ has import libs; bin/ has DLLs (older zips may place DLLs in lib/)
      if(EXISTS "${ONNXRUNTIME_DIR}/lib")
        target_link_directories(gaussian_splat PRIVATE "${ONNXRUNTIME_DIR}/lib")
      endif()
      target_link_libraries(gaussian_splat PRIVATE onnxruntime)
      # Copy runtime DLLs next to the exe (try both bin/ and lib/ locations)
      add_custom_command(TARGET gaussian_splat POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ONNXRUNTIME_DIR}/bin/onnxruntime.dll" "$<TARGET_FILE_DIR:gaussian_splat>/"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:gaussian_splat>/"
      )
    endif()
  endif()

  target_compile_definitions(gaussian_splat PRIVATE SLAM_USE_ONNX)
  message(STATUS "ONNX Runtime: enabled (SLAM_USE_ONNX defined)")
else()
  message(STATUS "ONNX Runtime: NOT enabled")
endif()

# Make headers show up under the project in VS
if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.23)
  target_sources(gaussian_splat
    PUBLIC
      FILE_SET HEADERS
      BASE_DIRS include
      FILES
        include/slam/Types.h
        include/slam/Frame.h
        include/slam/MapPoint.h
        include/slam/Keyframe.h
        include/slam/Map.h
        include/slam/Feature.h
        include/slam/Triangulation.h
        include/slam/Optimizer.h
        include/slam/Tracker.h
        include/slam/System.h
        include/slam/DepthMaskONNX.h
  )
else()
  file(GLOB_RECURSE GS_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/include/*.h" "${CMAKE_SOURCE_DIR}/include/*.hpp")
  source_group(TREE "${CMAKE_SOURCE_DIR}/include" FILES ${GS_HEADERS})
  target_sources(gaussian_splat PRIVATE ${GS_HEADERS})
endif()

# Visual Studio niceties
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT gaussian_splat)
if (MSVC)
  target_compile_options(gaussian_splat PRIVATE /bigobj)
  set_property(TARGET gaussian_splat PROPERTY VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
  set(VS_DBG_ENV "PATH=%PATH%;$<TARGET_FILE_DIR:gaussian_splat>\nMODELS_DIR=${CMAKE_SOURCE_DIR}/models")
  set_property(TARGET gaussian_splat PROPERTY VS_DEBUGGER_ENVIRONMENT "${VS_DBG_ENV}")

  # Auto-copy dependent DLLs from linked imported targets (vcpkg case)
  if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
    add_custom_command(TARGET gaussian_splat POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_RUNTIME_DLLS:gaussian_splat> $<TARGET_FILE_DIR:gaussian_splat>
      COMMAND_EXPAND_LISTS)
  endif()
endif()

message(STATUS "OpenCV: ${OpenCV_VERSION}")
if(Ceres_FOUND)
  message(STATUS "Ceres: found")
endif()
