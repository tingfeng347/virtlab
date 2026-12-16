cmake_minimum_required(VERSION 3.20)
project(VirtLab LANGUAGES CXX)
include(CTest)

# A host can supply the header roots directly and build without Python.
# For developers, use the same pinned headers as scripts/build_native.py.
function(virtlab_headers name expression)
    if(NOT ${name})
        find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "${expression}"
                        OUTPUT_VARIABLE result OUTPUT_STRIP_TRAILING_WHITESPACE
                        COMMAND_ERROR_IS_FATAL ANY)
        set(${name} "${result}" CACHE PATH "Location of ${name} headers")
    endif()
endfunction()
virtlab_headers(MUJOCO_INCLUDE_DIR "import pathlib,mujoco; print(pathlib.Path(mujoco.__file__).parent / 'include')")
virtlab_headers(NLOHMANN_JSON_INCLUDE_DIR "import nlohmann_json; print(nlohmann_json.get_include())")

file(GLOB core_sources CONFIGURE_DEPENDS native/*.cpp)
add_library(virtlab_core OBJECT ${core_sources})
target_compile_features(virtlab_core PUBLIC cxx_std_20)
target_include_directories(virtlab_core PUBLIC native "${MUJOCO_INCLUDE_DIR}" "${NLOHMANN_JSON_INCLUDE_DIR}")
set_target_properties(virtlab_core PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
if(MSVC)
    target_compile_options(virtlab_core PUBLIC /fp:precise /utf-8 /EHsc)
else()
    target_compile_options(virtlab_core PUBLIC -ffp-contract=off)
endif()
add_library(virtlab_runtime SHARED)
target_link_libraries(virtlab_runtime PRIVATE virtlab_core)
set_target_properties(virtlab_runtime PROPERTIES PREFIX "")

if(BUILD_TESTING)
    file(GLOB checks CONFIGURE_DEPENDS tests/native/test_*.cpp)
    foreach(path IN LISTS checks)
        get_filename_component(test_name "${path}" NAME_WE)
        add_executable(${test_name} "${path}")
        target_link_libraries(${test_name} PRIVATE virtlab_core)
        if(MSVC)
            target_compile_options(${test_name} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${test_name} PRIVATE -UNDEBUG)
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()

# Optional: run the C++ host against the real MuJoCo shared library and a
# compiled Panda tabletop. Neither Qt nor Python is linked into this program.
set(MUJOCO_LIBRARY "" CACHE FILEPATH "MuJoCo shared library")
set(VIRTLAB_TEST_SCENE "" CACHE FILEPATH "Compiled default Panda scene (.mjb)")
if(BUILD_TESTING AND MUJOCO_LIBRARY AND VIRTLAB_TEST_SCENE)
    # Let the scene compiler load this build, even with multi-config generators.
    file(GENERATE OUTPUT "runtime-$<CONFIG>.txt" CONTENT "$<TARGET_FILE:virtlab_runtime>")
    add_executable(native_panda tests/integration/native_panda.cpp)
    target_link_libraries(native_panda PRIVATE virtlab_core ${CMAKE_DL_LIBS})
    add_test(NAME native_panda COMMAND native_panda "${MUJOCO_LIBRARY}" "${VIRTLAB_TEST_SCENE}")
endif()
