# whisper.cpp 1.8.3 includes rte.glsl twice in SET_ROWS shaders, which
# glslc rejects during optimization. Only edit the crate's OUT_DIR copy.
if(NOT GGML_VULKAN OR NOT DEFINED ENV{OUT_DIR})
    return()
endif()
get_filename_component(copy "$ENV{OUT_DIR}/whisper.cpp" ABSOLUTE)
if(NOT CMAKE_SOURCE_DIR STREQUAL copy)
    return()
endif()

# Windows paths end at 259 characters. The shader generator is a project of its own, nested
# 76 characters deeper than this one, and the longest path of all is in its compiler checks:
# 172 characters more than this folder. From 88 on that fails, so 75 leaves 12 to spare.
# Build that helper in the temporary folder then. ExternalProject reads EP_BASE, and
# subdirectories inherit it. Shorter paths build as usual.
string(LENGTH "${CMAKE_BINARY_DIR}" build_path_length)
if(CMAKE_HOST_WIN32 AND build_path_length GREATER 75 AND DEFINED ENV{TEMP})
    string(MD5 build_id "${CMAKE_BINARY_DIR}")
    string(SUBSTRING "${build_id}" 0 12 build_id)
    file(TO_CMAKE_PATH "$ENV{TEMP}/whisper-shaders-${build_id}" short_dir)
    set_property(DIRECTORY PROPERTY EP_BASE "${short_dir}")
    if(build_path_length GREATER 160)
        message(WARNING "The build path is ${build_path_length} characters long and may fail. Set CARGO_TARGET_DIR to a shorter folder.")
    endif()
    unset(build_id)
    unset(short_dir)
endif()
unset(build_path_length)
set(shader_dir "${copy}/ggml/src/ggml-vulkan/vulkan-shaders")
set(shader "${shader_dir}/rte.glsl")
if(EXISTS "${shader}")
    file(READ "${shader}" src)
    if(src MATCHES "RoundingModeRTE" AND NOT src MATCHES "WHISPER_RTE_INCLUDED")
        file(WRITE "${shader}" "#ifndef WHISPER_RTE_INCLUDED\n#define WHISPER_RTE_INCLUDED\n${src}\n#endif\n")
    endif()
endif()
unset(copy)
unset(shader_dir)
unset(shader)
unset(src)
