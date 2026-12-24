cmake_minimum_required(VERSION 3.24)
project(SHFT VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)
find_program(GLSLC_EXECUTABLE NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" REQUIRED)

message(STATUS "Vulkan Include: ${Vulkan_INCLUDE_DIRS}")
message(STATUS "Vulkan Library: ${Vulkan_LIBRARIES}")
message(STATUS "glslc: ${GLSLC_EXECUTABLE}")

# Compile all GLSL compute shaders to SPIR-V (Vulkan 1.3 / SPIR-V 1.6)
set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

set(SHADER_FILES
    dequant_gemm.comp
    dequant_gemm_coop.comp
    tiled_gqa_fwd.comp
    tiled_gqa_bwd.comp
    rmsnorm_rope.comp
    dequant_rmsnorm.comp
    swiglu.comp
    lora_fwd.comp
    lora_bwd.comp
    grad_reduce_pass1.comp
    grad_reduce_pass2.comp
    fused_adamw.comp
    layer_stats_dump.comp
    aux_ops.comp
    qwen35_ops.comp
    deltanet_bwd_w32.comp
)

set(SHADER_COMMON "${SHADER_SRC_DIR}/common_bda.glsl")
set(SPV_OUTPUTS "")

foreach(SHADER ${SHADER_FILES})
    set(SRC "${SHADER_SRC_DIR}/${SHADER}")
    set(DST "${SHADER_OUT_DIR}/${SHADER}.spv")
    add_custom_command(
        OUTPUT "${DST}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 --target-spv=spv1.6 -O -I "${SHADER_SRC_DIR}" "${SRC}" -o "${DST}"
        DEPENDS "${SRC}" "${SHADER_COMMON}"
        COMMENT "Compiling shader ${SHADER} -> ${SHADER}.spv"
        VERBATIM
    )
    list(APPEND SPV_OUTPUTS "${DST}")
endforeach()

add_custom_target(shft_shaders ALL DEPENDS ${SPV_OUTPUTS})

add_executable(shft
    src/main.cpp
    src/core/vk_context.cpp
    src/core/arena.cpp
    src/core/pipeline.cpp
    src/io/safetensors.cpp
    src/io/gguf.cpp
    src/engine/fmr.cpp
    src/engine/irm.cpp
    src/engine/scheduler.cpp
    src/engine/shft_engine.cpp
    src/engine/qwen35_engine.cpp
)

add_dependencies(shft shft_shaders)

target_include_directories(shft PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${Vulkan_INCLUDE_DIRS}
)

target_link_libraries(shft PRIVATE Vulkan::Vulkan)

if(MSVC)
    target_compile_options(shft PRIVATE /W4 /O2 /EHsc /utf-8 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(shft PRIVATE -Wall -Wextra -O3)
endif()

target_compile_definitions(shft PRIVATE
    SHFT_SHADER_DIR="${SHADER_OUT_DIR}"
)
