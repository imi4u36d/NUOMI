cmake_minimum_required(VERSION 3.24)
project(nuomi LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-sign-compare
)

if(APPLE)
    add_compile_options(-arch arm64)
endif()

set(NUOMI_CORE_SOURCES
    src/gguf.cpp
    src/quant_tables.cpp
    src/quant_cpu.cpp
    src/metal_context.mm
    src/kernels.mm
    src/kv_cache.cpp
    src/qwen4_model.cpp
    src/vision.mm
    src/tokenizer.cpp
    src/sampler.cpp
    src/server.cpp
)

add_library(nuomi_core STATIC ${NUOMI_CORE_SOURCES})
target_include_directories(nuomi_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(nuomi_core PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)
target_link_libraries(nuomi_core PUBLIC
    "-framework Metal"
    "-framework Foundation"
    "-framework Accelerate"
    "-framework ImageIO"
    "-framework CoreGraphics"
    "-framework CoreFoundation"
)

add_executable(nuomi src/main.cpp)
target_link_libraries(nuomi PRIVATE nuomi_core)

add_executable(test_gguf_quant tests/test_gguf_quant.cpp)
target_link_libraries(test_gguf_quant PRIVATE nuomi_core)

add_executable(test_qwen4_ops tests/test_qwen4_ops.cpp)
target_link_libraries(test_qwen4_ops PRIVATE nuomi_core)

add_executable(test_qwen4_e2e tests/test_qwen4_e2e.mm)
target_link_libraries(test_qwen4_e2e PRIVATE nuomi_core)
target_compile_options(test_qwen4_e2e PRIVATE -fobjc-arc)

add_executable(bench_m5 tests/bench_m5.cpp)
target_link_libraries(bench_m5 PRIVATE nuomi_core)

add_executable(bench_focus tests/bench_focus.cpp)
target_link_libraries(bench_focus PRIVATE nuomi_core)

add_executable(test_batch_decode tests/test_batch_decode.cpp)
target_link_libraries(test_batch_decode PRIVATE nuomi_core)

add_executable(bench_batch_decode tests/bench_batch_decode.cpp)
target_link_libraries(bench_batch_decode PRIVATE nuomi_core)

add_executable(test_kmatmul_multi tests/test_kmatmul_multi.cpp)
target_link_libraries(test_kmatmul_multi PRIVATE nuomi_core)

add_executable(test_dispatch_cost tests/test_dispatch_cost.cpp)
target_link_libraries(test_dispatch_cost PRIVATE nuomi_core)

add_executable(test_draft_forward tests/test_draft_forward.cpp)
target_link_libraries(test_draft_forward PRIVATE nuomi_core)

add_executable(test_tree_draft tests/test_tree_draft.cpp)
target_link_libraries(test_tree_draft PRIVATE nuomi_core)

add_executable(test_gdn_r16 tests/test_gdn_r16.cpp)
target_link_libraries(test_gdn_r16 PRIVATE nuomi_core)

add_executable(test_iq3s_planes tests/test_iq3s_planes.cpp)
target_link_libraries(test_iq3s_planes PRIVATE nuomi_core)

add_executable(test_iq3s_gemm tests/test_iq3s_gemm.cpp)
target_link_libraries(test_iq3s_gemm PRIVATE nuomi_core)

add_executable(test_gemm_tile tests/test_gemm_tile.cpp)
target_link_libraries(test_gemm_tile PRIVATE nuomi_core)

add_executable(test_moe_tile tests/test_moe_tile.cpp)
target_link_libraries(test_moe_tile PRIVATE nuomi_core)

add_executable(test_moe_paths tests/test_moe_paths.cpp
    src/kernels.mm
    src/metal_context.mm
    src/quant_cpu.cpp
    src/quant_tables.cpp)
target_include_directories(test_moe_paths PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(test_moe_paths PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(test_moe_paths PRIVATE
    "-framework Metal"
    "-framework Foundation")

add_executable(test_tree_verify tests/test_tree_verify.cpp)
target_link_libraries(test_tree_verify PRIVATE nuomi_core)

add_executable(test_gemv_wide tests/test_gemv_wide.cpp)
target_link_libraries(test_gemv_wide PRIVATE nuomi_core)

add_executable(test_quant_audit tests/test_quant_audit.cpp)
target_link_libraries(test_quant_audit PRIVATE nuomi_core)

add_executable(test_persistent_gemm tests/test_persistent_gemm.cpp)
target_link_libraries(test_persistent_gemm PRIVATE nuomi_core)
