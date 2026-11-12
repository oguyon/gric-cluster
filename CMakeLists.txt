cmake_minimum_required(VERSION 3.10)
project(image_cluster C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if (CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra)
endif()

option(ENABLE_NATIVE "Optimize for host CPU (-march=native)" ON)

if(ENABLE_NATIVE)
    set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -funroll-loops -fno-math-errno -g")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -funroll-loops -fno-math-errno -g")
endif()

find_package(PkgConfig REQUIRED)

# Optional Dependencies
pkg_check_modules(CFITSIO cfitsio)
if (CFITSIO_FOUND)
    add_definitions(-DUSE_CFITSIO)
    message(STATUS "CFITSIO found. FITS format supported.")
else()
    message(WARNING "CFITSIO not found. FITS format disabled.")
endif()

find_package(PNG)
if (PNG_FOUND)
    add_definitions(-DUSE_PNG)
    message(STATUS "PNG found. PNG output supported.")
else()
    message(WARNING "PNG not found. PNG output disabled.")
endif()

pkg_check_modules(FFMPEG libavformat libavcodec libswscale libavutil)
if (FFMPEG_FOUND)
    add_definitions(-DUSE_FFMPEG)
    message(STATUS "FFmpeg found. Video input supported.")
else()
    message(WARNING "FFmpeg not found. Video input disabled.")
endif()

# Check for ImageStreamIO via pkg-config
pkg_check_modules(IMAGESTREAMIO ImageStreamIO)
if (IMAGESTREAMIO_FOUND)
    add_definitions(-DUSE_IMAGESTREAMIO)
    message(STATUS "ImageStreamIO found. Streaming input supported.")
else()
    message(WARNING "ImageStreamIO not found. Streaming input disabled.")
endif()

# Check for Milk framework (FPS and processinfo) via pkg-config
option(ENABLE_MILK "Enable Milk framework (FPS and processinfo) integration" ON)
if (ENABLE_MILK)
    pkg_check_modules(MILK milk)
    if (MILK_FOUND)
        message(STATUS "Milk framework found. Building milk-fpsexec-gric-cluster and libmilkgric.")
    else()
        message(STATUS "Milk framework not found. Milk adapter disabled.")
    endif()
endif()

find_package(OpenMP)
if (OpenMP_C_FOUND)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    message(STATUS "OpenMP found.")
else()
    message(WARNING "OpenMP not found. Multithreading disabled.")
endif()

option(USE_BLAS "Enable external BLAS library acceleration" OFF)
if (USE_BLAS)
    find_package(BLAS)
    if (BLAS_FOUND)
        add_definitions(-DUSE_BLAS)
        message(STATUS "BLAS found. External GEMM acceleration enabled.")
    else()
        message(WARNING "BLAS requested but not found. Using in-tree micro-kernel.")
    endif()
endif()

option(ENABLE_CUDA "Enable NVIDIA CUDA GPU acceleration" OFF)
if (ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if (CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        add_definitions(-DUSE_CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89")
        endif()
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -mno-avx512bf16 -Xcompiler -mno-amx-tile")
        message(STATUS "CUDA found: ${CMAKE_CUDA_COMPILER} (Architectures: ${CMAKE_CUDA_ARCHITECTURES})")
    else()
        message(FATAL_ERROR "ENABLE_CUDA=ON requested but CUDA compiler (nvcc) not found.")
    endif()
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(GLOB_RECURSE HELP_TOPIC_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/docs/help/*.md")
set(HELP_TOPICS_GEN_C "${CMAKE_CURRENT_BINARY_DIR}/help_topics_gen.c")
add_custom_command(
    OUTPUT "${HELP_TOPICS_GEN_C}"
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_help_c.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/docs/help"
            "${HELP_TOPICS_GEN_C}"
    DEPENDS ${HELP_TOPIC_FILES}
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_help_c.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/c_embed.py"
    COMMENT "Generating embedded Markdown help topics database"
)

file(GLOB_RECURSE MCP_RECIPE_FILES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/docs/recipes/*.md")
file(GLOB_RECURSE MCP_SUITE_FILES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/docs/suite/*.json")
set(MCP_CONTENT_GEN_C "${CMAKE_CURRENT_BINARY_DIR}/mcp_content_gen.c")
add_custom_command(
    OUTPUT "${MCP_CONTENT_GEN_C}"
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mcp_content.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/docs"
            "${MCP_CONTENT_GEN_C}"
    DEPENDS ${MCP_RECIPE_FILES} ${MCP_SUITE_FILES}
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mcp_content.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/c_embed.py"
    COMMENT "Generating embedded MCP recipes and suite catalog database"
)

include_directories(SYSTEM
    ${CFITSIO_INCLUDE_DIRS}
    ${PNG_INCLUDE_DIRS}
    ${FFMPEG_INCLUDE_DIRS}
    ${IMAGESTREAMIO_INCLUDE_DIRS}
)

include_directories(
    include
    src/libgric
    ${CMAKE_CURRENT_BINARY_DIR}
    src
    src/base
    src/base/sys
    src/base/format
    src/third_party
    src/third_party/cjson
    src/quant
    src/accel
    src/accel/gpu
    src/engine
    src/engine/api
    src/engine/cluster/core
    src/engine/cluster/math
    src/engine/cluster/io
    src/engine/cluster/steps
    src/engine/cluster/trace
    src/engine/cluster/gpu
    src/engine/knn
    src/engine/knn/core
    src/engine/knn/search
    src/engine/knn/pruning
    src/engine/knn/cache
    src/engine/knn/cross
    src/engine/knn/io
    src/engine/knn/gpu
    src/engine/locate
    src/ui
    src/ui/cli
    src/ui/help
    src/apps
    src/apps/gric-cluster
    src/apps/gric-knn
    src/apps/gric-probe
    src/tools/diagnostics/dimdensity
    src/shared
    src/shared/quant
    src/shared/format
    src/shared/sys
    src/shared/cli
    src/gric-cluster/core
    src/gric-cluster/math
    src/gric-cluster/io
    src/gric-cluster/help
    src/gric-cluster/steps
    src/gric-cluster/trace
    src/gric-knn
    src/gric-knn/core
    src/gric-knn/search
    src/gric-knn/pruning
    src/gric-knn/cache
    src/gric-knn/cross
    src/gric-knn/io
    src/gric-knn/cli
    src/gric-probe
    src/gpu
    src/gric-knn/gpu
    src/gric-cluster/gpu
)

link_directories(
    ${CFITSIO_LIBRARY_DIRS}
    ${PNG_LIBRARY_DIRS}
    ${FFMPEG_LIBRARY_DIRS}
    ${IMAGESTREAMIO_LIBRARY_DIRS}
    ${MILK_LIBRARY_DIRS}
)

# Library Sources (libgric)
set(LIBGRIC_SRCS
    src/engine/api/gric_api.c
    src/engine/api/gric_api_grow.c
    src/engine/cluster/core/cluster_core.c
    src/engine/cluster/core/cluster_step.c
    src/engine/cluster/core/cluster_step_prep.c
    src/engine/cluster/core/cluster_quant_filter.c
    src/engine/cluster/core/cluster_mgmt.c
    src/engine/cluster/core/frame_info_arena.c
    src/engine/cluster/core/cluster_bounds.c
    src/engine/cluster/core/cluster_shm.c
    src/engine/cluster/core/cluster_reassign.c
    src/engine/cluster/core/tile_state.c
    src/engine/cluster/core/cluster_core_multitile.c
    src/engine/cluster/core/tile_map.c
    src/engine/cluster/io/frame_scatter.c
    src/engine/cluster/io/cluster_io_multitile.c
    src/engine/cluster/math/cluster_math.c
    src/engine/cluster/math/cluster_prune.c
    src/engine/cluster/math/cluster_scandist.c
    src/engine/cluster/math/framedistance.c
    src/engine/cluster/math/framedistance_cutoff.c
    src/engine/cluster/math/framedistance_batch.c
    src/engine/cluster/math/framedistance_batch_float.c
    src/engine/cluster/math/framedistance_batch_double.c
    src/engine/cluster/math/cluster_gemm_dist.c
    src/engine/cluster/math/tuple_retrieval.c
    src/engine/cluster/io/cluster_io.c
    src/engine/cluster/io/cluster_io_log.c
    src/engine/cluster/io/cluster_io_results.c
    src/engine/cluster/io/frameread.c
    src/engine/cluster/io/frameread_ascii.c
    src/engine/cluster/io/frameread_fits.c
    src/engine/cluster/io/frameread_ffmpeg.c
    src/engine/cluster/io/frameread_stream.c
    src/engine/cluster/io/png_io.c
    src/engine/cluster/steps/initialize_initial_cluster.c
    src/engine/cluster/steps/compute_priors_and_mixing.c
    src/engine/cluster/steps/select_next_measurement_target.c
    src/engine/cluster/steps/measure_distance_to_cluster.c
    src/engine/cluster/steps/update_probabilities_and_pruning.c
    src/engine/cluster/steps/update_geometric_probabilities.c
    src/engine/cluster/steps/handle_new_cluster_creation.c
    src/engine/cluster/steps/record_step_assignment.c
    src/engine/cluster/steps/update_consistency_mask.c
    src/engine/cluster/trace/cluster_trace.c
    src/base/format/gric_bin_io.c
    src/engine/locate/cluster_locator.c
    src/quant/scalar_quant.c
    src/quant/scalar_quant_fastscan.c
    src/quant/scalar_quant_filter.c
    src/quant/residual_quant.c
    src/quant/product_quant.c
    src/quant/quant_memo.c
    src/quant/rabit_quant.c
    src/base/sys/gric_profile.c
    src/base/sys/gric_rss.c
    src/base/sys/gric_simd.c
    src/base/sys/gric_mem.c
    src/quant/e8_lattice.c
    src/quant/eq16_quant.c
    src/quant/eq16_dist.c
    src/quant/eq16_filter.c
)

add_library(gric SHARED ${LIBGRIC_SRCS})
add_library(gric_static STATIC ${LIBGRIC_SRCS})
set_target_properties(gric_static PROPERTIES OUTPUT_NAME "gric")

# UI, CLI and terminal formatting library
add_library(gric_ui STATIC
    src/ui/cli/cli_colors.c
    src/ui/cli/cli_opt.c
    src/third_party/cjson/cJSON.c
)
target_include_directories(gric_ui PUBLIC
    src/ui/cli
    src/third_party/cjson
    src/shared
)
target_link_libraries(gric_ui PUBLIC m)

if (OpenMP_C_FOUND)
    target_link_libraries(gric PUBLIC OpenMP::OpenMP_C)
    target_link_libraries(gric_static PUBLIC OpenMP::OpenMP_C)
endif()
target_link_libraries(gric PUBLIC
    ${CFITSIO_LIBRARIES}
    ${FFMPEG_LIBRARIES}
    ${IMAGESTREAMIO_LIBRARIES}
    m
)
target_link_libraries(gric_static PUBLIC
    ${CFITSIO_LIBRARIES}
    ${FFMPEG_LIBRARIES}
    ${IMAGESTREAMIO_LIBRARIES}
    m
)
if (USE_BLAS AND BLAS_FOUND)
    target_link_libraries(gric PUBLIC ${BLAS_LIBRARIES})
    target_link_libraries(gric_static PUBLIC ${BLAS_LIBRARIES})
endif()
if (PNG_FOUND)
    target_link_libraries(gric PUBLIC ${PNG_LIBRARIES})
    target_link_libraries(gric_static PUBLIC ${PNG_LIBRARIES})
endif()
if (ENABLE_CUDA)
    target_sources(gric PRIVATE
        src/accel/gpu/cuda_common.cu
        src/accel/gpu/cuda_anchor_store.cu
        src/engine/cluster/gpu/cluster_cuda.cu
    )
    target_link_libraries(gric PUBLIC CUDA::cublas CUDA::cudart)
    target_sources(gric_static PRIVATE
        src/accel/gpu/cuda_common.cu
        src/accel/gpu/cuda_anchor_store.cu
        src/engine/cluster/gpu/cluster_cuda.cu
    )
    target_link_libraries(gric_static PUBLIC CUDA::cublas CUDA::cudart)
endif()

add_executable(gric-cluster
    src/apps/gric-cluster/main.c
    src/apps/gric-cluster/cluster_cli.c
    src/apps/gric-cluster/config_utils.c
    src/ui/help/cluster_help.c
    src/ui/help/cluster_help_format.c
    src/ui/help/cluster_help_content.c
    src/ui/help/help_md_render.c
    ${HELP_TOPICS_GEN_C}
    src/apps/gric-probe/probe_engine.c
)
target_link_libraries(gric-cluster PRIVATE gric gric_ui)

add_executable(test_libgric_c tests/test_libgric_c.c)
target_link_libraries(test_libgric_c PRIVATE gric m)
add_test(NAME test_libgric_c COMMAND test_libgric_c)

add_executable(test_libgric_cpp tests/test_libgric_cpp.cpp)
target_link_libraries(test_libgric_cpp PRIVATE gric m)
add_test(NAME test_libgric_cpp COMMAND test_libgric_cpp)

add_executable(test_frame_info_arena tests/test_frame_info_arena.c)
target_link_libraries(test_frame_info_arena PRIVATE gric m)
add_test(NAME test_frame_info_arena COMMAND test_frame_info_arena)

add_executable(test_gric_mem tests/test_gric_mem.c)
target_link_libraries(test_gric_mem PRIVATE gric m)
add_test(NAME test_gric_mem COMMAND test_gric_mem)

add_executable(test_gric_rss tests/test_gric_rss.c)
target_link_libraries(test_gric_rss PRIVATE gric m)
add_test(NAME test_gric_rss COMMAND test_gric_rss)

option(ENABLE_BINDINGS_TESTS "Enable Rust and Julia bindings tests in CTest" ON)

if(CMAKE_C_FLAGS MATCHES "-fsanitize=" OR CMAKE_SHARED_LINKER_FLAGS MATCHES "-fsanitize=")
    set(ENABLE_BINDINGS_TESTS OFF)
endif()

if(ENABLE_BINDINGS_TESTS)
    find_program(CARGO_EXECUTABLE cargo)
    if(CARGO_EXECUTABLE)
        add_test(
            NAME test_bindings_rust
            COMMAND ${CMAKE_COMMAND} -E env
                GRIC_BUILD_DIR=${CMAKE_BINARY_DIR}
                LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}:$ENV{LD_LIBRARY_PATH}
                DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}:$ENV{DYLD_LIBRARY_PATH}
                DYLD_FALLBACK_LIBRARY_PATH=${CMAKE_BINARY_DIR}:$ENV{DYLD_FALLBACK_LIBRARY_PATH}
                ${CARGO_EXECUTABLE} test
                    --manifest-path ${CMAKE_SOURCE_DIR}/bindings/rust/Cargo.toml
        )
        set_tests_properties(test_bindings_rust PROPERTIES DEPENDS gric)
    endif()

    find_program(JULIA_EXECUTABLE julia)
    if(JULIA_EXECUTABLE)
        add_test(
            NAME test_bindings_julia
            COMMAND ${CMAKE_COMMAND} -E env
                LIBGRIC_PATH=${CMAKE_BINARY_DIR}
                LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}:$ENV{LD_LIBRARY_PATH}
                DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}:$ENV{DYLD_LIBRARY_PATH}
                DYLD_FALLBACK_LIBRARY_PATH=${CMAKE_BINARY_DIR}:$ENV{DYLD_FALLBACK_LIBRARY_PATH}
                ${JULIA_EXECUTABLE} --project=${CMAKE_SOURCE_DIR}/bindings/julia
                ${CMAKE_SOURCE_DIR}/bindings/julia/test/runtests.jl
        )
        set_tests_properties(test_bindings_julia PROPERTIES DEPENDS gric)
    endif()
endif()

add_executable(gric-mktxtseq
    src/tools/generators/mktestseq.c
    src/shared/format/gric_gen_patterns.c
    src/shared/format/gric_bin_io.c
    src/shared/cli/cli_colors.c
)
target_link_libraries(gric-mktxtseq m)

add_executable(gric-mk4dataset
    src/tools/generators/mk4dataset.c
    src/shared/cli/cli_colors.c
)
target_link_libraries(gric-mk4dataset m)

add_executable(gric-plot
    src/gric-plot/plot_clusters.c
    src/gric-plot/plot_log_parser.c
    src/gric-plot/plot_render.c
    src/gric-plot/canvas/canvas.c
    src/shared/cli/cli_colors.c
)
if (PNG_FOUND)
    target_link_libraries(gric-plot ${PNG_LIBRARIES} m)
else()
    target_link_libraries(gric-plot m)
endif()

add_executable(gric-mkclusteredfile src/tools/generators/mkclusteredfile.c src/shared/cli/cli_colors.c)
target_link_libraries(gric-mkclusteredfile m)

add_executable(gric-NDmodel src/tools/generators/model_nd.c src/shared/cli/cli_colors.c)
target_link_libraries(gric-NDmodel m)

if (CFITSIO_FOUND)
    add_executable(gric-gen-balls src/tools/generators/gen_bouncing_balls.c)
    target_link_libraries(gric-gen-balls m ${CFITSIO_LIBRARIES})
    target_include_directories(gric-gen-balls PRIVATE ${CFITSIO_INCLUDE_DIRS})

    add_executable(gric-gen-asteroid src/tools/generators/gen_asteroid.c)
    target_link_libraries(gric-gen-asteroid m ${CFITSIO_LIBRARIES})
    target_include_directories(gric-gen-asteroid PRIVATE ${CFITSIO_INCLUDE_DIRS})
    if (OpenMP_C_FOUND)
        target_link_libraries(gric-gen-asteroid OpenMP::OpenMP_C)
    endif()

    add_executable(gric-asteroid-recon-test src/tools/generators/test_asteroid_recon.c)
    target_link_libraries(gric-asteroid-recon-test m ${CFITSIO_LIBRARIES})
    target_include_directories(gric-asteroid-recon-test PRIVATE ${CFITSIO_INCLUDE_DIRS})
    if (OpenMP_C_FOUND)
        target_link_libraries(gric-asteroid-recon-test OpenMP::OpenMP_C)
    endif()
endif()

add_executable(gric-ascii-spot-2-video src/tools/converters/ascii-spot-2-video.c src/shared/cli/cli_colors.c)
target_link_libraries(gric-ascii-spot-2-video m ${IMAGESTREAMIO_LIBRARIES})

if (IMAGESTREAMIO_FOUND)
    add_executable(gric-txt2stream src/tools/converters/txt2stream.c src/shared/cli/cli_colors.c)
    target_link_libraries(gric-txt2stream ${IMAGESTREAMIO_LIBRARIES} m)

    add_executable(gric-stream-to-pipe src/tools/converters/stream_to_pipe.c src/shared/cli/cli_colors.c)
    target_link_libraries(gric-stream-to-pipe ${IMAGESTREAMIO_LIBRARIES} m)
endif()

set(GRIC_BASE_INSTALLED_PROGRAMS
    gric-cluster
    gric-status
    gric-info
    gric-help
    gric-benchmark
    gric-simd-bench
    gric-tune
    gric-cluster-analysis
    gric-server
    gric-knn
    gric-knn-avg
    gric-dimdensity
    gric-bin2ascii
    gric-ascii2bin
    gric-mktxtseq
    gric-mk4dataset
    gric-plot
    gric-probe
    gric-mcp
    gric-ascii-spot-2-video
    gric-mkclusteredfile
    gric-NDmodel
    gric-cluster-probe
)
set_property(GLOBAL PROPERTY GRIC_INSTALLED_PROGRAMS "${GRIC_BASE_INSTALLED_PROGRAMS}")

if (ENABLE_MILK AND MILK_FOUND)
    add_subdirectory(src/gric-fps)
endif()

# gric-status tool
add_executable(gric-status
    src/gric-status/gric-status.c
    src/gric-status/status_classic.c
    src/gric-status/status_watch.c
    src/gric-status/status_terminal.c
    src/gric-status/status_shm.c
    src/gric-status/status_tui.c
    src/shared/cli/cli_colors.c
)


# gric-info tool
add_executable(gric-info src/tools/diagnostics/gric-info.c src/shared/cli/cli_colors.c)

# gric-help tool
add_executable(gric-help src/tools/diagnostics/gric-help.c src/shared/cli/cli_colors.c)

# gric-benchmark tool
add_executable(gric-benchmark
    src/gric-benchmark/gric-benchmark.c
    src/gric-benchmark/benchmark_cli.c
    src/gric-benchmark/benchmark_runner.c
    src/gric-benchmark/benchmark_report.c
    src/gric-benchmark/benchmark_utils.c
    src/gric-benchmark/test_list.c
    src/shared/cli/cli_colors.c
)

# gric-simd-bench tool
add_executable(gric-simd-bench
    src/tools/benchmarks/bench_simd_scaling.c
    src/shared/sys/gric_simd.c
)
target_include_directories(gric-simd-bench PRIVATE src/shared src)
target_link_libraries(gric-simd-bench m)

# gric-tune tool
add_executable(gric-tune
    src/tools/diagnostics/gric-tune.c
    src/shared/cli/cli_colors.c
)
target_link_libraries(gric-tune m)

# gric-cluster-analysis tool
add_executable(gric-cluster-analysis
    src/gric-cluster-analysis/gric-cluster-analysis.c
    src/gric-cluster-analysis/analysis_parser.c
    src/gric-cluster-analysis/analysis_stats.c
    src/gric-cluster-analysis/analysis_report.c
    src/shared/cli/cli_colors.c
)
target_link_libraries(gric-cluster-analysis m)

# gric-server tool (Native C desktop micro-server for GUI)
add_executable(gric-server
    src/gric-server/server_main.c
    src/gric-server/http_server.c
    src/gric-server/api_handlers.c
    src/gric-server/server_http_utils.c
    src/gric-server/server_job_mgmt.c
    src/gric-server/server_fs_api.c
    src/gric-server/server_cli_runner.c
    src/shared/cli/cli_colors.c
)
target_include_directories(gric-server PRIVATE src/gric-server src src/gric-cluster/core)
if (ENABLE_CUDA)
    target_sources(gric-server PRIVATE
        src/gpu/cuda_common.cu
    )
    target_link_libraries(gric-server CUDA::cublas CUDA::cudart)
endif()

# gric-knn core library
set(KNN_CORE_SRCS
    src/engine/knn/core/knn_heap.c
    src/engine/knn/io/knn_loader.c
    src/engine/knn/io/knn_parser.c
    src/engine/knn/cache/knn_cache.c
    src/engine/knn/cache/knn_cache_layout.c
    src/engine/knn/search/knn_tree.c
    src/engine/knn/io/knn_reader.c
    src/engine/knn/core/knn_engine.c
    src/engine/knn/pruning/knn_pruning.c
    src/engine/knn/search/knn_member_search.c
    src/engine/knn/search/knn_member_quant.c
    src/engine/knn/search/knn_cluster_search.c
    src/engine/knn/cross/knn_cross_dataset.c
    src/engine/knn/cross/knn_cross_route.c
    src/engine/knn/cross/knn_cross_eval.c
    src/engine/knn/io/knn_writer.c
)
add_library(gric_knn_static STATIC ${KNN_CORE_SRCS})
target_include_directories(gric_knn_static PUBLIC
    src/engine/knn
    src/engine/cluster/math
    src/quant
    src/base
    src/shared
    src
)
target_link_libraries(gric_knn_static PUBLIC gric_static m)
if (OpenMP_C_FOUND)
    target_link_libraries(gric_knn_static PUBLIC OpenMP::OpenMP_C)
endif()
if (USE_BLAS AND BLAS_FOUND)
    target_link_libraries(gric_knn_static PUBLIC ${BLAS_LIBRARIES})
endif()
if (CFITSIO_FOUND)
    target_link_libraries(gric_knn_static PUBLIC ${CFITSIO_LIBRARIES})
    target_include_directories(gric_knn_static PUBLIC ${CFITSIO_INCLUDE_DIRS})
endif()
if (ENABLE_CUDA)
    target_sources(gric_knn_static PRIVATE
        src/accel/gpu/cuda_common.cu
        src/accel/gpu/cuda_anchor_store.cu
        src/accel/gpu/cuda_ivf_index.cu
        src/engine/knn/gpu/knn_cuda.cu
        src/engine/knn/gpu/knn_cuda_ivf.cu
    )
    target_link_libraries(gric_knn_static PUBLIC CUDA::cublas CUDA::cudart)
endif()

# gric-knn tool
add_executable(gric-knn
    src/apps/gric-knn/main.c
    src/apps/gric-knn/knn_cli.c
)
target_link_libraries(gric-knn PRIVATE gric_knn_static gric_static gric_ui m)
if (OpenMP_C_FOUND)
    target_link_libraries(gric-knn PRIVATE OpenMP::OpenMP_C)
endif()
if (USE_BLAS AND BLAS_FOUND)
    target_link_libraries(gric-knn PRIVATE ${BLAS_LIBRARIES})
endif()
if (CFITSIO_FOUND)
    target_link_libraries(gric-knn PRIVATE ${CFITSIO_LIBRARIES})
    target_include_directories(gric-knn PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (ENABLE_CUDA)
    target_link_libraries(gric-knn PRIVATE CUDA::cublas CUDA::cudart)
endif()

# gric-knn-avg reconstruction tool
add_executable(gric-knn-avg
    src/apps/gric-knn/knn_reconstruct.c
    src/engine/knn/io/knn_reader.c
    src/ui/cli/cli_colors.c
    src/base/format/gric_bin_io.c
    src/base/sys/gric_simd.c
)
target_include_directories(gric-knn-avg PRIVATE src/gric-knn src/shared src)
target_link_libraries(gric-knn-avg m)
if (OpenMP_C_FOUND)
    target_link_libraries(gric-knn-avg OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(gric-knn-avg ${CFITSIO_LIBRARIES})
    target_include_directories(gric-knn-avg PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()

# gric-dimdensity tool
add_executable(gric-dimdensity
    src/tools/diagnostics/dimdensity/main.c
    src/tools/diagnostics/dimdensity/dimdensity_loader.c
    src/tools/diagnostics/dimdensity/dimdensity_mle.c
    src/tools/diagnostics/dimdensity/dimdensity_mack.c
    src/tools/diagnostics/dimdensity/dimdensity_stats.c
    src/tools/diagnostics/dimdensity/dimdensity_writer.c
    src/shared/cli/cli_colors.c
    src/shared/format/gric_bin_io.c
)
target_include_directories(gric-dimdensity PRIVATE src/tools/diagnostics/dimdensity src)
target_link_libraries(gric-dimdensity m)
if (OpenMP_C_FOUND)
    target_link_libraries(gric-dimdensity OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(gric-dimdensity ${CFITSIO_LIBRARIES})
    target_include_directories(gric-dimdensity PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()

# gric-ascii2bin tool
add_executable(gric-ascii2bin
    src/tools/converters/ascii2bin.c
    src/shared/format/gric_bin_io.c
    src/shared/cli/cli_colors.c
)
target_link_libraries(gric-ascii2bin m)

# gric-bin2ascii tool
add_executable(gric-bin2ascii
    src/tools/converters/bin2ascii.c
    src/shared/format/gric_bin_io.c
    src/shared/cli/cli_colors.c
)
target_link_libraries(gric-bin2ascii m)

# gric-probe dataset characterization tool
add_executable(gric-probe
    src/apps/gric-probe/main.c
    src/apps/gric-probe/probe_engine.c
    src/apps/gric-probe/probe_report.c
    src/base/sys/gric_profile.c
    src/engine/locate/cluster_locator.c
    src/base/format/gric_bin_io.c
    src/quant/scalar_quant.c
    src/quant/scalar_quant_fastscan.c
    src/quant/scalar_quant_filter.c
    src/quant/residual_quant.c
    src/quant/e8_lattice.c
    src/quant/eq16_quant.c
    src/quant/eq16_dist.c
    src/quant/eq16_filter.c
    src/ui/cli/cli_colors.c
    src/base/sys/gric_simd.c
)
target_include_directories(gric-probe PRIVATE src/apps/gric-probe src/base src/quant src/engine src/shared src)
target_link_libraries(gric-probe m)
if (OpenMP_C_FOUND)
    target_link_libraries(gric-probe OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(gric-probe ${CFITSIO_LIBRARIES})
    target_include_directories(gric-probe PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(gric-probe ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(gric-probe PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()

add_custom_command(
    TARGET gric-probe POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink
            $<TARGET_FILE_NAME:gric-probe>
            "${CMAKE_CURRENT_BINARY_DIR}/gric-cluster-probe"
    COMMENT "Creating gric-cluster-probe alias symlink"
)

add_custom_target(gric_build_info ALL
    COMMAND ${CMAKE_COMMAND}
            -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GricBuildInfo.cmake
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/gric_build_info.h"
    COMMENT "Updating gric_build_info.h git metadata"
)

# gric_mcp_core shared object library
add_library(gric_mcp_core OBJECT
    src/gric-mcp/mcp_dispatch.c
    src/gric-mcp/mcp_registry.c
    src/gric-mcp/mcp_exec.c
    src/gric-mcp/mcp_validate.c
    src/gric-mcp/mcp_tools.c
    src/gric-mcp/mcp_fps_schema.c
    src/gric-mcp/mcp_staleness.c
    src/gric-mcp/mcp_prompts.c
    src/gric-mcp/tools/tool_audit_code_style.c
    src/gric-mcp/tools/tool_align_parameters.c
    src/gric-mcp/tools/tool_inspect_simd.c
    src/gric-mcp/tools/tool_verify_invariants.c
    src/gric-mcp/tools/tool_inspect_run.c
    src/gric-mcp/tools/tool_probe_dataset.c
    src/gric-mcp/tools/tool_probe_shm.c
    src/gric-mcp/tools/tool_help.c
    src/gric-mcp/tools/tool_fps_ops.c
    src/gric-mcp/tools/tool_dev_build_test.c
    src/gric-mcp/tools/tool_dev_golden_compare.c
    src/gric-mcp/tools/tool_dev_bench.c
    src/gric-mcp/tools/tool_dev_layering.c
    src/gric-mcp/tools/tool_dev_sanitize.c
    src/gric-mcp/mcp_jobs.c
    src/gric-mcp/tools/tool_jobs.c
    src/gric-mcp/tools/tool_param_advisor.c
    src/gric-mcp/tools/tool_command_linter.c
    src/gric-mcp/tools/tool_run_analysis.c
    src/gric-mcp/tools/tool_knn_quality.c
    src/gric-mcp/tools/tool_plot.c
    ${HELP_TOPICS_GEN_C}
    ${MCP_CONTENT_GEN_C}
    src/shared/cjson/cJSON.c
    src/shared/cli/cli_colors.c
    src/gric-cluster-analysis/analysis_parser.c
    src/gric-cluster-analysis/analysis_stats.c
    src/gric-probe/probe_engine.c
    src/gric-probe/probe_report.c
    src/shared/sys/gric_profile.c
    src/engine/locate/cluster_locator.c
    src/shared/format/gric_bin_io.c
    src/shared/quant/scalar_quant.c
    src/shared/quant/scalar_quant_fastscan.c
    src/shared/quant/scalar_quant_filter.c
    src/shared/quant/residual_quant.c
    src/shared/quant/e8_lattice.c
    src/shared/quant/eq16_quant.c
    src/shared/quant/eq16_dist.c
    src/shared/quant/eq16_filter.c
    src/shared/sys/gric_simd.c
)
add_dependencies(gric_mcp_core gric_build_info)
target_include_directories(gric_mcp_core PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src/gric-fps
    src
    ${CMAKE_CURRENT_BINARY_DIR}
)
if (OpenMP_C_FOUND)
    target_compile_options(gric_mcp_core PRIVATE ${OpenMP_C_FLAGS})
endif()
if (CFITSIO_FOUND)
    target_include_directories(gric_mcp_core PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_include_directories(gric_mcp_core PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
    target_compile_definitions(gric_mcp_core PRIVATE USE_IMAGESTREAMIO)
endif()

# gric-mcp Model Context Protocol (MCP) server
add_executable(gric-mcp
    src/gric-mcp/gric-mcp.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(gric-mcp PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
)
target_link_libraries(gric-mcp m)
if (OpenMP_C_FOUND)
    target_link_libraries(gric-mcp OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(gric-mcp ${CFITSIO_LIBRARIES})
    target_include_directories(gric-mcp PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(gric-mcp ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(gric-mcp PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()

if (CFITSIO_FOUND)
    target_compile_definitions(gric-info PRIVATE USE_CFITSIO)
    target_compile_definitions(gric-info PRIVATE CFITSIO_VERSION_STR=\"${CFITSIO_VERSION}\")
    target_compile_definitions(gric-info PRIVATE CFITSIO_LOCATION_STR=\"${CFITSIO_LIBDIR}\")
endif()

if (PNG_FOUND)
    target_compile_definitions(gric-info PRIVATE USE_PNG)
    target_compile_definitions(gric-info PRIVATE PNG_VERSION_STR=\"${PNG_VERSION_STRING}\")
    # PNG_LIBRARIES is often a list, assume first item is main lib
    list(GET PNG_LIBRARIES 0 PNG_MAIN_LIB)
    target_compile_definitions(gric-info PRIVATE PNG_LOCATION_STR=\"${PNG_MAIN_LIB}\")
endif()

if (FFMPEG_FOUND)
    target_compile_definitions(gric-info PRIVATE USE_FFMPEG)
    
    set(MY_FFMPEG_VER "${FFMPEG_VERSION}")
    if ("${MY_FFMPEG_VER}" STREQUAL "" AND FFMPEG_libavformat_VERSION)
        set(MY_FFMPEG_VER "${FFMPEG_libavformat_VERSION}")
    endif()
    target_compile_definitions(gric-info PRIVATE FFMPEG_VERSION_STR=\"${MY_FFMPEG_VER}\")

    set(MY_FFMPEG_LOC "${FFMPEG_LIBDIR}")
    if ("${MY_FFMPEG_LOC}" STREQUAL "")
         set(MY_FFMPEG_LOC "System Default")
    endif()
    target_compile_definitions(gric-info PRIVATE FFMPEG_LOCATION_STR=\"${MY_FFMPEG_LOC}\")
endif()

if (IMAGESTREAMIO_FOUND)
    target_compile_definitions(gric-info PRIVATE USE_IMAGESTREAMIO)
    target_compile_definitions(gric-info PRIVATE IMAGESTREAMIO_VERSION_STR=\"${IMAGESTREAMIO_VERSION}\")
    target_compile_definitions(gric-info PRIVATE IMAGESTREAMIO_LOCATION_STR=\"${IMAGESTREAMIO_LIBDIR}\")
endif()

if (OpenMP_C_FOUND)
    target_compile_definitions(gric-info PRIVATE USE_OPENMP)
    target_compile_definitions(gric-info PRIVATE OPENMP_VERSION_STR=\"${OpenMP_C_VERSION}\")
endif()

# ==============================================================================
# Installation
# ==============================================================================
install(TARGETS
    gric-cluster
    gric-status
    gric-info
    gric-help
    gric-benchmark
    gric-simd-bench
    gric-tune
    gric-cluster-analysis
    gric-server
    gric-knn
    gric-knn-avg
    gric-dimdensity
    gric-bin2ascii
    gric-ascii2bin
    gric-mktxtseq
    gric-mk4dataset
    gric-plot
    gric-probe
    gric-mcp
    gric-ascii-spot-2-video
    gric-mkclusteredfile
    gric-NDmodel
    RUNTIME DESTINATION bin
)

install(CODE "
    file(CREATE_LINK gric-probe
        \$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/gric-cluster-probe
        SYMBOLIC)
")

install(TARGETS gric gric_static
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(DIRECTORY include/gric
    DESTINATION include
)

if (IMAGESTREAMIO_FOUND)
    install(TARGETS gric-txt2stream gric-stream-to-pipe
        RUNTIME DESTINATION bin
    )
endif()

if (CFITSIO_FOUND)
    install(TARGETS gric-gen-balls gric-gen-asteroid gric-asteroid-recon-test
        RUNTIME DESTINATION bin
    )
endif()

get_property(ALL_INSTALLED_PROGRAMS GLOBAL PROPERTY GRIC_INSTALLED_PROGRAMS)
if (IMAGESTREAMIO_FOUND)
    list(APPEND ALL_INSTALLED_PROGRAMS gric-txt2stream gric-stream-to-pipe)
endif()
if (CFITSIO_FOUND)
    list(APPEND ALL_INSTALLED_PROGRAMS gric-gen-balls gric-gen-asteroid gric-asteroid-recon-test)
endif()
string(REPLACE ";" "\n" ALL_INSTALLED_PROGRAMS_STR "${ALL_INSTALLED_PROGRAMS}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/installed_programs.txt" "${ALL_INSTALLED_PROGRAMS_STR}\n")

# ==============================================================================
# Testing & CTest Integration
# ==============================================================================
enable_testing()

add_test(NAME test_coordinate_clustering
    COMMAND gric-cluster 0.5 "${CMAKE_SOURCE_DIR}/tests/test_strat.txt" -maxim 1000 -outdir /tmp/ctest_strat_out)

add_test(NAME test_sequence_generator
    COMMAND gric-mktxtseq 1000 /tmp/ctest_spiral.txt 2Dspiral)

add_test(NAME test_spiral_clustering
    COMMAND gric-cluster 0.1 /tmp/ctest_spiral.txt -maxim 1000 -outdir /tmp/ctest_spiral_out -txt)

add_test(NAME test_knn_spiral
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_out -k 10 -dtmin 5 -o /tmp/ctest_knn_spiral.txt)
set_tests_properties(test_knn_spiral PROPERTIES DEPENDS test_spiral_clustering)

# gric-knn must exit non-zero when its results cannot be written.
add_test(NAME test_knn_unwritable_output
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_out -k 10 -dtmin 5
            -o /nonexistent_gric_dir/knn.txt)
set_tests_properties(test_knn_unwritable_output PROPERTIES
    DEPENDS test_spiral_clustering WILL_FAIL TRUE)

add_test(NAME test_spiral_clustering_double
    COMMAND gric-cluster 0.1 /tmp/ctest_spiral.txt -maxim 1000
            -outdir /tmp/ctest_spiral_double_out -double)
set_tests_properties(test_spiral_clustering_double PROPERTIES DEPENDS test_sequence_generator)

add_test(NAME test_spiral_clustering_sparse_bounds
    COMMAND gric-cluster 0.1 /tmp/ctest_spiral.txt -maxim 1000
            -outdir /tmp/ctest_spiral_sparse_out -sparse_dcc -sparse_dcc_extra_evals 5)
set_tests_properties(test_spiral_clustering_sparse_bounds PROPERTIES DEPENDS test_sequence_generator)

add_test(NAME test_swap_remove_eviction
    COMMAND gric-cluster 0.1 "${CMAKE_SOURCE_DIR}/tests/test_strat.txt" -maxim 500
            -maxcl 20 -maxcl_strategy discard -swap-remove -outdir /tmp/ctest_swap_remove_out)

add_test(NAME test_knn_spiral_double
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_double_out
            -k 10 -dtmin 5 -double -o /tmp/ctest_knn_spiral_double.txt)
set_tests_properties(test_knn_spiral_double PROPERTIES DEPENDS test_spiral_clustering_double)

add_test(NAME test_spiral_clustering_sq8
    COMMAND gric-cluster 0.1 /tmp/ctest_spiral.txt -maxim 1000
            -outdir /tmp/ctest_spiral_sq8_out -sq8)
set_tests_properties(test_spiral_clustering_sq8 PROPERTIES DEPENDS test_sequence_generator)

add_test(NAME test_knn_spiral_sq8
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq8_out
            -k 10 -dtmin 5 -no-reciprocal -sq8 -sq8-save /tmp/ctest_spiral.sq8
            -o /tmp/ctest_knn_spiral_sq8.txt)
set_tests_properties(test_knn_spiral_sq8 PROPERTIES DEPENDS test_spiral_clustering_sq8)

add_test(NAME test_knn_spiral_sq8_load
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq8_out
            -k 10 -dtmin 5 -no-reciprocal -sq8 -sq8-load /tmp/ctest_spiral.sq8
            -o /tmp/ctest_knn_spiral_sq8_load.txt)
set_tests_properties(test_knn_spiral_sq8_load PROPERTIES DEPENDS test_knn_spiral_sq8)

add_test(NAME test_spiral_clustering_sq16
    COMMAND gric-cluster 0.1 /tmp/ctest_spiral.txt -maxim 1000
            -outdir /tmp/ctest_spiral_sq16_out -sq16)
set_tests_properties(test_spiral_clustering_sq16 PROPERTIES DEPENDS test_sequence_generator)

add_test(NAME test_knn_spiral_sq16
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -sq16 -sq16-save /tmp/ctest_spiral.sq16
            -o /tmp/ctest_knn_spiral_sq16.txt)
set_tests_properties(test_knn_spiral_sq16 PROPERTIES DEPENDS test_spiral_clustering_sq16)

add_test(NAME test_knn_spiral_sq16_load
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -sq16 -sq16-load /tmp/ctest_spiral.sq16
            -o /tmp/ctest_knn_spiral_sq16_load.txt)
set_tests_properties(test_knn_spiral_sq16_load PROPERTIES DEPENDS test_knn_spiral_sq16)

add_test(NAME test_knn_spiral_sq16_sparse
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -sq16 -sq16-sparse
            -o /tmp/ctest_knn_spiral_sq16_sparse.txt)
set_tests_properties(test_knn_spiral_sq16_sparse PROPERTIES DEPENDS test_spiral_clustering_sq16)

add_test(NAME test_knn_spiral_sq16_sparse_lru
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -sq16 -sq16-sparse-lru
            -o /tmp/ctest_knn_spiral_sq16_sparse_lru.txt)
set_tests_properties(test_knn_spiral_sq16_sparse_lru
    PROPERTIES DEPENDS test_spiral_clustering_sq16)

add_test(NAME test_knn_spiral_rq8
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -rq8 -rq8-save /tmp/ctest_spiral.rq8
            -o /tmp/ctest_knn_spiral_rq8.txt)
set_tests_properties(test_knn_spiral_rq8 PROPERTIES DEPENDS test_spiral_clustering_sq16)

add_test(NAME test_knn_spiral_rq8_load
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -rq8 -rq8-load /tmp/ctest_spiral.rq8
            -o /tmp/ctest_knn_spiral_rq8_load.txt)
set_tests_properties(test_knn_spiral_rq8_load PROPERTIES DEPENDS test_knn_spiral_rq8)

add_test(NAME test_knn_spiral_rabitq
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -rabitq -rabitq-bits 1
            -rabitq-save /tmp/ctest_spiral.rabitq
            -o /tmp/ctest_knn_spiral_rabitq.txt)
set_tests_properties(test_knn_spiral_rabitq PROPERTIES DEPENDS test_spiral_clustering_sq16)

add_test(NAME test_knn_spiral_rabitq_load
    COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_sq16_out
            -k 10 -dtmin 5 -no-reciprocal -rabitq
            -rabitq-load /tmp/ctest_spiral.rabitq
            -o /tmp/ctest_knn_spiral_rabitq_load.txt)
set_tests_properties(test_knn_spiral_rabitq_load PROPERTIES DEPENDS test_knn_spiral_rabitq)

add_test(NAME test_8d_sequence_generator
    COMMAND gric-mktxtseq 1000 /tmp/ctest_8d.txt 8Drandom)

add_test(NAME test_8d_clustering_eq16
    COMMAND gric-cluster 0.3 /tmp/ctest_8d.txt -maxim 1000
            -outdir /tmp/ctest_8d_eq16_out -eq16)
set_tests_properties(test_8d_clustering_eq16 PROPERTIES DEPENDS test_8d_sequence_generator)

add_test(NAME test_knn_8d_eq16
    COMMAND gric-knn /tmp/ctest_8d.txt /tmp/ctest_8d_eq16_out
            -k 10 -dtmin 5 -no-reciprocal -eq16 -eq16-save /tmp/ctest_8d.eq16
            -o /tmp/ctest_knn_8d_eq16.txt)
set_tests_properties(test_knn_8d_eq16 PROPERTIES DEPENDS test_8d_clustering_eq16)

add_test(NAME test_knn_8d_eq16_load
    COMMAND gric-knn /tmp/ctest_8d.txt /tmp/ctest_8d_eq16_out
            -k 10 -dtmin 5 -no-reciprocal -eq16 -eq16-load /tmp/ctest_8d.eq16
            -o /tmp/ctest_knn_8d_eq16_load.txt)
set_tests_properties(test_knn_8d_eq16_load PROPERTIES DEPENDS test_knn_8d_eq16)

add_test(NAME test_knn_8d_eq16_sparse
    COMMAND gric-knn /tmp/ctest_8d.txt /tmp/ctest_8d_eq16_out
            -k 10 -dtmin 5 -no-reciprocal -eq16 -eq16-sparse
            -o /tmp/ctest_knn_8d_eq16_sparse.txt)
set_tests_properties(test_knn_8d_eq16_sparse PROPERTIES DEPENDS test_8d_clustering_eq16)

if (CFITSIO_FOUND)
    add_test(NAME test_bouncing_balls_single_gen
        COMMAND gric-gen-balls -n 1 -r 5.0 -W 32 -H 32 -f 500 -s 42 /tmp/ctest_balls_1.fits)
    add_test(NAME test_bouncing_balls_single_cluster
        COMMAND gric-cluster 3.0 /tmp/ctest_balls_1.fits -outdir /tmp/ctest_balls_1_out)
    set_tests_properties(test_bouncing_balls_single_cluster PROPERTIES DEPENDS test_bouncing_balls_single_gen)

    add_test(NAME test_knn_balls
        COMMAND gric-knn /tmp/ctest_balls_1.fits /tmp/ctest_balls_1_out -k 5 -dtmin 2 -o /tmp/ctest_knn_balls.fits)
    set_tests_properties(test_knn_balls PROPERTIES DEPENDS test_bouncing_balls_single_cluster)

    add_test(NAME test_bouncing_balls_coll_gen
        COMMAND gric-gen-balls -n 3 -r 5.0 -W 32 -H 32 -f 500 -s 42 /tmp/ctest_balls_3.fits)
    add_test(NAME test_bouncing_balls_coll_cluster
        COMMAND gric-cluster 3.0 /tmp/ctest_balls_3.fits -outdir /tmp/ctest_balls_3_out)
    set_tests_properties(test_bouncing_balls_coll_cluster PROPERTIES DEPENDS test_bouncing_balls_coll_gen)
endif()

add_test(NAME test_benchmark_smoke
    COMMAND gric-benchmark -p 2Dspiral -n 500)

# -entropy with quantized prefilters (SQ8 is on by default). This 20-frame sample used to make
# the search loop spin forever on a cluster already dismissed by the prefilter.
foreach(prefilter sq8 sq16 eq16)
    add_test(NAME test_entropy_${prefilter}_terminates
        COMMAND gric-cluster -no-prof -entropy -${prefilter}
                -outdir /tmp/ctest_entropy_${prefilter}_out 0.02
                "${CMAKE_SOURCE_DIR}/tests/test_entropy_spiral20.txt")
    set_tests_properties(test_entropy_${prefilter}_terminates PROPERTIES TIMEOUT 20)
endforeach()

add_test(NAME test_cluster_pred_miss
    COMMAND gric-cluster -no-prof -pred 0.05
            "${CMAKE_SOURCE_DIR}/tests/test_strat.txt" -outdir /tmp/ctest_pred_strat)
set_tests_properties(test_cluster_pred_miss PROPERTIES DEPENDS gric-cluster)

add_executable(test_pass2_reassign tests/test_pass2_reassign.c)
target_link_libraries(test_pass2_reassign m)
add_test(NAME test_pass2_reassign
    COMMAND test_pass2_reassign)
set_tests_properties(test_pass2_reassign PROPERTIES DEPENDS gric-cluster)

if (IMAGESTREAMIO_FOUND)
    add_executable(test_txt2stream tests/test_txt2stream.c)
    target_link_libraries(test_txt2stream m)
    add_test(NAME test_txt2stream
        COMMAND test_txt2stream)
    set_tests_properties(test_txt2stream PROPERTIES DEPENDS "gric-txt2stream;gric-cluster")
endif()

if (ENABLE_MILK AND MILK_FOUND)
    add_test(NAME test_milk_query_knn_e2e
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_milk_query_knn_e2e.sh ${CMAKE_BINARY_DIR}
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(test_milk_query_knn_e2e PROPERTIES
        RESOURCE_LOCK milk_fps
        DEPENDS "milk-fpsexec-gric-cluster;milk-fpsexec-gric-knn;milkgric;gric-cluster;gric-knn;gric-txt2stream")

    add_test(NAME test_milk_4dataset_e2e
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_milk_4dataset_e2e.sh ${CMAKE_BINARY_DIR}
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(test_milk_4dataset_e2e PROPERTIES
        RESOURCE_LOCK milk_fps
        DEPENDS "milk-fpsexec-gric-cluster;milk-fpsexec-gric-knn;milk-fpsexec-gric-reconstruct;milkgric;gric-cluster;gric-knn;gric-txt2stream")
endif()

option(ENABLE_REGRESSION_CHECK
       "Enable algorithmic regression check against reference baseline" OFF)
if (ENABLE_REGRESSION_CHECK)
    add_test(NAME test_regression_deterministic
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/regression_check.sh check
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/reference_ci.txt
                --bin ${CMAKE_BINARY_DIR})
    set_tests_properties(test_regression_deterministic PROPERTIES
        DEPENDS "gric-cluster;gric-knn;gric-mktxtseq"
        TIMEOUT 120)
endif()

add_executable(test_bin_ascii_roundtrip
    tests/test_bin_ascii_roundtrip.c
    src/shared/format/gric_bin_io.c
)
target_link_libraries(test_bin_ascii_roundtrip m)
add_test(NAME test_bin_ascii_roundtrip
    COMMAND test_bin_ascii_roundtrip)
set_tests_properties(test_bin_ascii_roundtrip PROPERTIES DEPENDS "gric-ascii2bin;gric-bin2ascii")

add_executable(test_bin_clustering_pipeline
    tests/test_bin_clustering_pipeline.c
    src/shared/format/gric_bin_io.c
)
target_link_libraries(test_bin_clustering_pipeline m)
add_test(NAME test_bin_clustering_pipeline
    COMMAND test_bin_clustering_pipeline)
set_tests_properties(test_bin_clustering_pipeline PROPERTIES DEPENDS "gric-cluster;gric-ascii2bin;gric-bin2ascii;gric-mktxtseq;gric-knn")

add_executable(test_dimdensity
    tests/test_dimdensity.c
    src/shared/format/gric_bin_io.c
)
target_link_libraries(test_dimdensity m)
add_test(NAME test_dimdensity
    COMMAND test_dimdensity)
set_tests_properties(test_dimdensity PROPERTIES DEPENDS "gric-cluster;gric-mktxtseq;gric-knn;gric-dimdensity")

add_executable(test_knn_cross_dataset
    tests/test_knn_cross_dataset.c
    src/shared/format/gric_bin_io.c
)
target_include_directories(test_knn_cross_dataset PRIVATE src/shared)
target_link_libraries(test_knn_cross_dataset m)
add_test(NAME test_knn_cross_dataset
    COMMAND test_knn_cross_dataset)
set_tests_properties(test_knn_cross_dataset PROPERTIES
    DEPENDS "gric-cluster;gric-mktxtseq;gric-knn")

add_executable(test_scalar_quant
    tests/test_scalar_quant.c
    src/shared/quant/scalar_quant.c
    src/shared/quant/scalar_quant_fastscan.c
    src/shared/quant/scalar_quant_filter.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_scalar_quant PRIVATE src/shared)
target_link_libraries(test_scalar_quant m)
add_test(NAME test_scalar_quant
    COMMAND test_scalar_quant)

add_executable(test_residual_quant
    tests/test_residual_quant.c
    src/shared/quant/residual_quant.c
    src/shared/quant/e8_lattice.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_residual_quant PRIVATE src/shared)
target_link_libraries(test_residual_quant m)
add_test(NAME test_residual_quant
    COMMAND test_residual_quant)

add_executable(test_product_quant
    tests/test_product_quant.c
    src/shared/quant/product_quant.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_product_quant PRIVATE src/shared)
target_link_libraries(test_product_quant m)
add_test(NAME test_product_quant
    COMMAND test_product_quant)

add_executable(test_rabit_quant
    tests/test_rabit_quant.c
    src/shared/quant/rabit_quant.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_rabit_quant PRIVATE src/shared)
target_link_libraries(test_rabit_quant m)
add_test(NAME test_rabit_quant
    COMMAND test_rabit_quant)

add_executable(test_e8_lattice
    tests/test_e8_lattice.c
    src/shared/quant/e8_lattice.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_e8_lattice PRIVATE src/shared)
target_link_libraries(test_e8_lattice m)
add_test(NAME test_e8_lattice
    COMMAND test_e8_lattice)

add_executable(test_rq8_e8
    tests/test_rq8_e8.c
    src/shared/quant/residual_quant.c
    src/shared/quant/e8_lattice.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_rq8_e8 PRIVATE src/shared)
target_link_libraries(test_rq8_e8 m)
add_test(NAME test_rq8_e8
    COMMAND test_rq8_e8)

add_executable(test_eq16_quant
    tests/test_eq16_quant.c
    src/shared/quant/eq16_quant.c
    src/shared/quant/eq16_dist.c
    src/shared/quant/eq16_filter.c
    src/shared/quant/scalar_quant.c
    src/shared/quant/scalar_quant_fastscan.c
    src/shared/quant/scalar_quant_filter.c
    src/shared/quant/e8_lattice.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_eq16_quant PRIVATE src/shared)
target_link_libraries(test_eq16_quant m)
add_test(NAME test_eq16_quant
    COMMAND test_eq16_quant)

add_executable(test_knn_rq8_sidecar_mismatch
    tests/test_knn_rq8_sidecar_mismatch.c
    src/gric-knn/cache/knn_cache.c
    src/gric-knn/cache/knn_cache_layout.c
    src/gric-knn/io/knn_reader.c
    src/shared/format/gric_bin_io.c
    src/shared/quant/scalar_quant.c
    src/shared/quant/scalar_quant_fastscan.c
    src/shared/quant/scalar_quant_filter.c
    src/shared/quant/residual_quant.c
    src/shared/quant/e8_lattice.c
    src/shared/quant/eq16_quant.c
    src/shared/quant/eq16_dist.c
    src/shared/quant/eq16_filter.c
    src/shared/quant/product_quant.c
    src/shared/quant/rabit_quant.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_knn_rq8_sidecar_mismatch PRIVATE src/gric-knn src/shared)
target_link_libraries(test_knn_rq8_sidecar_mismatch m)
if (CFITSIO_FOUND)
    target_link_libraries(test_knn_rq8_sidecar_mismatch ${CFITSIO_LIBRARIES})
    target_include_directories(test_knn_rq8_sidecar_mismatch PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
add_test(NAME test_knn_rq8_sidecar_mismatch
    COMMAND test_knn_rq8_sidecar_mismatch)

add_executable(test_knn_adaptive_rq8
    tests/test_knn_adaptive_rq8.c
    src/gric-knn/cache/knn_cache.c
    src/gric-knn/cache/knn_cache_layout.c
    src/gric-knn/io/knn_reader.c
    src/gric-knn/pruning/knn_pruning.c
    src/gric-knn/core/knn_heap.c
    src/gric-cluster/math/framedistance.c
    src/gric-cluster/math/framedistance_cutoff.c
    src/gric-cluster/math/framedistance_batch.c
    src/gric-cluster/math/framedistance_batch_float.c
    src/gric-cluster/math/framedistance_batch_double.c
    src/gric-cluster/math/cluster_gemm_dist.c
    src/shared/format/gric_bin_io.c
    src/shared/quant/scalar_quant.c
    src/shared/quant/scalar_quant_fastscan.c
    src/shared/quant/scalar_quant_filter.c
    src/shared/quant/residual_quant.c
    src/shared/quant/e8_lattice.c
    src/shared/quant/eq16_quant.c
    src/shared/quant/eq16_dist.c
    src/shared/quant/eq16_filter.c
    src/shared/quant/product_quant.c
    src/shared/quant/rabit_quant.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_knn_adaptive_rq8
    PRIVATE src/gric-knn src/gric-cluster/math src/shared)
target_link_libraries(test_knn_adaptive_rq8 m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_knn_adaptive_rq8 OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_knn_adaptive_rq8 ${CFITSIO_LIBRARIES})
    target_include_directories(test_knn_adaptive_rq8 PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
add_test(NAME test_knn_adaptive_rq8
    COMMAND test_knn_adaptive_rq8)

add_executable(test_gemm_dist
    tests/test_gemm_dist.c
    src/gric-cluster/math/cluster_gemm_dist.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_gemm_dist PRIVATE src/gric-cluster/math src/shared)
target_link_libraries(test_gemm_dist m)
if (USE_BLAS AND BLAS_FOUND)
    target_link_libraries(test_gemm_dist ${BLAS_LIBRARIES})
endif()
add_test(NAME test_gemm_dist
    COMMAND test_gemm_dist)

add_executable(test_framedist_cutoff
    tests/test_framedist_cutoff.c
    src/gric-cluster/math/framedistance.c
    src/gric-cluster/math/framedistance_cutoff.c
    src/gric-cluster/math/framedistance_batch.c
    src/gric-cluster/math/framedistance_batch_float.c
    src/gric-cluster/math/framedistance_batch_double.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_framedist_cutoff
    PRIVATE src/gric-cluster/math src/gric-cluster/core src/shared)
target_link_libraries(test_framedist_cutoff m)
add_test(NAME test_framedist_cutoff
    COMMAND test_framedist_cutoff)

add_executable(test_gric_probe
    tests/test_gric_probe.c
    src/gric-probe/probe_engine.c
    src/gric-probe/probe_report.c
    src/shared/sys/gric_profile.c
    src/engine/locate/cluster_locator.c
    src/shared/format/gric_bin_io.c
    src/shared/quant/scalar_quant.c
    src/shared/quant/scalar_quant_fastscan.c
    src/shared/quant/scalar_quant_filter.c
    src/shared/quant/residual_quant.c
    src/shared/quant/e8_lattice.c
    src/shared/quant/eq16_quant.c
    src/shared/quant/eq16_dist.c
    src/shared/quant/eq16_filter.c
    src/shared/cli/cli_colors.c
    src/shared/sys/gric_simd.c
)
target_include_directories(test_gric_probe PRIVATE src/gric-probe src/shared src)
target_link_libraries(test_gric_probe m)
if (OpenMP_FOUND)
    target_link_libraries(test_gric_probe OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_gric_probe ${CFITSIO_LIBRARIES})
    target_include_directories(test_gric_probe PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_gric_probe ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_gric_probe PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_gric_probe
    COMMAND test_gric_probe)
set_tests_properties(test_gric_probe PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_executable(test_mcp_protocol
    tests/test_mcp_protocol.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_protocol PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
)
target_link_libraries(test_mcp_protocol m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_protocol OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_protocol ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_protocol PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_protocol ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_protocol PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_protocol COMMAND test_mcp_protocol)
set_tests_properties(test_mcp_protocol PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_executable(test_stream_layout
    tests/test_stream_layout.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_stream_layout PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
)
target_link_libraries(test_stream_layout m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_stream_layout OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_stream_layout ${CFITSIO_LIBRARIES})
    target_include_directories(test_stream_layout PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_stream_layout ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_stream_layout PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_stream_layout COMMAND test_stream_layout)
set_tests_properties(test_stream_layout PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_executable(test_mcp_contract
    tests/test_mcp_contract.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_contract PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
)
target_link_libraries(test_mcp_contract m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_contract OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_contract ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_contract PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_contract ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_contract PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_contract COMMAND test_mcp_contract)
set_tests_properties(test_mcp_contract PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    DEPENDS test_spiral_clustering
)

add_executable(test_mcp_staleness
    tests/test_mcp_staleness.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_staleness PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_staleness m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_staleness OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_staleness ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_staleness PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_staleness ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_staleness PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_staleness COMMAND test_mcp_staleness)
set_tests_properties(test_mcp_staleness PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_executable(test_mcp_dev_build
    tests/test_mcp_dev_build.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_dev_build PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_dev_build m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_dev_build OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_dev_build ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_dev_build PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_dev_build ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_dev_build PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_dev_build COMMAND test_mcp_dev_build)
set_tests_properties(test_mcp_dev_build PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_executable(test_mcp_golden
    tests/test_mcp_golden.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_golden PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_golden m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_golden OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_golden ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_golden PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_golden ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_golden PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_golden COMMAND test_mcp_golden)
set_tests_properties(test_mcp_golden PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    DEPENDS "gric-cluster;gric-mktxtseq"
)

add_executable(test_mcp_bench
    tests/test_mcp_bench.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_bench PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_bench m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_bench OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_bench ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_bench PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_bench ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_bench PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_bench COMMAND test_mcp_bench)
set_tests_properties(test_mcp_bench PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    DEPENDS "gric-simd-bench;gric-cluster;gric-mktxtseq"
)

add_executable(test_mcp_jobs
    tests/test_mcp_jobs.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_jobs PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_jobs m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_jobs OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_jobs ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_jobs PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_jobs ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_jobs PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_jobs COMMAND test_mcp_jobs)
set_tests_properties(test_mcp_jobs PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    DEPENDS "gric-cluster;gric-mktxtseq;gric-knn"
)

add_executable(test_mcp_advisor
    tests/test_mcp_advisor.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_advisor PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_advisor m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_advisor OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_advisor ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_advisor PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_advisor ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_advisor PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_advisor COMMAND test_mcp_advisor)
set_tests_properties(test_mcp_advisor PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(test_mcp_linter
    tests/test_mcp_linter.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_linter PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_linter m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_linter OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_linter ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_linter PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_linter ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_linter PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_linter COMMAND test_mcp_linter)
set_tests_properties(test_mcp_linter PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(test_mcp_compare
    tests/test_mcp_compare.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_compare PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_compare m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_compare OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_compare ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_compare PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_compare ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_compare PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_compare COMMAND test_mcp_compare)
set_tests_properties(test_mcp_compare PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(test_mcp_knn_quality
    tests/test_mcp_knn_quality.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_knn_quality PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_knn_quality m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_knn_quality OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_knn_quality ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_knn_quality PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_knn_quality ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_knn_quality PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_knn_quality COMMAND test_mcp_knn_quality)
set_tests_properties(test_mcp_knn_quality PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(test_mcp_plot
    tests/test_mcp_plot.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_plot PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_plot m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_plot OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_plot ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_plot PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_plot ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_plot PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_plot COMMAND test_mcp_plot)
set_tests_properties(test_mcp_plot PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    DEPENDS gric-plot
)

add_executable(test_mcp_stream_window
    tests/test_mcp_stream_window.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_stream_window PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_stream_window m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_stream_window OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_stream_window ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_stream_window PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_stream_window ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_stream_window PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_stream_window COMMAND test_mcp_stream_window)
set_tests_properties(test_mcp_stream_window PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(test_mcp_layering
    tests/test_mcp_layering.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_layering PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_layering m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_layering OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_layering ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_layering PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_layering ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_layering PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_layering COMMAND test_mcp_layering)
set_tests_properties(test_mcp_layering PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(test_mcp_sanitize
    tests/test_mcp_sanitize.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_sanitize PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_sanitize m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_sanitize OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_sanitize ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_sanitize PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_sanitize ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_sanitize PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_sanitize COMMAND test_mcp_sanitize)
set_tests_properties(test_mcp_sanitize PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(test_mcp_prompts
    tests/test_mcp_prompts.c
    $<TARGET_OBJECTS:gric_mcp_core>
)
target_include_directories(test_mcp_prompts PRIVATE
    src/gric-mcp
    src/gric-mcp/tools
    src/gric-probe
    src/gric-cluster-analysis
    src/shared
    src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(test_mcp_prompts m)
if (OpenMP_C_FOUND)
    target_link_libraries(test_mcp_prompts OpenMP::OpenMP_C)
endif()
if (CFITSIO_FOUND)
    target_link_libraries(test_mcp_prompts ${CFITSIO_LIBRARIES})
    target_include_directories(test_mcp_prompts PRIVATE ${CFITSIO_INCLUDE_DIRS})
endif()
if (IMAGESTREAMIO_FOUND)
    target_link_libraries(test_mcp_prompts ${IMAGESTREAMIO_LIBRARIES})
    target_include_directories(test_mcp_prompts PRIVATE ${IMAGESTREAMIO_INCLUDE_DIRS})
endif()
add_test(NAME test_mcp_prompts COMMAND test_mcp_prompts)
set_tests_properties(test_mcp_prompts PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)


add_test(NAME test_doc_flag_drift
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/check_doc_flags.py"
            "${CMAKE_SOURCE_DIR}"
            "${CMAKE_SOURCE_DIR}/docs/help"
            "${CMAKE_SOURCE_DIR}/tests/mcp/doc_flags_allowlist.txt"
            "${CMAKE_SOURCE_DIR}/tools/gen_help_c.py"
)

add_test(NAME test_fps_param_docs
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/mcp/check_fps_param_docs.py"
            "$<TARGET_FILE:gric-mcp>"
            "${CMAKE_SOURCE_DIR}/docs/help/milk"
)

add_test(NAME test_mcp_suite_catalog
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/mcp/check_suite_catalog.py"
            "${CMAKE_SOURCE_DIR}/docs/suite/programs.json"
            "${CMAKE_CURRENT_BINARY_DIR}/installed_programs.txt"
)

add_test(NAME test_mcp_tools_snapshot
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/mcp/check_snapshot.py"
    "$<TARGET_FILE:gric-mcp>"
    "${CMAKE_SOURCE_DIR}/tests/mcp/tools_snapshot.json")

add_custom_target(mcp-snapshot
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/mcp/check_snapshot.py"
    "$<TARGET_FILE:gric-mcp>"
    "${CMAKE_SOURCE_DIR}/tests/mcp/tools_snapshot.json"
    --update
    DEPENDS gric-mcp)

add_executable(test_cli_opt tests/test_cli_opt.c)
target_link_libraries(test_cli_opt PRIVATE gric_ui m)
add_test(NAME test_cli_opt COMMAND test_cli_opt)

if (ENABLE_CUDA)
    add_executable(test_cluster_cuda tests/test_cluster_cuda.c)
    target_link_libraries(test_cluster_cuda m)
    add_test(NAME test_cluster_cuda COMMAND test_cluster_cuda)
    set_tests_properties(test_cluster_cuda PROPERTIES DEPENDS gric-cluster)

    add_executable(test_knn_cuda tests/test_knn_cuda.c)
    target_link_libraries(test_knn_cuda m)
    add_test(NAME test_knn_cuda COMMAND test_knn_cuda)
    set_tests_properties(test_knn_cuda PROPERTIES DEPENDS "gric-cluster;gric-knn")

    add_executable(test_knn_cuda_ivf tests/test_knn_cuda_ivf.c)
    target_link_libraries(test_knn_cuda_ivf m)
    add_test(NAME test_knn_cuda_ivf COMMAND test_knn_cuda_ivf)
    set_tests_properties(test_knn_cuda_ivf PROPERTIES DEPENDS "gric-cluster;gric-knn")

    # GPU k-NN without the cached dataset: the IVF engine must decline (it used to build an
    # index of zero vectors and crash) and the brute-force engine must produce the results.
    add_test(NAME test_knn_cuda_no_cache
        COMMAND gric-knn /tmp/ctest_spiral.txt /tmp/ctest_spiral_out -k 10 -dtmin 5
                -gpu -no-cache -o /tmp/ctest_knn_cuda_no_cache.txt)
    set_tests_properties(test_knn_cuda_no_cache PROPERTIES DEPENDS test_spiral_clustering)

    add_executable(test_cluster_cuda_pass1
        tests/test_cluster_cuda_pass1.c
        src/gpu/cuda_anchor_store.cu
        src/gpu/cuda_common.cu
    )
    target_include_directories(test_cluster_cuda_pass1 PRIVATE src src/gpu)
    target_link_libraries(test_cluster_cuda_pass1
        CUDA::cudart
        CUDA::cublas
        m
    )
    add_test(NAME test_cluster_cuda_pass1 COMMAND test_cluster_cuda_pass1)
    set_tests_properties(test_cluster_cuda_pass1 PROPERTIES DEPENDS gric-cluster)
endif()

# Target to regenerate benchmark figures and documentation pages
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_custom_target(benchmark-docs
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/gen_benchmark_docs.py"
    DEPENDS gric-cluster gric-mktxtseq gric-plot gric-gen-balls
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Generating benchmark figures with gric-plot and updating MkDocs benchmark pages"
)

# Target to build and deploy WebAssembly module to site/ and docs/
add_custom_target(wasm
    COMMAND make -f "${CMAKE_SOURCE_DIR}/Makefile.wasm"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Compiling WebAssembly module and deploying to site/ and docs/"
)
