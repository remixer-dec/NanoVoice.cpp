cmake_minimum_required(VERSION 3.16)

project(inflect-nano-tts LANGUAGES C CXX)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
option(LOW_MEMORY_DEVICE "Enable compile-time low-memory defaults for edge devices" OFF)
option(INFLECT_PROFILE_ACOUSTIC_OPS
       "Enable profiling-only acoustic operator instrumentation"
       OFF)
option(INFLECT_V2_ESPEAK_FALLBACK
       "Enable CPU-only eSpeak-ng fallback for V2 words missing from IVL2"
       OFF)

string(TOLOWER "${CMAKE_SYSTEM_NAME}" TARGET_OS)
if(TARGET_OS STREQUAL "darwin")
    set(TARGET_OS "macos")
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" TARGET_ARCH)
if(TARGET_ARCH STREQUAL "amd64")
    set(TARGET_ARCH "x86_64")
elseif(TARGET_ARCH STREQUAL "aarch64")
    set(TARGET_ARCH "arm64")
endif()

set(TARGET_TRIPLE "${TARGET_OS}-${TARGET_ARCH}")

if(LOW_MEMORY_DEVICE)
    add_compile_definitions(LOW_MEMORY_DEVICE)
endif()

add_subdirectory(ggml)

set(TTS_SOURCES
    src/atom_cli.cpp
    src/atom_model.cpp
    src/atom_synthesizer.cpp
    src/atom_frontend.cpp
    src/atom_dsp.cpp
    src/atom_dsp_fast.cpp
    src/atom_dsp_kernels.c
    src/chotu_model.cpp
    src/chotu_synthesizer.cpp
    src/chotu_cli.cpp
    src/synthesizer.cpp
    src/griffin_lim_vocoder.cpp
    src/model_loader.cpp
    src/acoustic_model.cpp
    src/vocoder_model.cpp
    src/text_frontend.cpp
    src/sano_frontend.cpp
    src/ruleset_lexicon.cpp
    src/sano_model.cpp
    src/sano_dsp.cpp
    src/model_discovery.cpp
    src/sano_piper_decoder.cpp
    src/sano_conv.cpp
    src/v2_symbols.cpp
    src/v2_frontend.cpp
    src/v2_model.cpp
)
add_executable(nanovoice src/main.cpp ${TTS_SOURCES})

target_include_directories(nanovoice PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
)

target_link_libraries(nanovoice PRIVATE ggml)

set_target_properties(nanovoice PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${TARGET_TRIPLE}"
)
foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(nanovoice PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_${config} "${CMAKE_BINARY_DIR}/${TARGET_TRIPLE}"
    )
endforeach()

if(INFLECT_V2_ESPEAK_FALLBACK)
    target_compile_definitions(nanovoice PRIVATE INFLECT_V2_ESPEAK_FALLBACK)
endif()

if(INFLECT_PROFILE_ACOUSTIC_OPS)
    target_compile_definitions(
        nanovoice PRIVATE INFLECT_PROFILE_ACOUSTIC_OPS=1)
endif()

if(BUILD_TESTING)
    add_executable(test-atom-kernels tests/test_atom_kernels.cpp src/atom_dsp_kernels.c)
    target_include_directories(test-atom-kernels PRIVATE src)
    add_test(NAME atom-kernels COMMAND test-atom-kernels)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME atom-tools COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_atom_tools.py --binary $<TARGET_FILE:nanovoice>)
    endif()
    add_executable(test-sano-pipeline tests/test_sano_pipeline.cpp ${TTS_SOURCES})
    target_include_directories(test-sano-pipeline PRIVATE src ggml/include)
    target_compile_definitions(test-sano-pipeline PRIVATE LOW_MEMORY_DEVICE)
    target_link_libraries(test-sano-pipeline PRIVATE ggml)
    add_test(NAME sano-pipeline COMMAND test-sano-pipeline)
    add_executable(test-sano-dsp-golden tests/test_sano_dsp_golden.cpp ${TTS_SOURCES})
    target_include_directories(test-sano-dsp-golden PRIVATE src ggml/include)
    target_compile_definitions(test-sano-dsp-golden PRIVATE LOW_MEMORY_DEVICE) # the device conv paths
    target_link_libraries(test-sano-dsp-golden PRIVATE ggml)
    foreach(voice ru-irina-nano en-hfc-26k es-davefx-nano)
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/golden/sano-${voice} AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/models/sano-${voice}.gguf)
            add_test(NAME sano-dsp-golden-${voice} COMMAND test-sano-dsp-golden
                ${CMAKE_CURRENT_SOURCE_DIR}/models/sano-${voice}.gguf ${CMAKE_CURRENT_SOURCE_DIR}/golden/sano-${voice})
        endif()
    endforeach()
    add_executable(test-matrix-row tests/test_matrix_row.cpp ${TTS_SOURCES})
    target_include_directories(test-matrix-row PRIVATE src ggml/include)
    target_link_libraries(test-matrix-row PRIVATE ggml)
    add_test(NAME matrix-row COMMAND test-matrix-row)
    add_executable(test-chotu-golden tests/test_chotu_golden.cpp ${TTS_SOURCES})
    target_include_directories(test-chotu-golden PRIVATE src ggml/include)
    target_link_libraries(test-chotu-golden PRIVATE ggml)
    # Input statistics for tools/quantize_{chotu,atom,sano}.py --stats.
    add_executable(quant-calibrate tools/quant_calibrate.cpp ${TTS_SOURCES})
    target_include_directories(quant-calibrate PRIVATE src ggml/include)
    target_link_libraries(quant-calibrate PRIVATE ggml)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/golden/chotu-v0.3 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/models/chotu-v0.3-f32.gguf)
        add_test(NAME chotu-golden COMMAND test-chotu-golden
            ${CMAKE_CURRENT_SOURCE_DIR}/models/chotu-v0.3-f32.gguf ${CMAKE_CURRENT_SOURCE_DIR}/golden/chotu-v0.3)
    endif()
    add_executable(test-v2-frontend
        tests/test_v2_frontend.cpp
        src/v2_frontend.cpp
        src/v2_symbols.cpp
    )
    target_include_directories(test-v2-frontend PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(NAME v2-frontend COMMAND test-v2-frontend)

    add_executable(test-vocoder-quant-math
        tests/test_vocoder_quant_math.cpp
    )
    target_include_directories(test-vocoder-quant-math PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(
        NAME vocoder-quant-math
        COMMAND test-vocoder-quant-math
    )

    add_executable(test-vocoder-rounding-exhaustive
        tests/test_vocoder_rounding_exhaustive.cpp
    )
    target_include_directories(
        test-vocoder-rounding-exhaustive PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(
        NAME vocoder-rounding-exhaustive
        COMMAND test-vocoder-rounding-exhaustive
    )

    add_executable(test-sano-frontend
        tests/test_sano_frontend.cpp
        src/sano_frontend.cpp
        src/ruleset_lexicon.cpp
        src/v2_frontend.cpp
        src/v2_symbols.cpp
    )
    target_include_directories(test-sano-frontend PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(NAME sano-frontend COMMAND test-sano-frontend)

    # test-ruleset-lexicon SOURCE RULESET: every word of an SNL2/ALX2 lexicon.
    add_executable(test-ruleset-lexicon
        tests/test_ruleset_lexicon.cpp
        src/atom_frontend.cpp
        src/sano_frontend.cpp
        src/ruleset_lexicon.cpp
        src/v2_frontend.cpp
        src/v2_symbols.cpp
    )
    target_include_directories(test-ruleset-lexicon PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    add_executable(test-sano-rounding
        tests/test_sano_rounding.cpp
    )
    target_include_directories(test-sano-rounding PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(NAME sano-rounding COMMAND test-sano-rounding)
endif()
