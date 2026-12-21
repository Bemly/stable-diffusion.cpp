set(TARGET sd-cli)

add_executable(${TARGET}
    ../common/common.cpp
    ../common/generation_metadata.cpp
    ../common/log.cpp
    ../common/media_io.cpp
    ../common/media_metadata.cpp
    image_metadata.cpp
    main.cpp
)
if(APPLE)
    sd_set_macos_rpaths(${TARGET})
endif()
target_include_directories(${TARGET} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${PROJECT_SOURCE_DIR}/src"
)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE stable-diffusion zip ${CMAKE_THREAD_LIBS_INIT})
sd_add_download(${TARGET})
target_compile_features(${TARGET} PUBLIC c_std_11 cxx_std_17)
