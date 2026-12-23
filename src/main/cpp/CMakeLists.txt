cmake_minimum_required(VERSION 3.22)
project(litert_ops LANGUAGES CXX)

add_library(litert_ops SHARED Q4Decoder.cpp FloatModel.cpp)
target_compile_features(litert_ops PRIVATE cxx_std_20)
target_compile_options(litert_ops PRIVATE -O3 -ffast-math -Wall -Wextra -fvisibility=hidden)
target_link_options(litert_ops PRIVATE -Wl,-z,max-page-size=16384)
target_link_directories(litert_ops PRIVATE "${LITERT_DIR}/jni/${ANDROID_ABI}")
target_link_libraries(litert_ops PRIVATE LiteRt)