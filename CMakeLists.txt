cmake_minimum_required(VERSION 3.24)
project(mini3dgs LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# 実行するGPUに合わせて自動選択 (CMake 3.24+)。固定したい場合: -DCMAKE_CUDA_ARCHITECTURES=86 等
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_executable(mini3dgs_train
  src/main.cpp
  src/rasterizer.cu
)
target_include_directories(mini3dgs_train PRIVATE src)
target_compile_options(mini3dgs_train PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)
# MSVC(日本語Windows等)は既定でソースをCP932として読むため、UTF-8を明示する。
# ソースにはBOMも付与済みだが、二重の保険としてフラグも渡す。
if(MSVC)
  target_compile_options(mini3dgs_train PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
  )
endif()

# 勾配検証テスト (CUDA不要、CPUのみ)
add_executable(test_gradients tests/test_gradients.cpp)
target_include_directories(test_gradients PRIVATE src)

# CPU参照実装によるエンドツーエンド学習収束テスト (CUDA不要)
add_executable(test_train_cpu tests/test_train_cpu.cpp)
target_include_directories(test_train_cpu PRIVATE src)
target_compile_options(test_train_cpu PRIVATE -O2)
