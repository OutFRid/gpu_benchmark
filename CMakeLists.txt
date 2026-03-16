cmake_minimum_required(VERSION 3.10)
project(rocm_cuda_matrix_perf)

# 设置C++标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找CUDA
find_package(CUDA REQUIRED)

# 查找HIP
find_package(HIP QUIET)

# 添加Python支持
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# 设置输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# 通用工具库
add_library(matrix_utils SHARED
    src/common/matrix_utils.cpp
)

# CUDA部分
if(CUDA_FOUND)
    # CUDA库
    add_library(cuda_matrix SHARED
        src/cuda/matrix_mul.cu
        src/cuda/cuda_wrapper.cpp
    )
    target_include_directories(cuda_matrix PRIVATE ${CUDA_INCLUDE_DIRS})
    target_link_libraries(cuda_matrix ${CUDA_LIBRARIES} matrix_utils)
    set_target_properties(cuda_matrix PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
endif()

# HIP部分
if(HIP_FOUND)
    # 设置HIP编译器
    set(CMAKE_CXX_COMPILER ${HIP_HIPCC_EXECUTABLE})
    
    # HIP库
    add_library(hip_matrix SHARED
        src/hip/matrix_mul.hip.cpp
        src/hip/hip_wrapper.cpp
    )
    target_include_directories(hip_matrix PRIVATE ${HIP_INCLUDE_DIRS})
    target_link_libraries(hip_matrix ${HIP_LIBRARIES} matrix_utils)
    set_target_properties(hip_matrix PROPERTIES
        COMPILE_FLAGS "-DHIP_PLATFORM=nvidia"  # 强制使用NVIDIA后端
    )
endif()

# Python模块
python3_add_library(matrix_perf MODULE
    src/python/matrix_perf_module.cpp
)
target_link_libraries(matrix_perf PRIVATE matrix_utils)

# 安装目标
install(TARGETS matrix_utils cuda_matrix hip_matrix matrix_perf
    DESTINATION lib
)

# 测试可执行文件
add_executable(test_matrix_perf tests/test_matrix_perf.cpp)
target_link_libraries(test_matrix_perf matrix_utils)

# 启用测试
enable_testing()
add_test(NAME test_matrix_multiplication
    COMMAND test_matrix_perf
)