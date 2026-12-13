OPTION(USE_MPI "Enable MPI-based parallel learning" OFF)
OPTION(USE_OPENMP "Enable OpenMP" ON)
OPTION(USE_GPU "Enable GPU-accelerated training" OFF)
OPTION(USE_SWIG "Enable SWIG to generate Java API" OFF)
OPTION(USE_HDFS "Enable HDFS support (EXPERIMENTAL)" OFF)
OPTION(USE_TIMETAG "Set to ON to output time costs" OFF)
OPTION(USE_PHASE_TIMERS "Record the wall-clock times of the phases of GPBoost computations, see include/GPBoost/phase_timer.h" OFF)
OPTION(USE_CUDA "Enable CUDA-accelerated training (EXPERIMENTAL)" OFF)
option(USE_CUDA_GP "Enable CUDA-accelerated training for Gaussian Process parts" OFF)
option(USE_CUDSS "Sparse Cholesky factorizations on the GPU with NVIDIA cuDSS, which is installed separately (requires USE_CUDA_GP)" OFF)
OPTION(USE_DEBUG "Set to ON for Debug mode" OFF)
OPTION(BUILD_STATIC_LIB "Build static library" OFF)
OPTION(USE_EXTERNAL_BLAS_FOR_CHOLMOD "Link an external BLAS/LAPACK for the bundled CHOLMOD instead of the built-in Eigen kernels" OFF)
OPTION(__BUILD_FOR_R "Set to ON if building lib_gpboost for use with the R package" OFF)
OPTION(__INTEGRATE_OPENCL "Set to ON if building LightGBM with the OpenCL ICD Loader and its dependencies included" OFF)

if(APPLE)
  OPTION(APPLE_OUTPUT_DYLIB "Output dylib shared library" OFF)
  ADD_DEFINITIONS(-mmacosx-version-min=10.10)
endif(APPLE)

if(__INTEGRATE_OPENCL)
  cmake_minimum_required(VERSION 3.11)
elseif(USE_GPU OR APPLE)
  cmake_minimum_required(VERSION 3.10...4.4)
elseif(USE_CUDA)
  cmake_minimum_required(VERSION 3.16)
else()
  cmake_minimum_required(VERSION 3.10...4.4)
endif()

if(USE_CUDA)
  PROJECT(gpboost LANGUAGES C CXX CUDA)
else()
  PROJECT(gpboost LANGUAGES C CXX)
endif()

if(__INTEGRATE_OPENCL)
  set(__INTEGRATE_OPENCL ON CACHE BOOL "" FORCE)
  set(USE_GPU OFF CACHE BOOL "" FORCE)
  message(STATUS "Building library with integrated OpenCL components")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "4.8.2")
    message(FATAL_ERROR "Insufficient gcc version")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "3.8")
    message(FATAL_ERROR "Insufficient Clang version")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "8.1.0")
    message(FATAL_ERROR "Insufficient AppleClang version")
  endif()
  cmake_minimum_required(VERSION 3.16)
elseif(MSVC)
  if(MSVC_VERSION LESS 1900)
    message(FATAL_ERROR "The compiler ${CMAKE_CXX_COMPILER} doesn't support required C++11 features. Please use a newer MSVC.")
  endif()
  if (MSVC_VERSION GREATER_EQUAL "1900")
    include(CheckCXXCompilerFlag)
    CHECK_CXX_COMPILER_FLAG("/std:c++17" _cpp_17_flag_supported)
    if (NOT _cpp_17_flag_supported)
        message(FATAL_ERROR "The compiler ${CMAKE_CXX_COMPILER} doesn't support required C++17 features. Please use a newer MSVC.")
    endif()
endif()
  cmake_minimum_required(VERSION 3.10...4.4)
endif()

if(USE_SWIG)
  find_package(SWIG REQUIRED)
  find_package(Java REQUIRED)
  find_package(JNI REQUIRED)
  include(UseJava)
  include(UseSWIG)
  set(SWIG_CXX_EXTENSION "cxx")
  set(SWIG_EXTRA_LIBRARIES "")
  set(SWIG_JAVA_EXTRA_FILE_EXTENSIONS ".java" "JNI.java")
  set(SWIG_MODULE_JAVA_LANGUAGE "JAVA")
  set(SWIG_MODULE_JAVA_SWIG_LANGUAGE_FLAG "java")
  set(CMAKE_SWIG_OUTDIR "${CMAKE_CURRENT_BINARY_DIR}/java")
  include_directories(Java_INCLUDE_DIRS)
  include_directories(JNI_INCLUDE_DIRS)
  include_directories($ENV{JAVA_HOME}/include)
  if(WIN32)
      FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/com/microsoft/ml/gpboost/windows/x86_64")
      include_directories($ENV{JAVA_HOME}/include/win32)
  elseif(APPLE)
      FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/com/microsoft/ml/gpboost/osx/x86_64")
      include_directories($ENV{JAVA_HOME}/include/darwin)
  else()
      FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/com/microsoft/ml/gpboost/linux/x86_64")
      include_directories($ENV{JAVA_HOME}/include/linux)
  endif()
endif(USE_SWIG)

SET(CSparse_HEADER_DIR "${PROJECT_SOURCE_DIR}/external_libs/CSparse/Include")
include_directories(${CSparse_HEADER_DIR})

# CHOLMOD and the parts of SuiteSparse it needs are bundled, so that no
# separately installed CHOLMOD has to be found or linked
SET(SUITESPARSE_DIR "${PROJECT_SOURCE_DIR}/external_libs/SuiteSparse")
include_directories(
    "${SUITESPARSE_DIR}/SuiteSparse_config"
    "${SUITESPARSE_DIR}/AMD/Include"
    "${SUITESPARSE_DIR}/COLAMD/Include"
    "${SUITESPARSE_DIR}/CHOLMOD/Include"
)
# CHOLMOD's Partition module needs METIS and its CAMD interface needs CAMD,
# neither of which is bundled; MatrixOps and Modify are not used by GPBoost.
# NPRINT keeps CHOLMOD from writing to stdout, which CRAN does not allow.
ADD_DEFINITIONS(-DNPARTITION -DNCAMD -DNMATRIXOPS -DNMODIFY -DNPRINT)
if(USE_EXTERNAL_BLAS_FOR_CHOLMOD)
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    message(STATUS "CHOLMOD BLAS: ${BLAS_LIBRARIES}")
else()
    # route CHOLMOD's BLAS/LAPACK calls to the Eigen kernels in
    # external_libs/SuiteSparse/EigenBLAS
    ADD_DEFINITIONS(-DGPB_SUITESPARSE_INTERNAL_BLAS)
endif()

SET(EIGEN_DIR "${PROJECT_SOURCE_DIR}/external_libs/eigen")
include_directories(${EIGEN_DIR})

SET(OPTIMLIB_DIR "${PROJECT_SOURCE_DIR}/external_libs/OptimLib")
include_directories(${OPTIMLIB_DIR})

SET(LBFGSPP_DIR "${PROJECT_SOURCE_DIR}/external_libs/LBFGSpp/include")
include_directories(${LBFGSPP_DIR})

# See https://gitlab.com/libeigen/eigen/-/blob/master/COPYING.README
ADD_DEFINITIONS(-DEIGEN_MPL2_ONLY)
# To avoid problems with finding Eigen. See, e.g., https://github.com/opencv/opencv/issues/14868
ADD_DEFINITIONS(-DENABLE_PRECOMPILED_HEADERS=OFF)

if(__BUILD_FOR_R)
    list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules")
    find_package(LibR REQUIRED)
    message(STATUS "LIBR_EXECUTABLE: ${LIBR_EXECUTABLE}")
    message(STATUS "LIBR_INCLUDE_DIRS: ${LIBR_INCLUDE_DIRS}")
    message(STATUS "LIBR_CORE_LIBRARY: ${LIBR_CORE_LIBRARY}")
    include_directories(${LIBR_INCLUDE_DIRS})
    ADD_DEFINITIONS(-DLGB_R_BUILD)
endif(__BUILD_FOR_R)

if(USE_TIMETAG)
    ADD_DEFINITIONS(-DTIMETAG)
endif(USE_TIMETAG)

if(USE_PHASE_TIMERS)
    ADD_DEFINITIONS(-DGPBOOST_PHASE_TIMERS)
endif(USE_PHASE_TIMERS)

if(USE_DEBUG)
    ADD_DEFINITIONS(-DDEBUG)
endif(USE_DEBUG)

if(USE_MPI)
    find_package(MPI REQUIRED)
    ADD_DEFINITIONS(-DUSE_MPI)
    MESSAGE(STATUS "MPI libraries: " ${MPI_LIBRARIES})
    MESSAGE(STATUS "MPI C++ libraries: " ${MPI_CXX_LIBRARIES})
else()
    ADD_DEFINITIONS(-DUSE_SOCKET)
endif(USE_MPI)

if(USE_CUDA)
    SET(USE_OPENMP ON CACHE BOOL "CUDA requires OpenMP" FORCE)
endif(USE_CUDA)

if(USE_CUDA_GP)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    enable_language(CUDA)
    set(USE_OPENMP ON CACHE BOOL "CUDA requires OpenMP" FORCE)
endif(USE_CUDA_GP)

if(USE_OPENMP)
    # First use CMake's compiler-aware detection. In particular, this selects
    # -fopenmp / libgomp when compiling with GCC on macOS.
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(APPLE AND NOT OpenMP_CXX_FOUND)
        # libomp 15.0+ from brew is keg-only, so have to search in other locations.
        # See https://github.com/Homebrew/homebrew-core/issues/112107#issuecomment-1278042927.
        find_program(HOMEBREW_EXECUTABLE brew)
        if(HOMEBREW_EXECUTABLE)
            execute_process(COMMAND ${HOMEBREW_EXECUTABLE} --prefix libomp
                            RESULT_VARIABLE HOMEBREW_LIBOMP_RESULT
                            OUTPUT_VARIABLE HOMEBREW_LIBOMP_PREFIX
                            OUTPUT_STRIP_TRAILING_WHITESPACE)
        endif()
        if(HOMEBREW_EXECUTABLE AND HOMEBREW_LIBOMP_RESULT EQUAL 0)
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${HOMEBREW_LIBOMP_PREFIX}/include")
            set(OpenMP_CXX_LIB_NAMES omp)
            set(OpenMP_omp_LIBRARY ${HOMEBREW_LIBOMP_PREFIX}/lib/libomp.dylib)
            find_package(OpenMP QUIET COMPONENTS CXX)
        endif()
    endif()
    if(NOT OpenMP_CXX_FOUND)
        if(USE_CUDA OR USE_CUDA_GP)
            if(APPLE)
                message(FATAL_ERROR
                    "OpenMP is required for CUDA builds but was not found. "
                    "Install it with 'brew install libomp' and configure GPBoost again.")
            else()
                message(FATAL_ERROR "OpenMP is required for CUDA builds but was not found.")
            endif()
        else()
            if(APPLE)
                message(WARNING
                    "OpenMP was not found. To enable multi-threading, install it with "
                    "'brew install libomp' and configure GPBoost again. GPBoost will now "
                    "be built without OpenMP and run single-threaded.")
            else()
                message(WARNING
                    "OpenMP was not found. GPBoost will be built without OpenMP and run single-threaded.")
            endif()
            set(USE_OPENMP OFF CACHE BOOL "Enable OpenMP" FORCE)
        endif()
    endif()
    # On macOS, when building the R package, force the OpenMP target to use R's OWN libomp so that
    # gpboost shares a single OpenMP runtime with R and its dependencies (e.g. data.table, which
    # also uses OpenMP). CMake's detection above may otherwise select a different libomp (e.g.
    # Homebrew's). Loading two different libomp copies into one process aborts at load with
    # "OMP: Error #15: multiple copies of the OpenMP runtime" and can segfault. The Homebrew
    # headers/flags (Apple Clang ships no omp.h) are kept; only the linked library is swapped.
    if(__BUILD_FOR_R AND APPLE AND TARGET OpenMP::OpenMP_CXX AND EXISTS "${CMAKE_R_HOME}/lib/libomp.dylib")
        set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES "${CMAKE_R_HOME}/lib/libomp.dylib")
        message(STATUS "Building for R: linking R's own libomp at ${CMAKE_R_HOME}/lib/libomp.dylib (single OpenMP runtime)")
    endif()
endif(USE_OPENMP)

if(USE_GPU)
    SET(BOOST_COMPUTE_HEADER_DIR ${PROJECT_SOURCE_DIR}/external_libs/compute/include)
    include_directories(${BOOST_COMPUTE_HEADER_DIR})
    find_package(OpenCL REQUIRED)
    include_directories(${OpenCL_INCLUDE_DIRS})
    MESSAGE(STATUS "OpenCL include directory: " ${OpenCL_INCLUDE_DIRS})
    if (WIN32)
        set(Boost_USE_STATIC_LIBS ON)
    endif()
    find_package(Boost 1.56.0 COMPONENTS filesystem system REQUIRED)
    if (WIN32)
        # disable autolinking in boost
        add_definitions(-DBOOST_ALL_NO_LIB)
    endif()
    include_directories(${Boost_INCLUDE_DIRS})
    ADD_DEFINITIONS(-DUSE_GPU)
endif(USE_GPU)

if(__INTEGRATE_OPENCL)
    if(WIN32)
        include(CMakeIntegratedOpenCL.cmake)
        ADD_DEFINITIONS(-DUSE_GPU)
    else()
        message(FATAL_ERROR "Integrated OpenCL build is available only for Windows")
    endif(WIN32)
endif(__INTEGRATE_OPENCL)

if(USE_CUDA)
    find_package(CUDA REQUIRED)
    include_directories(${CUDA_INCLUDE_DIRS})
    LIST(APPEND CMAKE_CUDA_FLAGS -Xcompiler=${OpenMP_CXX_FLAGS} -Xcompiler=-fPIC -Xcompiler=-Wall)
    CUDA_SELECT_NVCC_ARCH_FLAGS(CUDA_ARCH_FLAGS 6.0 6.1 6.2 7.0 7.5+PTX)

    LIST(APPEND CMAKE_CUDA_FLAGS ${CUDA_ARCH_FLAGS})
    if(USE_DEBUG)
      SET(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g")
    else()
      SET(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo")
    endif()
    string(REPLACE ";" " " CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
    message(STATUS "CMAKE_CUDA_FLAGS: ${CMAKE_CUDA_FLAGS}")

    ADD_DEFINITIONS(-DUSE_CUDA)
    if (NOT DEFINED CMAKE_CUDA_STANDARD)
      set(CMAKE_CUDA_STANDARD 11)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    endif()

    set(BASE_DEFINES
     -DPOWER_FEATURE_WORKGROUPS=12
     -DUSE_CONSTANT_BUF=0
    )
    set(ALLFEATS_DEFINES
     ${BASE_DEFINES}
     -DENABLE_ALL_FEATURES
    )
    set(FULLDATA_DEFINES
     ${ALLFEATS_DEFINES}
     -DIGNORE_INDICES
    )

    message(STATUS "ALLFEATS_DEFINES: ${ALLFEATS_DEFINES}")
    message(STATUS "FULLDATA_DEFINES: ${FULLDATA_DEFINES}")

    function(add_histogram hsize hname hadd hconst hdir)
      add_library(histo${hsize}${hname} OBJECT src/LightGBM/treelearner/kernels/histogram${hsize}.cu)
      set_target_properties(histo${hsize}${hname} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
      if(hadd)
        list(APPEND histograms histo${hsize}${hname})
        set(histograms ${histograms} PARENT_SCOPE)
      endif()
      target_compile_definitions(
        histo${hsize}${hname} PRIVATE
        -DCONST_HESSIAN=${hconst}
        ${hdir}
      )
    endfunction()

    foreach (hsize _16_64_256)
      add_histogram("${hsize}" "_sp_const" "True" "1" "${BASE_DEFINES}")
      add_histogram("${hsize}" "_sp" "True" "0" "${BASE_DEFINES}")
      add_histogram("${hsize}" "-allfeats_sp_const" "False" "1" "${ALLFEATS_DEFINES}")
      add_histogram("${hsize}" "-allfeats_sp" "False" "0" "${ALLFEATS_DEFINES}")
      add_histogram("${hsize}" "-fulldata_sp_const" "True" "1" "${FULLDATA_DEFINES}")
      add_histogram("${hsize}" "-fulldata_sp" "True" "0" "${FULLDATA_DEFINES}")
    endforeach()
endif(USE_CUDA)

if(USE_CUDA_GP)
    # the stream-ordered memory pools need CUDA 11.2 and cusparseSpSM CUDA 11.3.1, and cusparseSpSM has known errors with
    # row-major matrices in CUDA 11
    find_package(CUDAToolkit 12.0 REQUIRED)
    #find_library(CUBLAS_LIBRARY cublas HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib64)
    #find_library(CUSOLVER_LIBRARY cusolver HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib64)
    #include_directories(${CUDAToolkit_INCLUDE_DIRS})
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=${OpenMP_CXX_FLAGS} -Xcompiler=-fPIC -Xcompiler=-Wall")

    # reference for mapping of CUDA toolkit component versions to supported architectures ("compute capabilities"):
    # https://en.wikipedia.org/wiki/CUDA#GPUs_supported
    set(CUDA_ARCHS "75" "80" "86" "87" "89" "90")
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND CUDA_ARCHS "100")
        list(APPEND CUDA_ARCHS "120")
    endif()
    # Generate PTX for the most recent architecture for forwards compatibility
    list(POP_BACK CUDA_ARCHS CUDA_LAST_SUPPORTED_ARCH)
    list(TRANSFORM CUDA_ARCHS APPEND "-real")
    list(APPEND CUDA_ARCHS "${CUDA_LAST_SUPPORTED_ARCH}-real" "${CUDA_LAST_SUPPORTED_ARCH}-virtual")
    message(STATUS "CUDA_ARCHITECTURES: ${CUDA_ARCHS}")
    if(USE_DEBUG)
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g")
    else()
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo")
    endif()
    # The CPU and the GPU calculate squared distances and the terms of the Gneiting covariance function without fused
    # multiply-adds, so that they find the same neighbors. GCC contracts multiplications and additions to fused
    # multiply-adds by default where the CPU has them (e.g., aarch64 or x86-64 with -march=native)
    if(NOT MSVC)
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffp-contract=off")
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-ffp-contract=off")
    endif()
    message(STATUS "CMAKE_CUDA_FLAGS: ${CMAKE_CUDA_FLAGS}")

    add_definitions(-DUSE_CUDA_GP)

    # the CUDA sources include the GPBoost headers, which need C++17 like the host code; this also raises the
    # C++11 that USE_CUDA sets for its own CUDA sources
    if(NOT DEFINED CMAKE_CUDA_STANDARD OR CMAKE_CUDA_STANDARD LESS 17)
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    endif()
endif(USE_CUDA_GP)

if(USE_CUDSS)
    if(NOT USE_CUDA_GP)
      message(FATAL_ERROR "USE_CUDSS requires USE_CUDA_GP")
    endif()
    # cuDSS is not part of the CUDA toolkit; e.g., NVIDIA's archive or the pip package nvidia-cudss-cu12 (cu13 for CUDA 13),
    # whose directory nvidia/cu12 has only the versioned library libcudss.so.1
    set(CUDSS_ROOT "$ENV{CUDSS_ROOT}" CACHE PATH "cuDSS installation, a directory with include/cudss.h and lib/libcudss.so or lib/libcudss.so.1")
    find_path(CUDSS_INCLUDE_DIR cudss.h HINTS ${CUDSS_ROOT}/include REQUIRED)
    find_library(CUDSS_LIBRARY NAMES cudss libcudss.so.1 HINTS ${CUDSS_ROOT}/lib ${CUDSS_ROOT}/lib64 REQUIRED)
    message(STATUS "cuDSS: ${CUDSS_LIBRARY}")
    include_directories(${CUDSS_INCLUDE_DIR})
    add_definitions(-DUSE_CUDSS)
endif(USE_CUDSS)

if(USE_HDFS)
    find_package(JNI REQUIRED)
    find_path(HDFS_INCLUDE_DIR hdfs.h REQUIRED)
    find_library(HDFS_LIB NAMES hdfs REQUIRED)
    include_directories(${HDFS_INCLUDE_DIR})
    ADD_DEFINITIONS(-DUSE_HDFS)
    SET(HDFS_CXX_LIBRARIES ${HDFS_LIB} ${JAVA_JVM_LIBRARY})
endif(USE_HDFS)

include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#include <xmmintrin.h>
int main() {
  int a = 0;
  _mm_prefetch(&a, _MM_HINT_NTA);
  return 0;
}
" MM_PREFETCH)

if(${MM_PREFETCH})
  message(STATUS "Using _mm_prefetch")
  ADD_DEFINITIONS(-DMM_PREFETCH)
endif()

include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#include <mm_malloc.h>
int main() {
  char *a = (char*)_mm_malloc(8, 16);
  _mm_free(a);
  return 0;
}
" MM_MALLOC)

if(${MM_MALLOC})
  message(STATUS "Using _mm_malloc")
  ADD_DEFINITIONS(-DMM_MALLOC)
endif()

if(UNIX OR MINGW OR CYGWIN)
    SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -pthread -Wextra -Wall -Wno-ignored-attributes -Wno-unknown-pragmas -Wno-return-type")
    if(MINGW)
     # ignore this warning: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=95353
        SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-stringop-overflow")
    endif()
    if(USE_DEBUG)
        SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")
    else()
        SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
    endif()
    if(USE_SWIG)
        SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-strict-aliasing")
    endif()
    if(NOT USE_OPENMP)
        SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unknown-pragmas -Wno-unused-private-field")
    endif()
    if(__BUILD_FOR_R)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-cast-function-type")
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-cast-function-type-mismatch")
        endif()
    endif()
endif()

if(WIN32 AND MINGW)
    SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -static-libstdc++")
endif()

if(MSVC)
    SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /std:c++17")
    SET(variables
        CMAKE_C_FLAGS_DEBUG
        CMAKE_C_FLAGS_MINSIZEREL
        CMAKE_C_FLAGS_RELEASE
        CMAKE_C_FLAGS_RELWITHDEBINFO
        CMAKE_CXX_FLAGS_DEBUG
        CMAKE_CXX_FLAGS_MINSIZEREL
        CMAKE_CXX_FLAGS_RELEASE
        CMAKE_CXX_FLAGS_RELWITHDEBINFO
    )
    SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4 /MP")
    if(__BUILD_FOR_R)
        # MSVC does not like this commit:
        # https://github.com/wch/r-source/commit/fb52ac1a610571fcb8ac92d886b9fefcffaa7d48
        #
        # and raises "error C3646: 'private_data_c': unknown override specifier"
        add_definitions(-DR_LEGACY_RCOMPLEX)
    endif()
    if(USE_DEBUG)
        SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Od")
    else()
        SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 /Ob2 /Oi /Ot /Oy")
    endif()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj")
else()
    if(NOT USE_DEBUG)
      SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -funroll-loops")
    endif()

endif(MSVC)

SET(LightGBM_HEADER_DIR ${PROJECT_SOURCE_DIR}/include)

SET(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR})
SET(LIBRARY_OUTPUT_PATH ${PROJECT_SOURCE_DIR})

include_directories(${LightGBM_HEADER_DIR})

if(APPLE)
  if(APPLE_OUTPUT_DYLIB)
    SET(CMAKE_SHARED_LIBRARY_SUFFIX ".dylib")
  else()
    SET(CMAKE_SHARED_LIBRARY_SUFFIX ".so")
  endif()
endif(APPLE)

if(USE_MPI)
  include_directories(${MPI_CXX_INCLUDE_PATH})
endif(USE_MPI)

# The bundled SuiteSparse is third-party code that is not warning-clean under the
# compilers GPBoost is built with (size_t to int32_t conversions and unused locals,
# MSVC C4267/C4189/C4101). Compile it without warnings so that they do not drown out
# the ones from GPBoost's own sources, whose warning level is left untouched.
# The Eigen backed BLAS in EigenBLAS/ is GPBoost's own code and is not included here.
file(GLOB SUITESPARSE_SOURCES
    external_libs/SuiteSparse/SuiteSparse_config/*.c
    external_libs/SuiteSparse/AMD/Source/*.c
    external_libs/SuiteSparse/COLAMD/Source/*.c
    # the t_cholmod_*.c files are templates that the cholmod_*.c files include
    external_libs/SuiteSparse/CHOLMOD/Utility/cholmod_*.c
    external_libs/SuiteSparse/CHOLMOD/Check/cholmod_*.c
    external_libs/SuiteSparse/CHOLMOD/Cholesky/cholmod_*.c
    external_libs/SuiteSparse/CHOLMOD/Supernodal/cholmod_*.c
)
if(MSVC AND CMAKE_GENERATOR MATCHES "Visual Studio")
    # The Visual Studio generator hoists the /W4 above into the TARGET-WIDE MSBuild 'WarningLevel'
    # property, which MSBuild applies to the C sources here as well. Appending /w for them would then
    # leave two warning level flags on the command line, which cl reports once per file as
    # "command line warning D9025: overriding '/W4' with '/w'". Setting the per-source MSBuild property
    # instead REPLACES the target-wide level for these files, so only one such flag is ever passed.
    set_source_files_properties(${SUITESPARSE_SOURCES} PROPERTIES VS_SETTINGS "WarningLevel=TurnOffAllWarnings")
elseif(MSVC)
    # Other MSVC generators put CMAKE_C_FLAGS on the command line verbatim, and those carry no warning
    # level flag (policy CMP0092 is NEW here, so CMake does not add its default /W3), hence no override
    set_source_files_properties(${SUITESPARSE_SOURCES} PROPERTIES COMPILE_OPTIONS "/w")
else()
    set_source_files_properties(${SUITESPARSE_SOURCES} PROPERTIES COMPILE_OPTIONS "-w")
endif()

file(GLOB SOURCES
    src/LightGBM/boosting/*.cpp
    src/LightGBM/io/*.cpp
    src/LightGBM/metric/*.cpp
    src/LightGBM/objective/*.cpp
    src/LightGBM/network/*.cpp
    src/LightGBM/treelearner/*.cpp
    src/GPBoost/*.cpp
    external_libs/CSparse/Source/*.c
    external_libs/SuiteSparse/EigenBLAS/*.cpp
if(USE_CUDA)
    src/LightGBM/treelearner/*.cu
endif(USE_CUDA)
if(USE_CUDA_GP)
    src/GPBoost/*.cu
endif(USE_CUDA_GP)
)

list(APPEND SOURCES ${SUITESPARSE_SOURCES})

add_executable(gpboost src/LightGBM/main.cpp src/LightGBM/application/application.cpp ${SOURCES})

list(APPEND SOURCES "src/LightGBM/c_api.cpp")

# Only build the R part of the library if building for use with the R package
if(__BUILD_FOR_R)
  list(APPEND SOURCES "src/gpboost_R.cpp")
endif(__BUILD_FOR_R)

if (BUILD_STATIC_LIB)
  add_library(_gpboost STATIC ${SOURCES})
else()
  add_library(_gpboost SHARED ${SOURCES})
endif(BUILD_STATIC_LIB)

if(MSVC)
  set_target_properties(_gpboost PROPERTIES OUTPUT_NAME "lib_gpboost")
  target_compile_options(gpboost PRIVATE /wd4193 /wd4244 /wd4459 /wd4702 /wd4723 /wd4996)
  target_compile_options(_gpboost PRIVATE /wd4193 /wd4244 /wd4459 /wd4702 /wd4723 /wd4996)
  target_compile_definitions(gpboost PRIVATE _SILENCE_CXX17_ADAPTOR_TYPEDEFS_DEPRECATION_WARNING)
  target_compile_definitions(_gpboost PRIVATE _SILENCE_CXX17_ADAPTOR_TYPEDEFS_DEPRECATION_WARNING)
endif(MSVC)

if(USE_SWIG)
  set_property(SOURCE swig/gpboostlib.i PROPERTY CPLUSPLUS ON)
  LIST(APPEND swig_options -package com.microsoft.ml.gpboost)
  set_property(SOURCE swig/gpboostlib.i PROPERTY SWIG_FLAGS "${swig_options}")
  swig_add_module(_gpboost_swig java swig/gpboostlib.i)
  swig_link_libraries(_gpboost_swig _gpboost)
  # needed to ensure Linux build does not have lib prefix specified twice, e.g. liblib_gpboost_swig
  set_target_properties(_gpboost_swig PROPERTIES PREFIX "")
  # needed in some versions of CMake for VS and MinGW builds to ensure output dll has lib prefix
  set_target_properties(_gpboost_swig PROPERTIES OUTPUT_NAME "lib_gpboost_swig")
  if(WIN32)
    if(MINGW OR CYGWIN)
        add_custom_command(TARGET _gpboost_swig POST_BUILD
            COMMAND "${Java_JAVAC_EXECUTABLE}" -d . java/*.java
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/lib_gpboost.dll" com/microsoft/ml/gpboost/windows/x86_64
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/lib_gpboost_swig.dll" com/microsoft/ml/gpboost/windows/x86_64
            COMMAND "${Java_JAR_EXECUTABLE}" -cf gpboostlib.jar com)
    else()
        add_custom_command(TARGET _gpboost_swig POST_BUILD
            COMMAND "${Java_JAVAC_EXECUTABLE}" -d . java/*.java
            COMMAND cp "${PROJECT_SOURCE_DIR}/Release/*.dll" com/microsoft/ml/gpboost/windows/x86_64
            COMMAND "${Java_JAR_EXECUTABLE}" -cf gpboostlib.jar com)
    endif()
  elseif(APPLE)
    add_custom_command(TARGET _gpboost_swig POST_BUILD
            COMMAND "${Java_JAVAC_EXECUTABLE}" -d . java/*.java
            COMMAND cp "${PROJECT_SOURCE_DIR}/*.dylib" com/microsoft/ml/gpboost/osx/x86_64
            COMMAND cp "${PROJECT_SOURCE_DIR}/lib_gpboost_swig.jnilib" com/microsoft/ml/gpboost/osx/x86_64/lib_gpboost_swig.dylib
            COMMAND "${Java_JAR_EXECUTABLE}" -cf gpboostlib.jar com)
  else()
    add_custom_command(TARGET _gpboost_swig POST_BUILD
	    COMMAND "${Java_JAVAC_EXECUTABLE}" -d . java/*.java
	    COMMAND cp "${PROJECT_SOURCE_DIR}/*.so" com/microsoft/ml/gpboost/linux/x86_64
	    COMMAND "${Java_JAR_EXECUTABLE}" -cf gpboostlib.jar com)
  endif()
endif(USE_SWIG)

if(USE_MPI)
  TARGET_LINK_LIBRARIES(gpboost ${MPI_CXX_LIBRARIES})
  TARGET_LINK_LIBRARIES(_gpboost ${MPI_CXX_LIBRARIES})
endif(USE_MPI)

if(USE_OPENMP)
    TARGET_LINK_LIBRARIES(gpboost OpenMP::OpenMP_CXX)
    TARGET_LINK_LIBRARIES(_gpboost OpenMP::OpenMP_CXX)
endif(USE_OPENMP)

if(USE_EXTERNAL_BLAS_FOR_CHOLMOD)
  TARGET_LINK_LIBRARIES(gpboost ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
  TARGET_LINK_LIBRARIES(_gpboost ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
endif(USE_EXTERNAL_BLAS_FOR_CHOLMOD)

# dlopen() for loading a BLAS library at run time, see include/GPBoost/blas_backend.h
TARGET_LINK_LIBRARIES(gpboost ${CMAKE_DL_LIBS})
TARGET_LINK_LIBRARIES(_gpboost ${CMAKE_DL_LIBS})

if(USE_GPU)
  TARGET_LINK_LIBRARIES(gpboost ${OpenCL_LIBRARY} ${Boost_LIBRARIES})
  TARGET_LINK_LIBRARIES(_gpboost ${OpenCL_LIBRARY} ${Boost_LIBRARIES})
endif(USE_GPU)

if(__INTEGRATE_OPENCL)
  # targets OpenCL and Boost are added in CMakeIntegratedOpenCL.cmake
  add_dependencies(gpboost OpenCL Boost)
  add_dependencies(_gpboost OpenCL Boost)
  # variables INTEGRATED_OPENCL_* are set in CMakeIntegratedOpenCL.cmake
  target_include_directories(gpboost PRIVATE ${INTEGRATED_OPENCL_INCLUDES})
  target_include_directories(_gpboost PRIVATE ${INTEGRATED_OPENCL_INCLUDES})
  target_compile_definitions(gpboost PRIVATE ${INTEGRATED_OPENCL_DEFINITIONS})
  target_compile_definitions(_gpboost PRIVATE ${INTEGRATED_OPENCL_DEFINITIONS})
  target_link_libraries(gpboost PRIVATE ${INTEGRATED_OPENCL_LIBRARIES})
  target_link_libraries(_gpboost PRIVATE ${INTEGRATED_OPENCL_LIBRARIES})
endif()

if(USE_CUDA)
  set_target_properties(gpboost PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  TARGET_LINK_LIBRARIES(
    gpboost
    ${histograms}
  )
  set_target_properties(_gpboost PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  TARGET_LINK_LIBRARIES(
    _gpboost
    ${histograms}
  )
endif(USE_CUDA)

if(USE_CUDA_GP)

  set_target_properties(
    gpboost
    PROPERTIES
      CUDA_ARCHITECTURES "${CUDA_ARCHS}"
      CUDA_SEPARABLE_COMPILATION ON
  )

  set_target_properties(
    _gpboost
    PROPERTIES
      CUDA_ARCHITECTURES "${CUDA_ARCHS}"
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )

  set(CUDA_GP_LIBRARIES CUDA::cudart CUDA::cublas CUDA::cusparse CUDA::cusolver)
  TARGET_LINK_LIBRARIES(gpboost ${CUDA_GP_LIBRARIES})
  TARGET_LINK_LIBRARIES(_gpboost ${CUDA_GP_LIBRARIES})

endif(USE_CUDA_GP)

if(USE_CUDSS)
  TARGET_LINK_LIBRARIES(gpboost ${CUDSS_LIBRARY})
  TARGET_LINK_LIBRARIES(_gpboost ${CUDSS_LIBRARY})
endif(USE_CUDSS)

if(USE_HDFS)
  TARGET_LINK_LIBRARIES(gpboost ${HDFS_CXX_LIBRARIES})
  TARGET_LINK_LIBRARIES(_gpboost ${HDFS_CXX_LIBRARIES})
endif(USE_HDFS)

if(WIN32)
    if(MINGW OR CYGWIN)
      TARGET_LINK_LIBRARIES(gpboost Ws2_32)
      TARGET_LINK_LIBRARIES(_gpboost Ws2_32)
      TARGET_LINK_LIBRARIES(gpboost IPHLPAPI)
      TARGET_LINK_LIBRARIES(_gpboost IPHLPAPI)
    endif(MINGW OR CYGWIN)
endif(WIN32)

if(__BUILD_FOR_R)
  if(MSVC)
    TARGET_LINK_LIBRARIES(_gpboost ${LIBR_MSVC_CORE_LIBRARY})
  else()
    TARGET_LINK_LIBRARIES(_gpboost ${LIBR_CORE_LIBRARY})
  endif(MSVC)
endif(__BUILD_FOR_R)

install(TARGETS gpboost _gpboost
        RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
        ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)

install(DIRECTORY ${LightGBM_HEADER_DIR}/LightGBM DESTINATION ${CMAKE_INSTALL_PREFIX}/include)
