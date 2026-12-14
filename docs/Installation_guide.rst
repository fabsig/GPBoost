Installation Guide
==================

.. contents:: **Contents**
    :depth: 1
    :local:
    :backlinks: none

This is the guide for the build of GPBoost command line interface (CLI) version. For building the Python and R packages, please refer to `Python-package`_ and `R-package`_.

All instructions below are aimed for compiling a 64-bit version.
It is worth to compile 32-bit version only in very rare special cases of environmental limitations.
32-bit version is slow and untested, so use it on your own risk and don't forget to adjust some commands in this guide.

Windows
~~~~~~~

On Windows GPBoost can be built using

- **CMake** and **VS Build Tools** or **Visual Studio**

- **CMake** and **MinGW**

Visual Studio (or VS Build Tools)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Install `Git for Windows`_, `CMake`_ (3.8 or higher) and `VS Build Tools`_ (**VS Build Tools** is not needed if **Visual Studio** (2015 or newer) is already installed).

2. Run the following commands:

   .. code::

     git clone --recursive https://github.com/fabsig/GPBoost
     cd GPBoost
     mkdir build
     cd build
     cmake -A x64 ..
     cmake --build . --target ALL_BUILD --config Release

*Note*: sometimes running ``cmake -A x64 ..`` gives an error ``Generator X does not support platform specification, but platform x64 was specified.`` In this case, you need to explicitly provide the generator, for instance: 

   .. code::

     cmake -G "Visual Studio 17 2022" ..

The ``.exe`` and ``.dll`` files will be in the ``GPBoost/Release`` folder.

MinGW-w64
^^^^^^^^^

1. Install `Git for Windows`_, `CMake`_ and `MinGW-w64`_.

2. Run the following commands:

   .. code::

     git clone --recursive https://github.com/fabsig/GPBoost
     cd GPBoost
     mkdir build
     cd build
     cmake -G "MinGW Makefiles" ..
     mingw32-make.exe -j4

The ``.exe`` and ``.dll`` files will be in the ``GPBoost/`` folder.

**Note**: You may need to run the ``cmake -G "MinGW Makefiles" ..`` one more time if you encounter the ``sh.exe was found in your PATH`` error.

Linux
~~~~~

On Linux GPBoost can be built using **CMake** and **gcc** or **Clang**.

1. Install `CMake`_.

2. Run the following commands:

   .. code::

     git clone --recursive https://github.com/fabsig/GPBoost
     cd GPBoost
     mkdir build
     cd build
     cmake ..
     make -j4

**Note**: glibc >= 2.14 is required.

**Note**: In some rare cases you may need to install OpenMP runtime library separately (use your package manager and search for ``lib[g|i]omp`` for doing this).

macOS
~~~~~

On macOS GPBoost can be built using **CMake** and **Apple Clang** or **gcc**.

Apple Clang
^^^^^^^^^^^

Only **Apple Clang** version 8.1 or higher is supported.

1. Install `CMake`_ (3.16 or higher):

   .. code::

     brew install cmake

2. Install **OpenMP**:

   .. code::

     brew install libomp

3. Run the following commands:

   .. code::

     git clone --recursive https://github.com/fabsig/GPBoost
     cd GPBoost
     mkdir build
	 cd build
	 cmake ..
	 make -j4

gcc
^^^

1. Install `CMake`_ (3.2 or higher):

   .. code::

     brew install cmake

2. Install **gcc**:

   .. code::

     brew install gcc

3. Run the following commands:

   .. code::

     git clone --recursive https://github.com/fabsig/GPBoost
     cd GPBoost
     export CXX=g++-7 CC=gcc-7  # replace "7" with version of gcc installed on your machine
     mkdir build
     cd build
     cmake ..
     make -j4

Build CUDA Version
~~~~~~~~~~~~~~~~~~

The CUDA version computes parts of the calculations for Gaussian process and grouped random effects models on an NVIDIA GPU.
For which models this helps is described in `Comments on computational efficiency`_.
It requires Linux, an NVIDIA GPU with compute capability 7.5 or higher, and CUDA 12.0 or higher.
The instructions below build the command line version and the library with CMake.
For the R package, use ``Rscript build_r.R --use-cudagp`` (see `R-package <https://github.com/fabsig/GPBoost/blob/master/R-package/README.md#build-cuda-version>`__), and for the Python package the environment variable ``GPBOOST_CUDAGP=1`` (see `Python-package <https://github.com/fabsig/GPBoost/blob/master/python-package/README.md#build-cuda-version>`__).
A model uses the GPU if it is created with ``GPU_use = TRUE`` (R) or ``GPU_use = True`` (Python).
GPBoost uses one GPU, the first one that is visible (see the environment variable ``CUDA_VISIBLE_DEVICES``).
``gpb.cuda.available()`` (R) and ``gpboost.cuda_available()`` (Python) tell whether a model with ``GPU_use = True`` uses the GPU.
``gpb.gpu.operation.counts()`` (R) and ``gpboost.gpu_operation_counts()`` (Python) count, per kind of operation, how many operations have been attempted on the GPU and how many have been completed there. The others have been computed on the CPU, e.g., because the GPU did not have enough free memory.

Windows
^^^^^^^

The CUDA version is not supported on Windows.

Linux
^^^^^

On Linux, a CUDA version of GPBoost can be built using

- **CMake**, **gcc** and **CUDA**;
- **CMake**, **Clang** and **CUDA**.

Please refer to `this detailed guide`_ for **CUDA** libraries installation.


gcc
***

1. Install `CMake`_, **gcc** and **CUDA**.

2. Run the following commands:

   .. code:: sh

     git clone --recursive https://github.com/fabsig/GPBoost
     cd GPBoost
     mkdir build
     cd build
     cmake .. -DUSE_CUDA_GP=ON
     make -j4

Clang
*****

1. Install `CMake`_, **Clang**, **OpenMP** and **CUDA**.

2. Run the following commands:

   .. code:: sh

     git clone --recursive https://github.com/fabsig/GPBoost
     cd GPBoost
     export CXX=clang++-14 CC=clang-14  # replace "14" with version of Clang installed on your machine
     mkdir build
     cd build
     cmake .. -DUSE_CUDA_GP=ON
     make -j4

cuDSS
*****

With the additional CMake option ``USE_CUDSS``, a model with ``GPU_use = True`` computes the sparse Cholesky factorizations of Vecchia-Laplace approximations on the GPU with NVIDIA cuDSS.
This applies to non-Gaussian likelihoods with ``matrix_inversion_method = "cholesky"`` and to the likelihood ``gaussian_heteroscedastic_fixed_and_random``.
The factorizations that gradients, predictive variances, and posterior samples need are computed on the CPU.
cuDSS is not part of CUDA and has to be installed separately (version 1.0), e.g., from the `cuDSS`_ downloads of NVIDIA or with ``pip install nvidia-cudss-cu12`` (``nvidia-cudss-cu13`` for CUDA 13).
``CUDSS_ROOT`` gives its installation directory, which contains ``include/cudss.h`` and ``lib/libcudss.so`` or ``lib/libcudss.so.1``:

   .. code:: sh

     cmake .. -DUSE_CUDA_GP=ON -DUSE_CUDSS=ON -DCUDSS_ROOT=/path/to/cudss
     make -j4

For the pip package, this is the directory ``nvidia/cu12`` (or ``nvidia/cu13``) in the directory into which it is installed, e.g.:

   .. code:: sh

     pip install nvidia-cudss-cu12
     export CUDSS_ROOT=$(pip show nvidia-cudss-cu12 | sed -n 's/^Location: //p')/nvidia/cu12

macOS
^^^^^

The CUDA version is not supported on macOS.

.. _Python-package: https://github.com/fabsig/GPBoost/tree/master/python-package

.. _R-package: https://github.com/fabsig/GPBoost/tree/master/R-package

.. _Comments on computational efficiency: https://github.com/fabsig/GPBoost/blob/master/docs/Computational_efficiency.rst

.. _Visual Studio: https://visualstudio.microsoft.com/downloads/

.. _Git for Windows: https://git-scm.com/download/win

.. _CMake: https://cmake.org/

.. _VS Build Tools: https://visualstudio.microsoft.com/downloads/

.. _MinGW-w64: https://www.mingw-w64.org/downloads/

.. _this detailed guide: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html

.. _cuDSS: https://developer.nvidia.com/cudss-downloads


