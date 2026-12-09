/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_HOST_DEVICE_H_
#define GPB_HOST_DEVICE_H_

// Functions that the CUDA kernels share with the CPU code are compiled for both, see cuda_kernel.cu
#ifdef __CUDACC__
#define GPB_HOST_DEVICE __host__ __device__
#else
#define GPB_HOST_DEVICE
#endif

#endif   // GPB_HOST_DEVICE_H_
