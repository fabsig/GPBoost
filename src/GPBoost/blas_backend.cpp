/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#include <GPBoost/blas_backend.h>
#include <GPBoost/utils.h>
#include <LightGBM/utils/log.h>
#include <LightGBM/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace GPBoost {

	namespace {

		// Routines of the registered library (OpenBLAS, MKL, or Accelerate). All are nullptr as long as none is registered,
		//	and the functions for the threads of OpenBLAS also if another library is registered
		OpenBLASFunctions blas;
		std::string blas_description;
		int blas_threading = 0;
		std::atomic<bool> blas_switched_off(false);

		// Values of 'blas_threading', see 'CallWithThreads()': the ones of openblas_get_parallel() for OpenBLAS
		//	(0 = sequential, 1 = own threads, 2 = OpenMP), and MKL with a number of threads for each calling thread.
		//	Accelerate chooses its threads itself (0)
		const int OPENBLAS_PTHREADS = 1;
		const int OPENBLAS_OPENMP = 2;
		const int MKL_THREADS_PER_CALLER = 3;

		// MKL_Set_Num_Threads_Local() of a registered MKL
		int (*mkl_set_num_threads_local)(int) = nullptr;

		// Interface of MKL with 64-bit integers, a flag in the value of MKL_Set_Interface_Layer()
		const int MKL_INTERFACE_ILP64 = 1;

		// Calls of OpenBLAS with its own threads that are running (from several threads of the process), and the number of
		//	threads of OpenBLAS before the first of them, which the last of them restores
		std::mutex openblas_threads_mutex;
		int num_running_calls = 0;
		int num_threads_outside_calls = 0;

		// Largest number of threads that GPBoost sets for OpenBLAS with its own threads, 0 if there is no such limit. OpenBLAS
		//	before version 0.3.29 can crash (segmentation fault) in the next multithreaded call if its number of threads is
		//	raised above the number it started with: it crashed with 0.3.27 and 0.3.28, the versions of scipy 1.14 and 1.15, and
		//	not with 0.3.29 and 0.3.31. For these versions, this is the number of threads that OpenBLAS has when it is registered
		int max_num_threads_openblas = 0;
		std::atomic<bool> openblas_thread_limit_reported(false);

		// Calls with fewer floating point operations use a single thread of OpenBLAS or MKL, since starting more threads
		// costs more than they gain. For the Cholesky factorization, the break-even point is at about n = 800 on
		// a laptop with six performance cores, both for OpenBLAS with its own threads and with OpenMP
		const double MIN_FLOPS_MULTIPLE_THREADS = 1.5e8;

		// Smallest dimension for which 'CholeskyBuiltin()' uses its tiled algorithm, and the size of the tiles. With six
		//	threads, the tiled algorithm is 2.8 times faster than Eigen::LLT for n = 512 and 5.4 times for n = 2000
		const int MIN_DIM_TILED_CHOLESKY = 512;
		const int CHOLESKY_TILE_SIZE = 128;

		bool InParallelRegion() {
#ifdef _OPENMP
#if _OPENMP >= 200805
			// also an inactive region (a single thread) counts, so that whether the BLAS library is used does not depend
			// on the number of threads
			return omp_get_level() > 0;
#else
			return omp_in_parallel() != 0;
#endif
#else
			return false;
#endif
		}

		typedef Eigen::Map<den_mat_t, 0, Eigen::OuterStride<>> MapMat;
		typedef Eigen::Map<const den_mat_t, 0, Eigen::OuterStride<>> ConstMapMat;

		// Smallest number of floating point operations per thread of these routines: starting a thread costs more than it
		//	saves for less
		const double MIN_FLOPS_PER_THREAD_BUILTIN = 4e6;

		/*! \brief Number of threads for a parallel loop over 'num_tasks' tasks with 'flops' floating point operations in total */
		int NumThreadsBuiltin(double flops, int num_tasks) {
			if (InParallelRegion()) {
				return 1;
			}
			const double num_threads = std::min({ (double)omp_get_max_threads(), (double)num_tasks, flops / MIN_FLOPS_PER_THREAD_BUILTIN });
			return std::max(1, (int)num_threads);
		}

		/*!
		* \brief C += alpha op(A) op(B) for an m x n matrix C with Eigen's sequential kernel. A product of Eigen expressions
		*		would start threads itself outside of a parallel region. A column-major matrix is the transpose of the
		*		row-major matrix with the same data
		*/
		template <int StorageOrderA, int StorageOrderB>
		void GemmSequential(int m, int n, int k, double alpha, const double* A, int lda, const double* B, int ldb,
			double* C, int ldc) {
			Eigen::internal::gemm_blocking_space<Eigen::ColMajor, double, double, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic>
				blocking(m, n, k, 1, true);
			Eigen::internal::general_matrix_matrix_product<Eigen::Index, double, StorageOrderA, false, double, StorageOrderB, false,
				Eigen::ColMajor, 1>::run(m, n, k, A, lda, B, ldb, C, 1, ldc, alpha, blocking);
		}
		void GemmSequential(bool transpose_A, bool transpose_B, int m, int n, int k, double alpha, const double* A, int lda,
			const double* B, int ldb, double* C, int ldc) {
			if (transpose_A) {
				if (transpose_B) {
					GemmSequential<Eigen::RowMajor, Eigen::RowMajor>(m, n, k, alpha, A, lda, B, ldb, C, ldc);
				}
				else {
					GemmSequential<Eigen::RowMajor, Eigen::ColMajor>(m, n, k, alpha, A, lda, B, ldb, C, ldc);
				}
			}
			else {
				if (transpose_B) {
					GemmSequential<Eigen::ColMajor, Eigen::RowMajor>(m, n, k, alpha, A, lda, B, ldb, C, ldc);
				}
				else {
					GemmSequential<Eigen::ColMajor, Eigen::ColMajor>(m, n, k, alpha, A, lda, B, ldb, C, ldc);
				}
			}
		}

		/*! \brief C = beta C for an m x n matrix C */
		void ScaleMatrix(int m, int n, double beta, double* C, int ldc) {
			MapMat C_map(C, m, n, Eigen::OuterStride<>(ldc));
			if (beta == 0.) {
				C_map.setZero();
			}
			else if (beta != 1.) {
				C_map *= beta;
			}
		}

		/*!
		* \brief Calls a routine of the registered library with a single thread or with the number of threads of OpenMP,
		*		depending on the number of floating point operations, and with at most 'max_num_threads_openblas' threads of
		*		OpenBLAS if this limit is set. Accelerate uses its own choice
		*/
		template <typename Call>
		void CallWithThreads(double flops, const Call& call) {
			int num_threads = flops < MIN_FLOPS_MULTIPLE_THREADS ? 1 : omp_get_max_threads();
			if (blas_threading == OPENBLAS_PTHREADS) {
				if (max_num_threads_openblas > 0 && num_threads > max_num_threads_openblas) {
					num_threads = max_num_threads_openblas;
					if (!openblas_thread_limit_reported.exchange(true)) {
						Log::REInfo("GPBoost uses at most %d thread(s) of OpenBLAS, the number that OpenBLAS started with (e.g., "
							"OPENBLAS_NUM_THREADS), since OpenBLAS before version 0.3.29 can crash when its number of threads is "
							"raised. Version 0.3.29 or later (e.g., in scipy 1.16 or later) uses the threads of GPBoost ",
							max_num_threads_openblas);
					}
				}
				// OpenBLAS's own threads: their number is a setting of the whole process. It is restored afterwards, so that
				// other users of the library in the process (e.g., scipy) are not affected, also by concurrent calls
				{
					std::lock_guard<std::mutex> lock(openblas_threads_mutex);
					if (num_running_calls == 0) {
						num_threads_outside_calls = blas.get_num_threads();
					}
					++num_running_calls;
					if (blas.get_num_threads() != num_threads) {
						blas.set_num_threads(num_threads);
					}
				}
				call();
				std::lock_guard<std::mutex> lock(openblas_threads_mutex);
				--num_running_calls;
				if (num_running_calls == 0 && blas.get_num_threads() != num_threads_outside_calls) {
					blas.set_num_threads(num_threads_outside_calls);
				}
			}
			else if (blas_threading == OPENBLAS_OPENMP && num_threads < omp_get_max_threads()) {
				// OpenBLAS with OpenMP uses the number of threads of OpenMP (if it uses the same OpenMP runtime as GPBoost)
				ParallelThreadsScope single_thread(num_threads);
				call();
			}
			else if (blas_threading == MKL_THREADS_PER_CALLER) {
				// the number of threads of MKL for calls from this thread only; the previous value 0 means MKL's default
				const int num_threads_before = mkl_set_num_threads_local(num_threads);
				call();
				mkl_set_num_threads_local(num_threads_before);
			}
			else {
				call();
			}
		}

		bool HasRoutines(const OpenBLASFunctions& functions) {
			return functions.dgemm != nullptr && functions.dgemv != nullptr && functions.dsyrk != nullptr &&
				functions.dtrsm != nullptr && functions.dtrsv != nullptr && functions.dpotrf != nullptr &&
				functions.dpotri != nullptr;
		}

		bool IsComplete(const OpenBLASFunctions& functions) {
			return HasRoutines(functions) && functions.get_parallel != nullptr && functions.get_num_threads != nullptr &&
				functions.set_num_threads != nullptr && functions.get_config != nullptr;
		}

		void RegisterLibrary(const OpenBLASFunctions& functions, const std::string& description, int threading) {
			blas = functions;
			blas_description = description;
			blas_threading = threading;
			max_num_threads_openblas = 0;
		}

		/*!
		* \brief True if OpenBLAS can crash when its number of threads is raised above the number it started with, see
		*		'max_num_threads_openblas': versions before 0.3.29, and versions that cannot be read from the configuration
		* \param config Configuration of OpenBLAS, e.g., "OpenBLAS 0.3.27.dev DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64"
		*/
		bool OpenBLASCrashesWithMoreThreads(const std::string& config) {
			const std::string prefix = "OpenBLAS ";
			if (config.compare(0, prefix.size(), prefix) != 0) {
				return true;
			}
			char* end;
			const long major = std::strtol(config.c_str() + prefix.size(), &end, 10);
			if (*end != '.') {
				return true;
			}
			const long minor = std::strtol(end + 1, &end, 10);
			if (*end != '.') {
				return true;
			}
			const long patch = std::strtol(end + 1, &end, 10);
			return major == 0 && (minor < 3 || (minor == 3 && patch < 29));
		}

		bool ReadEnvironmentChoosesBuiltin() {
			const char* value = std::getenv("GPBOOST_BLAS");
			if (value == nullptr) {
				return false;
			}
			std::string value_lower(value);
			for (char& c : value_lower) {
				c = (char)std::tolower((unsigned char)c);
			}
			if (value_lower != "builtin" && value_lower != "auto") {
				Log::REWarning("The value '%s' of the environment variable GPBOOST_BLAS is ignored. Use 'auto' or 'builtin' ",
					value);
			}
			return value_lower == "builtin";
		}

		/*!
		* \brief True if the environment variable GPBOOST_BLAS is "builtin" (in any case). GPBoost then registers no BLAS library
		*		and uses its own code, also after 'SetBLAS("auto")'. The variable is read once, when GPBoost first tries to
		*		register a library, so that an invalid value is reported only once
		*/
		bool EnvironmentChoosesBuiltin() {
			static const bool builtin = ReadEnvironmentChoosesBuiltin();
			return builtin;
		}

		/*!
		* \brief True if MKL_INTERFACE_LAYER chooses the interface of MKL with 64-bit integers (e.g., "ILP64" or "GNU,ILP64")
		*/
		bool EnvironmentChoosesMKLILP64() {
			const char* layer = std::getenv("MKL_INTERFACE_LAYER");
			if (layer == nullptr) {
				return false;
			}
			std::string layer_upper(layer);
			for (char& c : layer_upper) {
				c = (char)std::toupper((unsigned char)c);
			}
			return layer_upper.find("ILP64") != std::string::npos;
		}

#if defined(_WIN32)
		typedef HMODULE LibraryHandle;

		LibraryHandle OpenLibrary(const std::string& path) {
			const int length = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
			if (length <= 0) {
				return nullptr;
			}
			std::wstring path_wide(length, L'\0');
			MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &path_wide[0], length);
			return LoadLibraryW(path_wide.c_str());
		}

		void CloseLibrary(LibraryHandle library) {
			FreeLibrary(library);
		}

		template <typename Function>
		void FindSymbol(LibraryHandle library, const std::string& name, Function& function) {
			FARPROC symbol = GetProcAddress(library, name.c_str());
			// copied since a cast between different function pointer types gives compiler warnings
			static_assert(sizeof(symbol) == sizeof(function), "unexpected size of a function pointer");
			std::memcpy(&function, &symbol, sizeof(function));
		}
#else
		typedef void* LibraryHandle;

		LibraryHandle OpenLibrary(const std::string& path) {
			return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
		}

		void CloseLibrary(LibraryHandle library) {
			dlclose(library);
		}

		template <typename Function>
		void FindSymbol(LibraryHandle library, const std::string& name, Function& function) {
			void* symbol = dlsym(library, name.c_str());
			// copied since a cast between object and function pointers gives compiler warnings
			static_assert(sizeof(symbol) == sizeof(function), "unexpected size of a function pointer");
			std::memcpy(&function, &symbol, sizeof(function));
		}
#endif

		/*!
		* \brief Finds the BLAS and LAPACK routines whose names are the ones of the Fortran interface (e.g., dgemm) with
		*		a prefix and a suffix (e.g., the trailing underscore)
		*/
		void FindRoutines(LibraryHandle library, const std::string& prefix, const std::string& suffix,
			OpenBLASFunctions& functions) {
			FindSymbol(library, prefix + "dgemm" + suffix, functions.dgemm);
			FindSymbol(library, prefix + "dgemv" + suffix, functions.dgemv);
			FindSymbol(library, prefix + "dsyrk" + suffix, functions.dsyrk);
			FindSymbol(library, prefix + "dtrsm" + suffix, functions.dtrsm);
			FindSymbol(library, prefix + "dtrsv" + suffix, functions.dtrsv);
			FindSymbol(library, prefix + "dpotrf" + suffix, functions.dpotrf);
			FindSymbol(library, prefix + "dpotri" + suffix, functions.dpotri);
		}

		bool RegisterOpenBLAS(LibraryHandle library) {
			for (const std::string prefix : { "", "scipy_" }) {
				OpenBLASFunctions functions;
				FindRoutines(library, prefix, "_", functions);
				FindSymbol(library, prefix + "openblas_get_parallel", functions.get_parallel);
				FindSymbol(library, prefix + "openblas_get_num_threads", functions.get_num_threads);
				FindSymbol(library, prefix + "openblas_set_num_threads", functions.set_num_threads);
				FindSymbol(library, prefix + "openblas_get_config", functions.get_config);
				if (IsComplete(functions) && std::strstr(functions.get_config(), "USE64BITINT") == nullptr) {
					SetOpenBLAS(functions);
					return true;
				}
			}
			return false;
		}

		bool RegisterMKL(LibraryHandle library) {
			OpenBLASFunctions functions;
			FindRoutines(library, "", "_", functions);
			int (*set_num_threads_local)(int) = nullptr;
			int (*set_interface_layer)(int) = nullptr;
			void (*get_version_string)(char*, int) = nullptr;
			FindSymbol(library, "MKL_Set_Num_Threads_Local", set_num_threads_local);
			FindSymbol(library, "MKL_Set_Interface_Layer", set_interface_layer);
			FindSymbol(library, "MKL_Get_Version_String", get_version_string);
			if (!HasRoutines(functions) || set_num_threads_local == nullptr || set_interface_layer == nullptr ||
				get_version_string == nullptr) {
				return false;
			}
			// An invalid value returns the interface without changing it, or -1 if no routine of MKL has been called yet.
			//	The first call then uses the interface given by MKL_INTERFACE_LAYER, with 32-bit integers by default
			const int interface_layer = set_interface_layer(-1);
			bool uses_64bit_integers;
			if (interface_layer >= 0) {
				uses_64bit_integers = (interface_layer & MKL_INTERFACE_ILP64) != 0;
			}
			else {
				uses_64bit_integers = EnvironmentChoosesMKLILP64();
			}
			if (uses_64bit_integers) {
				return false;
			}
			// MKL documents a buffer of at least 198 characters
			char version[256];
			get_version_string(version, (int)sizeof(version));
			mkl_set_num_threads_local = set_num_threads_local;
			RegisterLibrary(functions, version, MKL_THREADS_PER_CALLER);
			return true;
		}

		bool RegisterAccelerate(LibraryHandle library) {
			// the current BLAS and LAPACK of Accelerate with 32-bit integers (macOS 13.3 and later). Their names have the
			//	suffix $NEWLAPACK, which no other library uses. The routines without suffix are an old LAPACK version
			OpenBLASFunctions functions;
			FindRoutines(library, "", "$NEWLAPACK", functions);
			if (!HasRoutines(functions)) {
				return false;
			}
			RegisterLibrary(functions, "Accelerate", 0);
			return true;
		}

	}  // namespace

	bool LoadBLAS(const std::string& library_path) {
		if (EnvironmentChoosesBuiltin()) {
			return false;
		}
		LibraryHandle library = OpenLibrary(library_path);
		if (library == nullptr) {
			return false;
		}
		if (RegisterOpenBLAS(library) || RegisterMKL(library) || RegisterAccelerate(library)) {
			// the library stays loaded for the rest of the process
			return true;
		}
		CloseLibrary(library);
		return false;
	}

	void SetOpenBLAS(const OpenBLASFunctions& functions) {
		CHECK(IsComplete(functions));
		if (EnvironmentChoosesBuiltin()) {
			return;
		}
		RegisterLibrary(functions, functions.get_config(), functions.get_parallel());
		if (blas_threading == OPENBLAS_PTHREADS && OpenBLASCrashesWithMoreThreads(blas_description)) {
			max_num_threads_openblas = functions.get_num_threads();
		}
	}

	void SetBLAS(const std::string& choice) {
		if (choice == "auto") {
			blas_switched_off = false;
		}
		else if (choice == "builtin") {
			blas_switched_off = true;
		}
		else {
			Log::REFatal("BLAS '%s' is not supported. Use 'auto' or 'builtin' ", choice.c_str());
		}
	}

	std::string GetBLAS() {
		if (blas.dpotrf == nullptr || blas_switched_off) {
			return "builtin";
		}
		return blas_description;
	}

	bool UseBLAS() {
		return blas.dpotrf != nullptr && !blas_switched_off && !InParallelRegion();
	}

	bool UseTiledCholesky(int n) {
		return n >= MIN_DIM_TILED_CHOLESKY && !InParallelRegion();
	}

	int CholeskyBuiltin(double* A, int n, int lda) {
		if (!UseTiledCholesky(n)) {
			MapMat A_map(A, n, n, Eigen::OuterStride<>(lda));
			return (int)Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(A_map);
		}
		const int num_tiles = (n + CHOLESKY_TILE_SIZE - 1) / CHOLESKY_TILE_SIZE;
		auto tile = [A, n, lda](int i, int j) {
			const int first_row = i * CHOLESKY_TILE_SIZE;
			const int first_col = j * CHOLESKY_TILE_SIZE;
			return MapMat(A + (size_t)first_col * lda + first_row, std::min(CHOLESKY_TILE_SIZE, n - first_row),
				std::min(CHOLESKY_TILE_SIZE, n - first_col), Eigen::OuterStride<>(lda));
		};
		// right-looking: factorize the diagonal tile k, solve for the tiles below it, and update the trailing tiles
		for (int k = 0; k < num_tiles; ++k) {
			MapMat A_kk = tile(k, k);
			const Eigen::Index failed_col = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(A_kk);
			if (failed_col >= 0) {
				return k * CHOLESKY_TILE_SIZE + (int)failed_col;
			}
#pragma omp parallel for schedule(dynamic, 1)
			for (int i = k + 1; i < num_tiles; ++i) {
				MapMat A_ik = tile(i, k);
				A_kk.triangularView<Eigen::Lower>().transpose().solveInPlace<Eigen::OnTheRight>(A_ik);
			}
			// the tiles (i, j) with k < j <= i, enumerated row by row
			const int num_trailing = num_tiles - k - 1;
			const int num_updates = num_trailing * (num_trailing + 1) / 2;
#pragma omp parallel for schedule(dynamic, 1)
			for (int p = 0; p < num_updates; ++p) {
				int i = k + 1;
				int index_in_row = p;
				while (index_in_row >= i - k) {
					index_in_row -= i - k;
					++i;
				}
				const int j = k + 1 + index_in_row;
				MapMat A_ij = tile(i, j);
				const MapMat A_ik = tile(i, k);
				if (i == j) {
					A_ij.selfadjointView<Eigen::Lower>().rankUpdate(A_ik, -1.);
				}
				else {
					A_ij.noalias() -= A_ik * tile(j, k).transpose();
				}
			}
		}
		return -1;
	}

	void GemmBuiltin(bool transpose_A, bool transpose_B, int m, int n, int k, double alpha, const double* A, int lda,
		const double* B, int ldb, double beta, double* C, int ldc) {
		const int num_tile_rows = (m + BUILTIN_TILE_SIZE - 1) / BUILTIN_TILE_SIZE;
		const int num_tile_cols = (n + BUILTIN_TILE_SIZE - 1) / BUILTIN_TILE_SIZE;
		const int num_tiles = num_tile_rows * num_tile_cols;
		const int num_threads = NumThreadsBuiltin(2. * m * n * k, num_tiles);
#pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
		for (int tile = 0; tile < num_tiles; ++tile) {
			const int first_row = (tile % num_tile_rows) * BUILTIN_TILE_SIZE;
			const int first_col = (tile / num_tile_rows) * BUILTIN_TILE_SIZE;
			const int rows = std::min(BUILTIN_TILE_SIZE, m - first_row);
			const int cols = std::min(BUILTIN_TILE_SIZE, n - first_col);
			double* C_tile = C + (size_t)first_col * ldc + first_row;
			ScaleMatrix(rows, cols, beta, C_tile, ldc);
			if (k > 0 && alpha != 0.) {
				// the rows of op(A) and the columns of op(B) of the tile
				const double* A_tile = transpose_A ? A + (size_t)first_row * lda : A + first_row;
				const double* B_tile = transpose_B ? B + first_col : B + (size_t)first_col * ldb;
				GemmSequential(transpose_A, transpose_B, rows, cols, k, alpha, A_tile, lda, B_tile, ldb, C_tile, ldc);
			}
		}
	}

	void SyrkLowerBuiltin(int n, int k, double alpha, const double* A, int lda, double beta, double* C, int ldc) {
		const int num_tile_rows = (n + BUILTIN_TILE_SIZE - 1) / BUILTIN_TILE_SIZE;
		// the tiles (i, j) with j <= i, enumerated row by row
		const int num_tiles = num_tile_rows * (num_tile_rows + 1) / 2;
		const int num_threads = NumThreadsBuiltin((double)n * n * k, num_tiles);
#pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
		for (int tile = 0; tile < num_tiles; ++tile) {
			int i = 0;
			int j = tile;
			while (j > i) {
				j -= i + 1;
				++i;
			}
			const int first_row = i * BUILTIN_TILE_SIZE;
			const int first_col = j * BUILTIN_TILE_SIZE;
			const int rows = std::min(BUILTIN_TILE_SIZE, n - first_row);
			const int cols = std::min(BUILTIN_TILE_SIZE, n - first_col);
			double* C_tile = C + (size_t)first_col * ldc + first_row;
			if (i == j) {
				MapMat C_diag(C_tile, rows, rows, Eigen::OuterStride<>(ldc));
				if (beta == 0.) {
					C_diag.triangularView<Eigen::Lower>().setZero();
				}
				else if (beta != 1.) {
					C_diag.triangularView<Eigen::Lower>() *= beta;
				}
				if (k > 0 && alpha != 0.) {
					const ConstMapMat A_rows(A + first_row, rows, k, Eigen::OuterStride<>(lda));
					C_diag.selfadjointView<Eigen::Lower>().rankUpdate(A_rows, alpha);
				}
			}
			else {
				ScaleMatrix(rows, cols, beta, C_tile, ldc);
				if (k > 0 && alpha != 0.) {
					GemmSequential(false, true, rows, cols, k, alpha, A + first_row, lda, A + first_col, lda, C_tile, ldc);
				}
			}
		}
	}

	void TrsmRightLowerTransposeBuiltin(int m, int n, double alpha, const double* L, int ldl, double* B, int ldb) {
		const ConstMapMat L_map(L, n, n, Eigen::OuterStride<>(ldl));
		const int num_blocks = (m + BUILTIN_TILE_SIZE - 1) / BUILTIN_TILE_SIZE;
		const int num_threads = NumThreadsBuiltin((double)m * n * n, num_blocks);
#pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
		for (int b = 0; b < num_blocks; ++b) {
			const int first_row = b * BUILTIN_TILE_SIZE;
			MapMat B_block(B + first_row, std::min(BUILTIN_TILE_SIZE, m - first_row), n, Eigen::OuterStride<>(ldb));
			if (alpha == 0.) {
				B_block.setZero();
			}
			else {
				if (alpha != 1.) {
					B_block *= alpha;
				}
				L_map.triangularView<Eigen::Lower>().transpose().solveInPlace<Eigen::OnTheRight>(B_block);
			}
		}
	}

	bool CholeskyBLAS(double* A, int n) {
		// LAPACK requires a leading dimension of at least one, also for an empty matrix
		const int lda = std::max(n, 1);
		int info = 0;
		CallWithThreads((double)n * n * n / 3., [&]() {
			blas.dpotrf("L", &n, A, &lda, &info, 1);
		});
		CHECK(info >= 0);
		return info == 0;
	}

	bool CholeskyInverseBLAS(double* A, int n) {
		const int lda = std::max(n, 1);
		int info = 0;
		CallWithThreads(2. * n * n * n / 3., [&]() {
			blas.dpotri("L", &n, A, &lda, &info, 1);
		});
		CHECK(info >= 0);
		return info == 0;
	}

	void TriangularSolveBLAS(const double* L, int n, double* B, int num_cols, bool transpose) {
		const int lda = std::max(n, 1);
		const double one = 1.;
		const char* transa = transpose ? "T" : "N";
		CallWithThreads((double)n * n * num_cols, [&]() {
			blas.dtrsm("L", "L", transa, "N", &n, &num_cols, &one, L, &lda, B, &lda, 1, 1, 1, 1);
		});
	}

	void DgemmBLAS(const char* transa, const char* transb, const int* m, const int* n, const int* k,
		const double* alpha, const double* A, const int* lda, const double* B, const int* ldb,
		const double* beta, double* C, const int* ldc) {
		CallWithThreads(2. * (*m) * (*n) * (*k), [&]() {
			blas.dgemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 1, 1);
		});
	}

	void DgemvBLAS(const char* trans, const int* m, const int* n, const double* alpha, const double* A,
		const int* lda, const double* x, const int* incx, const double* beta, double* y, const int* incy) {
		CallWithThreads(2. * (*m) * (*n), [&]() {
			blas.dgemv(trans, m, n, alpha, A, lda, x, incx, beta, y, incy, 1);
		});
	}

	void DsyrkBLAS(const char* uplo, const char* trans, const int* n, const int* k, const double* alpha,
		const double* A, const int* lda, const double* beta, double* C, const int* ldc) {
		CallWithThreads((double)(*n) * (*n) * (*k), [&]() {
			blas.dsyrk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc, 1, 1);
		});
	}

	void DtrsmBLAS(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
		const int* n, const double* alpha, const double* A, const int* lda, double* B, const int* ldb) {
		// the triangular matrix is m x m if it is on the left and n x n otherwise
		const bool left = (*side == 'L' || *side == 'l');
		const double flops = left ? (double)(*m) * (*m) * (*n) : (double)(*m) * (*n) * (*n);
		CallWithThreads(flops, [&]() {
			blas.dtrsm(side, uplo, transa, diag, m, n, alpha, A, lda, B, ldb, 1, 1, 1, 1);
		});
	}

	void DtrsvBLAS(const char* uplo, const char* trans, const char* diag, const int* n, const double* A,
		const int* lda, double* x, const int* incx) {
		CallWithThreads((double)(*n) * (*n), [&]() {
			blas.dtrsv(uplo, trans, diag, n, A, lda, x, incx, 1, 1, 1);
		});
	}

	void DpotrfBLAS(const char* uplo, const int* n, double* A, const int* lda, int* info) {
		CallWithThreads((double)(*n) * (*n) * (*n) / 3., [&]() {
			blas.dpotrf(uplo, n, A, lda, info, 1);
		});
	}

}  // namespace GPBoost
