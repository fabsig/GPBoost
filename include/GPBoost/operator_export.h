/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_OPERATOR_EXPORT_H_
#define GPB_OPERATOR_EXPORT_H_

/*!
* Export of the operands of linear solves and factorizations to files, so that stand-alone benchmarks (e.g., of GPU
*	solvers) can use the matrices of an actual fit. Compiled only with the definition GPBOOST_PHASE_TIMERS (CMake option
*	USE_PHASE_TIMERS) and active only if the environment variable GPBOOST_EXPORT_DIR is set. The k-th call of an export
*	point, with k given by GPBOOST_EXPORT_CALL (default 1), writes into the directory <GPBOOST_EXPORT_DIR>/<point>_call<k>.
*
*	Binary files, little-endian:
*		dense matrix (column-major; a vector is an n x 1 matrix): "GPBD", int64 rows, int64 cols, rows * cols doubles
*		sparse matrix (compressed): "GPBS", int32 row_major, int64 rows, int64 cols, int64 nnz,
*			int64 outer index (outer size + 1 entries), int32 inner indices (nnz entries), nnz doubles
*		integer matrix (row-major, rows padded with -1): "GPBI", int64 rows, int64 cols, rows * cols int32
*	Scalars and strings are lines "key=value" of meta.txt.
*/
#ifdef GPBOOST_PHASE_TIMERS

#include <GPBoost/type_defs.h>
#include <GPBoost/CG_utils.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace GPBoost {

	namespace OperatorExport {

		/*!
		* \brief Directory for the current call of an export point, or an empty string if this call is not exported
		* \param point Name of the export point
		*/
		inline std::string DirectoryForCall(const std::string& point) {
			const char* dir = std::getenv("GPBOOST_EXPORT_DIR");
			if (dir == nullptr) {
				return "";
			}
			const char* call_env = std::getenv("GPBOOST_EXPORT_CALL");
			const int call_to_export = (call_env == nullptr) ? 1 : std::atoi(call_env);
			static std::mutex mutex;
			static std::map<std::string, int> num_calls;
			int call;
			{
				std::lock_guard<std::mutex> lock(mutex);
				call = ++num_calls[point];
			}
			if (call != call_to_export) {
				return "";
			}
			const std::string path = std::string(dir) + "/" + point + "_call" + std::to_string(call);
			std::filesystem::create_directories(path);
			return path;
		}

		template <typename T>
		void WriteValue(std::ofstream& f, T value) {
			f.write(reinterpret_cast<const char*>(&value), sizeof(T));
		}

		inline void WriteDense(const std::string& file, const den_mat_t& M) {
			std::ofstream f(file, std::ios::binary);
			f.write("GPBD", 4);
			WriteValue<int64_t>(f, M.rows());
			WriteValue<int64_t>(f, M.cols());
			f.write(reinterpret_cast<const char*>(M.data()), sizeof(double) * M.size());
		}

		inline void WriteVector(const std::string& file, const vec_t& v) {
			std::ofstream f(file, std::ios::binary);
			f.write("GPBD", 4);
			WriteValue<int64_t>(f, v.size());
			WriteValue<int64_t>(f, 1);
			f.write(reinterpret_cast<const char*>(v.data()), sizeof(double) * v.size());
		}

		template <class T_sp>
		void WriteSparse(const std::string& file, const T_sp& M) {
			T_sp compressed;
			const T_sp* A = &M;
			if (!M.isCompressed()) {
				compressed = M;
				compressed.makeCompressed();
				A = &compressed;
			}
			std::ofstream f(file, std::ios::binary);
			f.write("GPBS", 4);
			WriteValue<int32_t>(f, T_sp::IsRowMajor ? 1 : 0);
			WriteValue<int64_t>(f, A->rows());
			WriteValue<int64_t>(f, A->cols());
			WriteValue<int64_t>(f, A->nonZeros());
			for (Eigen::Index k = 0; k <= A->outerSize(); ++k) {
				WriteValue<int64_t>(f, A->outerIndexPtr()[k]);
			}
			f.write(reinterpret_cast<const char*>(A->innerIndexPtr()), sizeof(int32_t) * A->nonZeros());
			f.write(reinterpret_cast<const char*>(A->valuePtr()), sizeof(double) * A->nonZeros());
		}

		/*! \brief Rows of indices of different lengths, e.g., the nearest neighbors of the Vecchia approximation */
		inline void WriteIndices(const std::string& file, const std::vector<std::vector<int>>& indices) {
			size_t num_cols = 0;
			for (const auto& row : indices) {
				num_cols = std::max(num_cols, row.size());
			}
			std::ofstream f(file, std::ios::binary);
			f.write("GPBI", 4);
			WriteValue<int64_t>(f, (int64_t)indices.size());
			WriteValue<int64_t>(f, (int64_t)num_cols);
			std::vector<int32_t> padded(num_cols);
			for (const auto& row : indices) {
				std::fill(padded.begin(), padded.end(), -1);
				std::copy(row.begin(), row.end(), padded.begin());
				f.write(reinterpret_cast<const char*>(padded.data()), sizeof(int32_t) * num_cols);
			}
		}

		/*! \brief Lines "key=value" of meta.txt */
		class Meta {
		public:
			explicit Meta(const std::string& dir) : f_(dir + "/meta.txt") {
				f_ << std::setprecision(17);
			}
			template <typename T>
			void Add(const std::string& key, const T& value) {
				f_ << key << "=" << value << "\n";
			}
		private:
			std::ofstream f_;
		};

		/*! \brief Sparse matrix that is factorized, e.g., Sigma^-1 + W */
		template <class T_sp>
		void ExportSparseMatrix(const std::string& point, const T_sp& M) {
			const std::string dir = DirectoryForCall(point);
			if (dir.empty()) {
				return;
			}
			WriteSparse(dir + "/matrix.bin", M);
			Meta meta(dir);
			meta.Add("rows", M.rows());
			meta.Add("nnz", M.nonZeros());
		}

		/*!
		* \brief Operands and results of CGVecchiaLaplaceVec (one right-hand side, 'u_init' is the initial solution) or
		*		CGTridiagVecchiaLaplace (several right-hand sides), see CG_utils.h
		*/
		inline void ExportCGVecchiaLaplace(const std::string& point,
			const vec_t& diag_W,
			const sp_mat_rm_t& B_rm,
			const sp_mat_rm_t& B_t_D_inv_rm,
			const vec_t& D_inv_diag,
			const den_mat_t& rhs,
			const vec_t* u_init,
			const string_t& cg_preconditioner_type,
			const sp_mat_rm_t& D_inv_plus_W_B_rm,
			const sp_mat_rm_t& L_SigmaI_plus_W_rm,
			int max_num_it,
			double delta_conv,
			const CGConvergenceParams& convergence_params,
			int num_cg_steps,
			bool NA_or_Inf_found,
			double log_det_Sigma_W_plus_I) {
			const std::string dir = DirectoryForCall(point);
			if (dir.empty()) {
				return;
			}
			WriteVector(dir + "/diag_W.bin", diag_W);
			WriteSparse(dir + "/B.bin", B_rm);
			WriteSparse(dir + "/B_t_D_inv.bin", B_t_D_inv_rm);
			WriteVector(dir + "/D_inv.bin", D_inv_diag);
			WriteDense(dir + "/rhs.bin", rhs);
			if (u_init != nullptr) {
				WriteVector(dir + "/u_init.bin", *u_init);
			}
			if (cg_preconditioner_type == "vadu") {
				WriteSparse(dir + "/D_inv_plus_W_B.bin", D_inv_plus_W_B_rm);
			}
			else if (cg_preconditioner_type == "incomplete_cholesky") {
				WriteSparse(dir + "/L_SigmaI_plus_W.bin", L_SigmaI_plus_W_rm);
			}
			Meta meta(dir);
			meta.Add("preconditioner", cg_preconditioner_type);
			meta.Add("max_num_it", max_num_it);
			meta.Add("delta_conv", delta_conv);
			meta.Add("criterion", convergence_params.criterion);
			meta.Add("rel_tol", convergence_params.rel_tol);
			meta.Add("abs_tol", convergence_params.abs_tol);
			meta.Add("multi_rhs_convergence", convergence_params.multi_rhs_convergence);
			meta.Add("num_cg_steps", num_cg_steps);
			meta.Add("NA_or_Inf_found", NA_or_Inf_found ? 1 : 0);
			meta.Add("log_det_Sigma_W_plus_I", log_det_Sigma_W_plus_I);
		}

		/*!
		* \brief Inputs and results of CalcCovFactorGradientVecchia: coordinates and covariance parameters of the (first) Gaussian
		*		process, nearest neighbors, B, D^-1, and, if calculated, the derivatives of B and D
		*/
		inline void ExportVecchiaFactor(const std::string& point,
			const den_mat_t& coords,
			const vec_t& cov_pars,
			const std::vector<std::vector<int>>& nearest_neighbors,
			const sp_mat_t& B,
			const sp_mat_t& D_inv,
			const std::vector<sp_mat_t>& B_grad,
			const std::vector<sp_mat_t>& D_grad,
			bool calc_cov_factor,
			bool calc_gradient,
			bool transf_scale,
			double nugget_var) {
			const std::string dir = DirectoryForCall(point);
			if (dir.empty()) {
				return;
			}
			WriteDense(dir + "/coords.bin", coords);
			WriteVector(dir + "/cov_pars.bin", cov_pars);
			WriteIndices(dir + "/nearest_neighbors.bin", nearest_neighbors);
			if (calc_cov_factor) {
				WriteSparse(dir + "/B.bin", B);
				WriteVector(dir + "/D_inv.bin", D_inv.diagonal());
			}
			if (calc_gradient) {
				for (size_t j = 0; j < B_grad.size(); ++j) {
					WriteSparse(dir + "/B_grad_" + std::to_string(j) + ".bin", B_grad[j]);
					WriteVector(dir + "/D_grad_" + std::to_string(j) + ".bin", D_grad[j].diagonal());
				}
			}
			Meta meta(dir);
			meta.Add("calc_cov_factor", calc_cov_factor ? 1 : 0);
			meta.Add("calc_gradient", calc_gradient ? 1 : 0);
			meta.Add("transf_scale", transf_scale ? 1 : 0);
			meta.Add("nugget_var", nugget_var);
			meta.Add("num_gradients", B_grad.size());
		}

	}  // namespace OperatorExport

}  // namespace GPBoost

#define GPB_EXPORT_SPARSE_MATRIX(point, M) GPBoost::OperatorExport::ExportSparseMatrix(point, M)

#else

#define GPB_EXPORT_SPARSE_MATRIX(point, M) static_cast<void>(0)

#endif  // GPBOOST_PHASE_TIMERS

#endif  // GPB_OPERATOR_EXPORT_H_
