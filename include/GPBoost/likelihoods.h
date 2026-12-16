/*!
* This file is part of GPBoost a C++ library for combining
*   boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 - 2026 Fabio Sigrist, Tim Gyger, and Pascal Kuendig. All rights reserved.
* 
* 
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*
* 
* Iterative methods (matrix_inversion_method_ == "iterative") are based on the following references:
*	- Kündig and Sigrist, 2025, "Scalable Krylov Subspace Methods for Generalized Mixed Effects Models with Crossed Random Effects", https://arxiv.org/abs/2505.09552
*	- Gyger, Furrer, and Sigrist, SIAM/ASA JUQ 2026, "Iterative Methods for Full-Scale Gaussian Process Approximations for Large Spatial Data", https://epubs.siam.org/doi/full/10.1137/25M1731320
* 
*  EXPLANATIONS ON PARAMETERIZATIONS USED
*
*  The following notation is used below:
*		- location_par = random + fixed effects
*
* For a "gamma" likelihood, the following density is used:
*   f(y) = lambda^gamma / Gamma(gamma) * y^(gamma - 1) * exp(-lambda * y)
*       - mu = mean(y) = exp(location_par), lambda = gamma / mu, gamma \in (0,\infty) (= aux_pars_[0])
*		- Note: var(y) = mu^2 / gamma, lambda = rate, gamma = shape
*
* The "*_varying_shape" gamma likelihoods use the same gamma density, but the shape is modeled by an additional
*	fixed-effects-only location parameter block instead of by the auxiliary parameter "shape":
*   f(y) = lambda_i^k_i / Gamma(k_i) * y^(k_i - 1) * exp(-lambda_i * y),  lambda_i = k_i / mu_i
*       - mu_i = exp(eta_i) (block 0 = random + fixed effects), k_i = exp(loc_shape_i) (last block, i.e. log(k_i) = loc_shape_i)
*       - log(mu) = random + fixed effects; log(shape) = fixed effects only (linear predictor or GPBoost algorithm)
*       - Note: the block parametrizes the shape (not the dispersion 1 / shape), matching the auxiliary parameter "shape"
*         of the constant-shape variants; var(y) = mu_i^2 / k_i, so the shape also governs the (relative) dispersion
*       - "gamma_varying_shape" (no auxiliary parameter, 2 blocks: eta, log(shape)),
*         "hurdle_gamma_varying_shape" (aux: p0; 2 blocks: eta, log(shape)),
*         "hurdle_regression_gamma_varying_shape" (no auxiliary parameter, 3 blocks: eta, structural-zero logit, log(shape))
*
* For "tweedie" and "tweedie_fixed_p", Y follows a compound Poisson--Gamma Tweedie law:
*       - mu = exp(location_par), Var(Y | location_par) = phi * mu^p, 1.001 < p < 1.999
*       - aux_pars_[0] = phi; aux_pars_[1] is a positive transformed power for "tweedie"
*         and the fixed power on its original scale for "tweedie_fixed_p"
*   The Tweedie variants below use the same mean model and the same power parameterization:
*       - "tweedie_joint" (and "tweedie_joint_fixed_p"): the number of events N_i (first column of 'additional_likelihood_data')
*         is observed in addition to Y_i, and the joint density of (Y_i, N_i) of the compound Poisson--Gamma representation
*         N_i ~ Poisson(lambda_i), lambda_i = mu_i^(2-p) / (phi_i * (2-p)), Y_i | N_i = n ~ Gamma(n * (2-p) / (p-1), scale = phi_i * (p-1) * mu_i^(p-1))
*         is used instead of the marginal density of Y_i (Jorgensen and de Souza, 1994, Scandinavian Actuarial Journal).
*         This density is the n-th term of the series of the Tweedie normalizer times the location-dependent part of the
*         marginal density, so the derivatives wrt eta are the same as for "tweedie" and N only enters the derivatives wrt phi and p
*       - "tweedie_varying_dispersion" (and "tweedie_varying_dispersion_fixed_p", "tweedie_joint_varying_dispersion",
*         "tweedie_joint_varying_dispersion_fixed_p"): phi_i = exp(zeta_i) is modeled by a second, fixed-effects-only location
*         parameter block (zeta = log(phi)), and the power is the only auxiliary parameter (aux_pars_[0])
*
* For a "lognormal" likelihood, the following density is used:
*   f(y) = 1 / ( y * sqrt(2*pi*sigma2) ) * exp( - ( log(y) - (eta - 0.5*sigma2) )^2 / (2*sigma2) ),  for y > 0
*       - mu = mean(y) = exp(location_par) = exp(eta)
*       - mean(log(y)) = eta - 0.5*sigma2,  var(log(y)) = sigma2 = \in (0,\infty) (= aux_pars_[0])
*       - Note: var(y) = (exp(sigma2) - 1) * mu^2
*
* For a student "t" likelihood, the following density is used:
*   f(y) = Gamma((nu+1)/2) / sigma / sqrt(pi) / sqrt(nu) / Gamma(nu/2) * (1 + (y - mu)^2/nu/sigma^2)^(-(nu+1)/2)
*       - mu = location_par, sigma \in (0,\infty) (= aux_pars_[0]), nu \in (0,\infty) (= aux_pars_[1])
*		- Note: sigma = scale, nu = degrees of freedom
*
* For a "beta" likelihood, the following parametrization of Ferrari and Cribari-Neto (2004) is used:
*	f(y) = Gamma(mu*phi) / Gamma((1−mu)*phi) / Gamma(phi) * ​y^(mu*phi−1) * (1−y)^((1−mu)*phi−1)
*		- mu = mean(y) = 1 / (1 + exp(-location_par)), phi \in (0,\infty) (= aux_pars_[0])
*		- Note: phi = precision
*
* For a "poisson" likelihood, the following density is used:
*   f(y) = mu^y * exp(-mu) / Gamma(y)
*       - mu = mean(y) = exp(location_par)
*       - Note: var(y) = mu
*
* For a "negative_binomial" likelihood, the following density is used:
*   f(y) = Gamma(y + r) / Gamma(y + 1) / Gamma(r) * (1 - p)^y * p^r
*       - mu = mean(y) = exp(location_par), p = r / (mu + r), r \in (0,\infty) (= aux_pars_[0])
*       - Note: var(y) = mu * (mu + r) / r, p = success probability, r = shape (aka size, theta, or "number of successes")
*
* For a "negative_binomial_1" likelihood, the following density is used:
*   f(y) = Gamma(y + r) / Gamma(y + 1) / Gamma(r) * (1 - p)^y * p^r
*       - mu = mean(y) = exp(location_par), r = mu / phi, p = 1 / (1 + phi), phi \in (0,\infty) (= aux_pars_[0])
*       - Note: var(y) = mu * (1 + phi), p = success probability, r = shape, phi = dispersion
*
* For a "tweedie" (compound Poisson-gamma, 1 < p < 2) likelihood, the following density is used:
*   f(y) = a(y,phi,p) * exp( ( y * mu^(1-p)/(1-p) - mu^(2-p)/(2-p) ) / phi ),  with a point mass P(Y=0) = exp(-mu^(2-p)/(phi*(2-p)))
*       - mu = mean(y) = exp(location_par), phi \in (0,\infty) (= aux_pars_[0], dispersion), p \in (1,2) (= aux_pars_[1], variance power)
*       - Note: var(y) = phi * mu^p. "tweedie_fixed_p" fixes p (given via 'likelihood_additional_param') and estimates only phi
*
* For a "beta-binomial" likelihood, the following density is used:
*	f(y) = C(n, y * n) * Beta(y * n + mu * phi, n - y * n + (1-mu) * phi) / Beta(mu * phi, (1-mu) * phi)
*		- y = (number of successes) / (number of trials), n = number of trials
*		- mu = mean(p) = 1 / (1 + exp(-location_par)), phi \in (0,\infty) (= aux_pars_[0])
*		- Note: phi = precision
*
* For a "hurdle_gamma" likelihood, the following density is used:
*   f(y) = p0 * 1_{y=0} + (1-p0) * 1_{y>0} * lambda^gamma / Gamma(gamma) * y^(gamma - 1) * exp(-lambda * y)
*       - mu = mean(y | y > 0) = exp(location_par), lambda = gamma / mu, gamma \in (0,\infty) (= aux_pars_[0]), p0 \in (0,1) (= aux_pars_[1] / (aux_pars_[1] + 1) )
*		- Note: lambda = rate, gamma = shape, p0 = zero-inflation probability
*
* The "hurdle_<base>" likelihoods generalize "hurdle_gamma" to other positive-continuous bases (two-part density: point
*	mass p0 at y=0, base density on y>0; exp(location_par) = base mean or GPD scale): "hurdle_lognormal" (aux: log_variance,
*	p0) and the extreme-value bases "hurdle_gpd" / "hurdle_egpd_power" / "hurdle_egpd_power_mixture" / "hurdle_egpd_beta" /
*	"hurdle_egpd_power_beta" (same aux parameters as the gpd/egpd likelihood below, plus p0).
*
* The "zero_inflated_<base>" count likelihoods (the base can itself generate zeros) use:
*   f(y) = p0 * 1_{y=0} + (1-p0) * f_base(y),   mu = mean of base = exp(location_par),   E(y) = (1-p0)*mu
*       - "zero_inflated_poisson" (aux: p0), "zero_inflated_negative_binomial" (NB2; aux: shape, p0),
*         "zero_inflated_negative_binomial_1" (NB1; aux: dispersion, p0)
*       - The unsuffixed name defaults to combined Fisher-Laplace: exact score and (quasi-)Fisher curvature for mode finding,
*         followed by the observed-Hessian determinant and its derivatives. "_laplace" uses observed curvature throughout;
*         "_fisher_laplace" uses (quasi-)Fisher curvature throughout.
*
* The "hurdle_regression_<base>" and "zero_inflated_regression_<base>" variants replace the constant p0 by a logistic
*	regression pi_i = 1 / (1 + exp(-x_i'alpha)) on a second, fixed-effects-only location-parameter block (zeta = X*alpha); the
*	response predictor (eta) carries the random effects, the structural-zero predictor (zeta) does not.
*
* For the "gpd" and "egpd_*" (generalized / extended generalized Pareto) likelihoods (positive, heavy-tailed):
*   the base is a GPD with density h(y) = 1/sigma * (1 + xi*y/sigma)^(-1/xi - 1), sigma = exp(location_par) (scale),
*   xi = tail shape (= aux "shape"; the mean exists only for xi < 1). The extended families compose a carrier CDF G on [0,1]
*   with the GPD CDF H via f(y) = G'(H(y)) * h(y), adding lower-tail flexibility:
*       - "gpd": G(u) = u (aux: shape);   "egpd_power": G(u) = u^kappa (aux: shape, kappa)
*       - "egpd_power_mixture": G(u) = p*u^kappa1 + (1-p)*u^(kappa1+delta_kappa) (aux: shape, kappa1, delta_kappa, p)
*       - "egpd_beta": incomplete-Beta-type carrier with shape delta (aux: shape, delta)
*       - "egpd_power_beta": power-composed Beta carrier (aux: shape, delta, kappa)
*
* For a "zero_censored_power_transformed_normal" likelihood, the following density is used:
*   f(y) = Phi(a_0) * 1_{y=0} + 1_{y>0} * 1 / sigma * phi((y^(1/lambda) - mu) / sigma) * 1 / lambda * y^(1/lambda - 1)
*       - mu = location_par, a_0 = -mu / sigma, sigma \in (0,\infty) (= aux_pars_[0]), lambda \in (0,\infty) (= aux_pars_[1])
*		- Phi() and phi() denote the standard normal cumulative distribution and density functions
*		- This corresponds to the model Y = max(0,X)^lambda, X ~ N(mu, sigma^2)
*
* For a "zero_censored_power_transformed_normal_heteroscedastic" likelihood, the same density is used, but sigma varies
*	across observations and is modeled by a second location parameter block instead of by an auxiliary parameter:
*   f(y) = Phi(a_0) * 1_{y=0} + 1_{y>0} * 1 / sigma * phi((y^(1/lambda) - mu) / sigma) * 1 / lambda * y^(1/lambda - 1)
*       - mu = location_par (first block), sigma = exp(location_par2) (second block, i.e., log(sigma) = location_par2),
*         a_0 = -mu / sigma, lambda \in (0,\infty) (= aux_pars_[0], the only auxiliary parameter)
*       - mu = random + fixed effects; log(sigma) = fixed effects only (covariates and / or the GPBoost tree-boosting
*         algorithm; no random effects / GPs for the standard deviation)
*       - Note: the second block parametrizes the standard deviation sigma (not the variance sigma^2), matching the
*         auxiliary parameter "sigma" of the homoscedastic variant above
*
* For a "asymmetric_laplace" (aka "quantile_regression") likelihood, the following density is used:
*	f(y) = q * (1-q) * exp((y - location_par) * (I_{y < location_par} - q)
*		- q = quantile, location_par = random + fixed effects
*		- The default approximation is Fisher-Laplace (Fisher information for both mode finding and determinant evaluation)
*		- Enable triangular-kernel curvature with the suffix "_triangular_kernel_curvature" or "_tkc"
* 
* For a "zoctn" likelihood (censored logit-transformed normal) (Qiang and Sigrist, 2026):
*   T ~ N(mu, sigma^2), W = max(min(T,1),0), Y = g(W), g(x) = expit(a + b * logit(x)),  x in (0,1),  a \in R, b > 0
*		- mu = location_par, sigma in (0,inf) (= aux_pars_[0]), a in (-inf,inf) (= log(aux_pars_[1])), b in (0,inf) (= aux_pars_[2])
*		- expit(t) = 1 / (1 + exp(-t)), logit(u) = log(u) - log(1-u)
*   The resulting distribution of Y is a mixture:
*     P(Y=0) = P(Z<=0) = Phi(-mu/sigma)
*     P(Y=1) = P(Z>=1) = 1 - Phi((1-mu)/sigma) = Phi(-(1-mu)/sigma)
*     For 0<y<1, let x = g^{-1}(y) = expit((logit(y) - a)/b). Then the density is
*       f_Y(y) = (1/sigma) * phi((x - mu)/sigma) * x(1-x) / (b * y(1-y)), where Phi and phi are standard normal CDF and PDF
*
* For a "zero_one_censored_transformed_beta" likelihood (Kosmidis and Zeileis, 2025):
*    P(Y = 0)   = F_B( t0 ; a, b ),     t0 = u / (1 + 2u)
*    f_Y(y)     = f_B( t ; a, b ) / (1 + 2u)   for y in (0,1)
*    P(Y = 1)   = 1 - F_B( t1 ; a, b ), t1 = (1 + u) / (1 + 2u)
*        where f_B and F_B are the Beta(a, b) density and CDF, respectively
*    Parameters: aux_pars_[0] = phi > 0  (precision),  aux_pars_[1] = u > 0 (shift), a = mu * phi, b = (1 - mu) * phi, mu = 1 / (1 + exp(-location_par))
*
* For a "zero_one_censored_shifted_gamma" likelihood (Sigrist and Stahel, 2011):
*     p0 = P(Y=0) = P(Z <= xi) = G(k, xi/theta)
*     f(y | 0<y<1) = g(y+xi; k, theta) with g(z;k,theta) = z^(k-1)*exp(-z/theta)/(Gamma(k)*theta^k), z>0
*     p1 = P(Y=1) = P(Z >= 1+xi) = 1 - G(k, (1+xi)/theta)
*   Parameters:  aux_pars_[0] = k > 0 (shape), aux_pars_[1] = xi > 0 (shift), mu = exp(location_par), theta = mu/k
*
* For a "zero_censored_shifted_gamma" likelihood, the same shifted gamma model is used but with censoring at 0 only,
*	i.e. Y = max(Z - xi, 0) with Z ~ Gamma(k, theta). This gives a point mass at zero and a continuous positive component:
*     p0 = P(Y=0) = P(Z <= xi) = G(k, xi/theta)
*     f(y) = g(y+xi; k, theta) for y > 0, with g(z;k,theta) = z^(k-1)*exp(-z/theta)/(Gamma(k)*theta^k), z>0
*   Parameters:  aux_pars_[0] = k > 0 (shape), aux_pars_[1] = xi > 0 (shift), mu = exp(location_par), theta = mu/k
*
* For a "zero_censored_shifted_gamma_varying_shape" likelihood, the same density is used, but the shape varies across
*	observations and is modeled by a second location parameter block instead of by the auxiliary parameter "shape":
*       - mu = exp(location_par) (first block), k = exp(location_par2) (second block, i.e., log(shape) = location_par2),
*         theta = mu / k, xi > 0 (= aux_pars_[0], the only auxiliary parameter)
*       - log(mu) = random + fixed effects; log(k) = fixed effects only (covariates and / or the GPBoost tree-boosting
*         algorithm; no random effects / GPs for the shape)
*
* For a "gaussian_heteroscedastic" likelihood, the following density is used:
*   f(y) = 1 / sqrt(2*pi*sigma2) * exp( -(y - mu)^2 / (2*sigma2) )
*       - mu = location_par (first block), sigma2 = exp(location_par2) (second block, i.e., log(sigma2) = location_par2)
*       - mu = random + fixed effects; log(sigma2) = fixed effects only (covariates and / or the GPBoost tree-boosting
*         algorithm; no random effects / GPs for the variance)
*       - Fisher-Laplace is the default and currently the only implemented approximation for both Gaussian heteroscedastic likelihoods
*
*/
#ifndef GPB_LIKELIHOODS_
#define GPB_LIKELIHOODS_

#define _USE_MATH_DEFINES // for M_SQRT1_2 and M_PI
#include <cmath>
#include <limits>

#include <GPBoost/type_defs.h>
#include <GPBoost/sparse_matrix_utils.h>
#include <GPBoost/DF_utils.h>
#include <GPBoost/utils.h>
#include <GPBoost/CG_utils.h>
#include <GPBoost/CG_utils_gpu.h>
#include <GPBoost/gpu_operation_counts.h>
#include <GPBoost/cuda_sparse_cholesky.h>
#include <GPBoost/phase_timer.h>
#include <GPBoost/operator_export.h>
#include <GPBoost/tweedie_utils.h>
#include <GPBoost/egpd_utils.h>

#include <string>
#include <set>
#include <vector>
#include <algorithm>
#include <functional>

// used in 'DetermineGroupsOrderedMode_Inner()'
// can lead to compiler crashes on some compilers
//#if __has_include(<execution>) && defined(__cpp_lib_execution)
//#  include <execution>
//#  if !defined(_LIBCPP_VERSION)
//#    define HAS_PAR_UNSEQ 1
//#  endif
//#endif
//#ifndef HAS_PAR_UNSEQ
//#  define HAS_PAR_UNSEQ 0
//#endif
//#if HAS_PAR_UNSEQ
//#  define EXEC_POLICY std::execution::par_unseq
//#elif defined(__cpp_lib_execution)
//#  define EXEC_POLICY std::execution::par
//#endif
#include <atomic>
#include <numeric>

#include <LightGBM/utils/log.h>
using LightGBM::Log;
#include <LightGBM/meta.h>
using LightGBM::label_t;

//Mathematical constants usually defined in cmath
#ifndef M_SQRT2
#define M_SQRT2      1.414213562373095048801688724209698079 //sqrt(2)
#endif

#include <chrono>  // only for debugging
#include <thread> // only for debugging

namespace GPBoost {

	// Forward declaration
	template<typename T_mat, typename T_chol>
	class REModelTemplate;

	/*! \brief M X for a sparse matrix M, in parallel over the columns of X */
	inline void MultiplyColumnsInParallel(const sp_mat_rm_t& M,
		const Eigen::Ref<const den_mat_t>& X,
		den_mat_t& M_X) {
		M_X.resize(M.rows(), X.cols());
#pragma omp parallel for schedule(static)
		for (int i = 0; i < (int)X.cols(); ++i) {
			M_X.col(i) = M * X.col(i);
		}
	}

	/*!
	* \brief Derivative of the precision matrix Sigma^-1 = B^T D^-1 B of a Vecchia approximation with respect to a covariance
	*		parameter, dSigma^-1 = B_grad^T D^-1 B + B^T D^-1 B_grad - B^T D^-1 D_grad D^-1 B, applied without forming it as a sparse
	*		matrix, whose sparsity pattern is that of B^T B. The stochastic trace estimators only need B and B_grad times their
	*		blocks of vectors. For a parameter that scales the covariance matrix, B_grad = 0 and D_grad = D on the block of the
	*		random effects that it scales
	*/
	class VecchiaPrecisionDerivative {
	public:
		/*!
		* \param B_rm Matrix B (row-major)
		* \param D_inv Diagonal of D^-1
		* \param B_grad Derivative of B, nullptr if it is zero
		* \param D_inv_D_grad_D_inv Diagonal of D^-1 D_grad D^-1
		*/
		VecchiaPrecisionDerivative(const sp_mat_rm_t& B_rm,
			const vec_t& D_inv,
			const sp_mat_t* B_grad,
			const vec_t& D_inv_D_grad_D_inv)
			: B_rm_(B_rm), D_inv_(D_inv), has_B_grad_(B_grad != nullptr), D_inv_D_grad_D_inv_(D_inv_D_grad_D_inv) {
			if (has_B_grad_) {
				B_grad_rm_ = sp_mat_rm_t(*B_grad);
			}
		}

		/*! \brief Diagonal of D^-1 D_grad D^-1 */
		const vec_t& DInvDGradDInv() const {
			return D_inv_D_grad_D_inv_;
		}

		/*! \brief dSigma^-1 x */
		vec_t Apply(const vec_t& x) const {
			const vec_t B_x = B_rm_ * x;
			vec_t D_inv_B_grad_x_minus_D_grad_term = -D_inv_D_grad_D_inv_.cwiseProduct(B_x);
			if (!has_B_grad_) {
				return B_rm_.transpose() * D_inv_B_grad_x_minus_D_grad_term;
			}
			D_inv_B_grad_x_minus_D_grad_term += D_inv_.cwiseProduct(B_grad_rm_ * x);
			vec_t result = B_grad_rm_.transpose() * D_inv_.cwiseProduct(B_x);
			result += B_rm_.transpose() * D_inv_B_grad_x_minus_D_grad_term;
			return result;
		}

		/*! \brief B_grad X, not calculated if B_grad is zero */
		void MultiplyBGrad(const Eigen::Ref<const den_mat_t>& X,
			den_mat_t& B_grad_X) const {
			if (has_B_grad_) {
				MultiplyColumnsInParallel(B_grad_rm_, X, B_grad_X);
			}
		}

		/*! \brief y_i^T dSigma^-1 x_i for the columns x_i of X and y_i of Y, given B Y, B_grad Y, B X, and B_grad X (see 'MultiplyBGrad()') */
		vec_t BilinearForms(const den_mat_t& B_Y,
			const den_mat_t& B_grad_Y,
			const den_mat_t& B_X,
			const den_mat_t& B_grad_X) const {
			vec_t forms(B_X.cols());
#pragma omp parallel for schedule(static)
			for (int i = 0; i < (int)B_X.cols(); ++i) {
				forms[i] = -B_Y.col(i).cwiseProduct(D_inv_D_grad_D_inv_).dot(B_X.col(i));
				if (has_B_grad_) {
					forms[i] += B_grad_Y.col(i).cwiseProduct(D_inv_).dot(B_X.col(i)) + B_Y.col(i).cwiseProduct(D_inv_).dot(B_grad_X.col(i));
				}
			}
			return forms;
		}

		/*!
		* \brief x_i^T dP x_i for the columns x_i of X and the derivative dP = B_grad^T (D^-1 + W) B + B^T (D^-1 + W) B_grad - B^T D^-1 D_grad D^-1 B
		*		of P = B^T (D^-1 + W) B, given B X and B_grad X (see 'MultiplyBGrad()')
		*/
		vec_t PreconditionerQuadraticForms(const den_mat_t& B_X,
			const den_mat_t& B_grad_X,
			const vec_t& W) const {
			vec_t forms(B_X.cols());
#pragma omp parallel for schedule(static)
			for (int i = 0; i < (int)B_X.cols(); ++i) {
				forms[i] = -B_X.col(i).cwiseProduct(D_inv_D_grad_D_inv_).dot(B_X.col(i));
				if (has_B_grad_) {
					forms[i] += 2. * B_grad_X.col(i).cwiseProduct(D_inv_ + W).dot(B_X.col(i));
				}
			}
			return forms;
		}

		/*!
		* \brief X^T dSigma^-1 X = M + M^T - (D^-1 B X)^T D_grad (D^-1 B X) with M = (B_grad X)^T D^-1 B X for a dense matrix X with
		*		many more rows than columns, given D^-1 B X
		*/
		void MultiplyFromBothSides(const den_mat_t& X,
			const den_mat_t& D_inv_B_X,
			bool GPU_use,
			den_mat_t& Xt_SigmaI_deriv_X) const {
			const vec_t D_grad = D_inv_D_grad_D_inv_.cwiseQuotient(D_inv_.cwiseProduct(D_inv_));
			den_mat_t D_grad_term;
			GPBoost::matmul_AtDA(D_inv_B_X, &D_grad, D_grad_term, GPU_use);
			if (!has_B_grad_) {
				Xt_SigmaI_deriv_X = -D_grad_term;
				return;
			}
			den_mat_t B_grad_X;
			MultiplyColumnsInParallel(B_grad_rm_, X, B_grad_X);
			den_mat_t M;
			GPBoost::matmul(B_grad_X.transpose(), D_inv_B_X, M, GPU_use);
			Xt_SigmaI_deriv_X = M + M.transpose() - D_grad_term;
		}

	private:
		const sp_mat_rm_t& B_rm_;
		const vec_t& D_inv_;
		const bool has_B_grad_;
		sp_mat_rm_t B_grad_rm_;
		const vec_t D_inv_D_grad_D_inv_;
	};

	/*!
	* \brief This class implements the likelihoods for the Gaussian proceses
	* The template parameters <T_mat, T_chol> can be <den_mat_t, chol_den_mat_t> , <sp_mat_t, chol_sp_mat_t>, <sp_mat_rm_t, chol_sp_mat_rm_t>
	*/
	template<typename T_mat, typename T_chol>
	class Likelihood {
	public:
		/*! \brief Constructor */
		Likelihood();

		/*!
		* \brief Constructor
		* \param type Type of likelihood
		* \param num_data Number of data points
		* \param num_re Number of random effects
		* \param has_SigmaI_mode Indicates whether the vector SigmaI_mode_ / a = (Z Sigma Zt)^-1 mode is used in the calculation of the mode or not
		* \param use_random_effects_indices_of_data If true, an incidendce matrix Z is used for duplicate locations and calculations are done on the random effects scale with the unique locations (only for Gaussian processes)
		* \param random_effects_indices_of_data Indices that indicate to which random effect every data point is related
		* \param Zt Transpose Z^T of random effects design matrix that relates latent random effects to observations/likelihoods (used only for multiple level grouped random effects)
		* \param additional_param Additional parameter for the likelihood which cannot be estimated (e.g., degrees of freedom for likelihood = "t")
		* \param has_weights True, if sample weights should be used
		* \param weights Sample weights
		* \param likelihood_learning_rate Likelihood learning rate for generalized Bayesian inference (only non-Gaussian likelihoods)
		* \param only_one_grouped_RE True if there are only a single level grouped random effects
		* \param iid_model True if this is an explicitly requested iid model
		* \param num_additional_likelihood_data Number of columns of 'additional_likelihood_data' (0 = none)
		* \param additional_likelihood_data Observation-level data that a likelihood requires in addition to the response variable
		*		(column-major, num_data x num_additional_likelihood_data), e.g., the number of events N for "tweedie_joint"
		*/
		Likelihood(string_t type,
			data_size_t num_data,
			data_size_t num_re,
			bool has_SigmaI_mode,
			bool use_random_effects_indices_of_data,
			const data_size_t* random_effects_indices_of_data,
			const sp_mat_t* Zt,
			double additional_param,
			bool has_weights,
			const double* weights,
			double likelihood_learning_rate,
			bool only_one_grouped_RE,
			bool iid_model,
			int num_additional_likelihood_data = 0,
			const double* additional_likelihood_data = nullptr) {
			num_data_ = num_data;
			string_t likelihood = type;
			likelihood = ParseLikelihoodAliasKinkClipping(likelihood);
			if (kink_cliping_) {
				Log::REInfo("kink_clipping activated");
			}
			likelihood = ParseLikelihoodAliasModeRefinement(likelihood);
			likelihood = ParseLikelihoodAliasVarianceCorrection(likelihood);
			likelihood = ParseLikelihoodAliasModeFindingMethod(likelihood);
			likelihood = ParseLikelihoodAliasApproximationType(likelihood);
			likelihood = ParseLikelihoodAliasEstimateAdditionalPars(likelihood);
			likelihood = ParseLikelihoodAlias(likelihood);
			if (SUPPORTED_LIKELIHOODS_.find(likelihood) == SUPPORTED_LIKELIHOODS_.end()) {
				Log::REFatal("Likelihood of type '%s' is not supported ", likelihood.c_str());
			}
			if (mode_refinement_ != ModeRefinement::kNone && likelihood != "asymmetric_laplace") {
				Log::REFatal("The '_ssn_alm' mode refinement is currently only supported for 'likelihood' = 'asymmetric_laplace' "
					"(aliases 'quantile' and 'quantile_regression'), found '%s'. The same holds for the '_admm_ssn_alm' and "
					"'_admm' variants ", likelihood.c_str());
			}
			if (LIKELIHOODS_ONLY_LAPLACE_.find(likelihood) != LIKELIHOODS_ONLY_LAPLACE_.end() && approximation_type_ != "laplace") {
				Log::REFatal("'approximation_type' = '%s' is not supported for 'likelihood' = '%s' ", approximation_type_.c_str(), likelihood.c_str());
			}
			if (use_fisher_for_mode_finding_) {
				if (LIKELIHOODS_SUPPORTS_FISHER_MODE_FINDING_.find(likelihood) == LIKELIHOODS_SUPPORTS_FISHER_MODE_FINDING_.end()) {
					Log::REFatal("The Fisher-Laplace approximation for mode finding is not supported for 'likelihood' = '%s' ", likelihood.c_str());
				}
			}
			likelihood_type_ = likelihood;
			CacheLikelihoodTypeDerivedQuantities();
			if (user_defined_approximation_type_ != "none") {
				approximation_type_ = user_defined_approximation_type_;
			}
			if (likelihood_type_ == "gpd") {
				aux_pars_ = { 0.5 };
				names_aux_pars_ = { "shape" };
				num_aux_pars_ = num_aux_pars_estim_ = 1;
			}
			else if (likelihood_type_ == "egpd_power") {
				aux_pars_ = { 0.5, 1. };
				names_aux_pars_ = { "shape", "kappa" };
				num_aux_pars_ = num_aux_pars_estim_ = 2;
				information_ll_can_be_negative_ = true;
			}
			else if (likelihood_type_ == "egpd_power_mixture") {
				aux_pars_ = { 0.5, 1., 1., 1. };
				names_aux_pars_ = { "shape", "kappa1", "delta_kappa", "p" };
				num_aux_pars_ = num_aux_pars_estim_ = 4;
				information_ll_can_be_negative_ = true;
			}
			else if (likelihood_type_ == "egpd_beta") {
				aux_pars_ = { 0.5, 1. };
				names_aux_pars_ = { "shape", "delta" };
				num_aux_pars_ = num_aux_pars_estim_ = 2;
			}
			else if (likelihood_type_ == "egpd_power_beta") {
				aux_pars_ = { 0.5, 1., 1. };
				names_aux_pars_ = { "shape", "delta", "kappa" };
				num_aux_pars_ = num_aux_pars_estim_ = 3;
				information_ll_can_be_negative_ = true;
			}
			else if (likelihood_type_ == "gamma") {
				aux_pars_ = { 1. };//shape parameter
				names_aux_pars_ = { "shape" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
			}//end "gamma"
			else if (IsGammaVaryingShape()) {
				// Gamma likelihoods for which log(shape) is an additional location parameter block related to fixed effects only
				//	(no random effects / GPs for the shape). The last block always carries log(shape); a hurdle regression
				//	additionally has the structural-zero logit in block 1
				if (likelihood_type_ == "hurdle_gamma_varying_shape") {
					aux_pars_ = { 1. };//transformed p0/(1-p0) (-> p0 = 0.5)
					names_aux_pars_ = { "p0" };
				}
				else {
					aux_pars_ = {};//"gamma_varying_shape" and "hurdle_regression_gamma_varying_shape" have no auxiliary parameter
					names_aux_pars_ = {};
				}
				num_aux_pars_ = (int)aux_pars_.size();
				num_aux_pars_estim_ = num_aux_pars_;
				num_sets_re_ = 1;
				num_sets_fixed_effects_ = (likelihood_type_ == "hurdle_regression_gamma_varying_shape") ? 3 : 2;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
				if (IsHurdleGammaVaryingShape()) {
					information_ll_can_be_exact_zero_ = true;
				}
			}//end gamma varying shape variants
			else if (IsTweedie()) {
				// The power is stored as a positive transformed parameter if it is estimated (1 corresponds to p = 1.5)
				//	and on its original scale if it is fixed
				double power_par = 1.;
				if (IsTweedieFixedPower()) {
					ValidateFixedTweediePower(additional_param);
					power_par = additional_param;
				}
				if (IsTweedieVaryingDispersion()) {
					// log(phi) is a second location parameter block related to fixed effects only
					aux_pars_ = { power_par };
					names_aux_pars_ = { "power" };
					num_aux_pars_ = 1;
					num_aux_pars_estim_ = IsTweedieFixedPower() ? 0 : 1;
					num_sets_re_ = 1;
					num_sets_fixed_effects_ = 2;
				}
				else {
					aux_pars_ = { 1., power_par };
					names_aux_pars_ = { "dispersion", "power" };
					num_aux_pars_ = 2;
					num_aux_pars_estim_ = IsTweedieFixedPower() ? 1 : 2;
				}
				information_ll_can_be_exact_zero_ = true;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}
			else if (likelihood_type_ == "negative_binomial") {
				aux_pars_ = { 1. };//shape parameter (aka size, theta, or "number of successes")
				names_aux_pars_ = { "shape" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
			}//end "negative_binomial"
			else if (likelihood_type_ == "negative_binomial_1") {
				aux_pars_ = { 0.5 };
				names_aux_pars_ = { "dispersion" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
				// NB1 has NO closed-form exact Fisher information wrt eta, so a QUASI-Fisher (GLM expected information mu/(1+phi))
				// is used. Default: use the quasi-Fisher only for MODE FINDING (positive -> stable, allows iterative mode finding)
				// but the observed HESSIAN for the DETERMINANT (marginal-likelihood approximation), since the quasi-Fisher is not
				// the true expected information ('combined'). Append '_laplace' (pure Hessian) or '_fisher_laplace' to override.
				if (user_defined_approximation_type_ == "none") {
					approximation_type_ = "laplace";
					if (!user_defined_mode_finding_approach_) use_fisher_for_mode_finding_ = true;
				}
				SetCountApproximationTypeFlags();
			}//end "negative_binomial_1"
			else if (likelihood_type_ == "zero_inflated_poisson") {
				// Zero-inflated Poisson (constant structural-zero probability).
				// aux_pars_[0] = transformed structural-zero odds A = p0 / (1 - p0)  (-> p0 = 0.5), optimized on log(A) = logit(p0)
				aux_pars_ = { 1. };
				names_aux_pars_ = { "p0" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
				// Default combined Fisher-Laplace: exact score and Fisher curvature for mode finding, observed Hessian for the determinant.
				if (user_defined_approximation_type_ == "none") {
					approximation_type_ = "laplace";
					if (!user_defined_mode_finding_approach_) use_fisher_for_mode_finding_ = true;
				}
				SetCountApproximationTypeFlags();
			}//end "zero_inflated_poisson"
			else if (likelihood_type_ == "zero_inflated_negative_binomial") {
				aux_pars_ = { 1., 1. };// shape (kappa), transformed p0/(1-p0) (-> p0 = 0.5)
				names_aux_pars_ = { "shape", "p0" };
				num_aux_pars_ = 2;
				num_aux_pars_estim_ = 2;
				// Default combined Fisher-Laplace: exact score and Fisher curvature for mode finding, observed Hessian for the determinant.
				if (user_defined_approximation_type_ == "none") {
					approximation_type_ = "laplace";
					if (!user_defined_mode_finding_approach_) use_fisher_for_mode_finding_ = true;
				}
				SetCountApproximationTypeFlags();
			}//end "zero_inflated_negative_binomial"
			else if (likelihood_type_ == "zero_inflated_negative_binomial_1") {
				aux_pars_ = { 0.5, 1. };// dispersion (phi), transformed p0/(1-p0) (-> p0 = 0.5)
				names_aux_pars_ = { "dispersion", "p0" };
				num_aux_pars_ = 2;
				num_aux_pars_estim_ = 2;
				// The NB1 base has no closed-form exact Fisher information wrt eta, so a QUASI-Fisher (mu/(1+phi) inside the
				// mixture) is used. Default 'combined': quasi-Fisher for MODE FINDING (positive, stable) but the observed
				// HESSIAN for the DETERMINANT. Append '_laplace' (pure Hessian) or '_fisher_laplace' (quasi-Fisher throughout).
				if (user_defined_approximation_type_ == "none") {
					approximation_type_ = "laplace";
					if (!user_defined_mode_finding_approach_) use_fisher_for_mode_finding_ = true;
				}
				SetCountApproximationTypeFlags();
			}//end "zero_inflated_negative_binomial_1"
			else if (likelihood_type_ == "beta") {
				aux_pars_ = { 1. };//precision
				names_aux_pars_ = { "precision" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
			}// end "beta"
			else if (likelihood_type_ == "t") {
				if (user_defined_approximation_type_ == "none") {
					approximation_type_ = "fisher_laplace"; // default approximation
					// approximation_type_ = "laplace"; can crash due to non-concavity / negative Hessian W
					// Some simulations (maybe redo?) found no significant performance difference from ordinary Fisher–Laplace,
					//		while a combined version (approximation_type_ = "laplace" and use_fisher_for_mode_finding_ = true;) tended to be slower and less computationally stable
				}
				if (TwoNumbersAreEqual<double>(additional_param, -999.)) {
					aux_pars_ = { 1., 2. }; // internal default value for df
				}
				else if (additional_param < 0) {
					Log::REFatal("The 'likelihood_additional_param' (df) is not > 0, found = %g ", additional_param);
				}
				else {
					aux_pars_ = { 1., additional_param };
				}
				names_aux_pars_ = { "scale", "df" };
				num_aux_pars_ = 2;
				if (estimate_df_t_) {
					num_aux_pars_estim_ = 2;
				}
				else {
					num_aux_pars_estim_ = 1;
				}
				need_pred_latent_var_for_response_mean_ = false;
				if (approximation_type_ == "laplace") {
					information_ll_can_be_negative_ = true;
				}
				else if (approximation_type_ == "fisher_laplace") {
					information_changes_during_mode_finding_ = false;
					information_changes_after_mode_finding_ = false;
					grad_information_wrt_mode_non_zero_ = false;
				}
				else {
					Log::REFatal("'approximation_type' = '%s' is not supported for 'likelihood' = '%s' ", approximation_type_.c_str(), likelihood_type_.c_str());
				}
				if (use_fisher_for_mode_finding_) {
					information_changes_during_mode_finding_ = false;
				}
			}//end "t"
			else if (likelihood_type_ == "asymmetric_laplace") {
				ValidateAsymmetricLaplaceQuantile(additional_param);
				quantile_ = additional_param;
				can_use_first_deriv_log_like_for_pred_mean_ = false;
				aux_pars_ = { 1. };
				names_aux_pars_ = { "scale" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
				if (user_defined_approximation_type_ == "none") {
					approximation_type_ = "fisher_laplace"; // default approximation
				}
				if (approximation_type_ == "fisher_laplace") {
					information_ll_can_be_negative_ = false;
					information_changes_during_mode_finding_ = false;
					information_changes_after_mode_finding_ = false;
					grad_information_wrt_mode_non_zero_ = false;
				}
				else if (approximation_type_ == "triangular_kernel_curvature") {
					information_ll_can_be_negative_ = true;
					information_changes_during_mode_finding_ = true;
					information_changes_after_mode_finding_ = true;
					grad_information_wrt_mode_non_zero_ = true;
					grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
				}
				else {
					Log::REFatal("'approximation_type' = '%s' is not supported for 'likelihood' = '%s' ", approximation_type_.c_str(), likelihood_type_.c_str());
				}
				if (!user_defined_mode_finding_approach_ && approximation_type_ == "triangular_kernel_curvature") {
					use_fisher_for_mode_finding_ = true;
				}
				if (use_fisher_for_mode_finding_) {
					information_changes_during_mode_finding_ = false;
				}
			}//end "asymmetric_laplace"
			else if (IsGaussianLikelihood()) {
				aux_pars_ = { 1. };
				names_aux_pars_ = { "error_variance" };
				if (use_likelihoods_file_for_gaussian_ || likelihood_type_ == "gaussian_latent") {
					num_aux_pars_ = 1;
					num_aux_pars_estim_ = 1;
				}
				else {
					num_aux_pars_ = 0;
					num_aux_pars_estim_ = 0;
				}
				need_pred_latent_var_for_response_mean_ = false;
				information_changes_during_mode_finding_ = false;
				information_changes_after_mode_finding_ = false;
				grad_information_wrt_mode_non_zero_ = false;
				maxit_mode_newton_ = 1;
				max_number_lr_shrinkage_steps_newton_ = 1;
			}//end "gaussian"
			else if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
				if (user_defined_approximation_type_ != "none" && user_defined_approximation_type_ != "fisher_laplace") {
					Log::REFatal("Only 'fisher_laplace' approximation is implemented for likelihood = %s ", likelihood_type_.c_str());
				}
				approximation_type_ = "fisher_laplace"; // cannot use "laplace" as log-likelihood is not concave in the mean and variance
				num_aux_pars_ = 0;
				num_aux_pars_estim_ = 0;
				num_sets_re_ = 2;
				num_sets_fixed_effects_ = 2;
				need_pred_latent_var_for_response_mean_ = false;
				armijo_condition_ = false;
			}//end "gaussian_heteroscedastic_fixed_and_random"
			else if (likelihood_type_ == "gaussian_heteroscedastic") {
				// Gaussian likelihood where the mean is related to fixed and random effects and the log-error variance is related to fixed effects only (no random effects / GPs for the variance)
				if (user_defined_approximation_type_ != "none" && user_defined_approximation_type_ != "fisher_laplace") {
					Log::REFatal("Only 'fisher_laplace' approximation is implemented for likelihood = %s ", likelihood_type_.c_str());
				}
				approximation_type_ = "fisher_laplace";
				num_aux_pars_ = 0;
				num_aux_pars_estim_ = 0;
				num_sets_re_ = 1;
				num_sets_fixed_effects_ = 2;
				need_pred_latent_var_for_response_mean_ = false;
				information_changes_during_mode_finding_ = false;
				information_changes_after_mode_finding_ = false;
				grad_information_wrt_mode_non_zero_ = false;
				maxit_mode_newton_ = 1;
				max_number_lr_shrinkage_steps_newton_ = 1;
			}//end "gaussian_heteroscedastic" (fixed effects only)
			else if (likelihood_type_ == "lognormal") {
				aux_pars_ = { 0.5 };// variance on the log scale
				names_aux_pars_ = { "log_variance" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
				information_changes_during_mode_finding_ = false;
				information_changes_after_mode_finding_ = false;
				grad_information_wrt_mode_non_zero_ = false;
			}//end "lognormal"
			else if (likelihood_type_ == "beta_binomial") {
				aux_pars_ = { 20.0 };
				names_aux_pars_ = { "precision" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
			}//end "beta_binomial"
			else if (likelihood_type_ == "hurdle_gamma") {
				aux_pars_ = { 1., 1. };//shape and transformed p0/(1-p0) (-> p0 = 0.5)
				names_aux_pars_ = { "shape", "p0" };
				num_aux_pars_ = 2;
				num_aux_pars_estim_ = 2;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
				information_ll_can_be_exact_zero_ = true;
			}//end "hurdle_gamma"
			else if (likelihood_type_ == "hurdle_lognormal") {
				aux_pars_ = { 0.5, 1. };// log-scale variance (sigma2) and transformed p0/(1-p0) (-> p0 = 0.5)
				names_aux_pars_ = { "log_variance", "p0" };
				num_aux_pars_ = 2;
				num_aux_pars_estim_ = 2;
				information_changes_during_mode_finding_ = false;
				information_changes_after_mode_finding_ = false;
				grad_information_wrt_mode_non_zero_ = false;
				information_ll_can_be_exact_zero_ = true;
			}//end "hurdle_lognormal"
			else if (IsHurdleEGPD()) {
				// Base EGPD auxiliary parameters (see the non-hurdle variants) followed by the structural-zero p0 (odds).
				if (likelihood_type_ == "hurdle_gpd") { aux_pars_ = { 0.5, 1. }; names_aux_pars_ = { "shape", "p0" }; }
				else if (likelihood_type_ == "hurdle_egpd_power") { aux_pars_ = { 0.5, 1., 1. }; names_aux_pars_ = { "shape", "kappa", "p0" }; information_ll_can_be_negative_ = true; }
				else if (likelihood_type_ == "hurdle_egpd_power_mixture") { aux_pars_ = { 0.5, 1., 1., 1., 1. }; names_aux_pars_ = { "shape", "kappa1", "delta_kappa", "p", "p0" }; information_ll_can_be_negative_ = true; }
				else if (likelihood_type_ == "hurdle_egpd_beta") { aux_pars_ = { 0.5, 1., 1. }; names_aux_pars_ = { "shape", "delta", "p0" }; }
				else { aux_pars_ = { 0.5, 1., 1., 1. }; names_aux_pars_ = { "shape", "delta", "kappa", "p0" }; information_ll_can_be_negative_ = true; }// hurdle_egpd_power_beta
				num_aux_pars_ = (int)aux_pars_.size();
				num_aux_pars_estim_ = num_aux_pars_;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
				information_ll_can_be_exact_zero_ = true;
			}//end hurdle EGPD variants
			else if (IsHurdleRegression()) {
				// Regression (fixed-effects) structural-zero model: pi_i = logit^{-1}(x_i^T alpha), modeled through a second
				// fixed-effects-only location-parameter block (zeta), so there is no structural-zero auxiliary parameter here.
				// The auxiliary parameters are exactly those of the underlying positive base likelihood. eta (block 0) carries the
				// random effects; zeta (block 1) is fixed effects only. The positive base and the zero model decouple (l_{eta,zeta}=0).
				const string_t base = HurdleRegressionBaseType();
				if (base == "hurdle_gamma") { aux_pars_ = { 1. }; names_aux_pars_ = { "shape" }; }
				else if (base == "hurdle_lognormal") { aux_pars_ = { 0.5 }; names_aux_pars_ = { "log_variance" }; information_changes_during_mode_finding_ = false; information_changes_after_mode_finding_ = false; grad_information_wrt_mode_non_zero_ = false; }
				else if (base == "hurdle_gpd") { aux_pars_ = { 0.5 }; names_aux_pars_ = { "shape" }; }
				else if (base == "hurdle_egpd_power") { aux_pars_ = { 0.5, 1. }; names_aux_pars_ = { "shape", "kappa" }; information_ll_can_be_negative_ = true; }
				else if (base == "hurdle_egpd_power_mixture") { aux_pars_ = { 0.5, 1., 1., 1. }; names_aux_pars_ = { "shape", "kappa1", "delta_kappa", "p" }; information_ll_can_be_negative_ = true; }
				else if (base == "hurdle_egpd_beta") { aux_pars_ = { 0.5, 1. }; names_aux_pars_ = { "shape", "delta" }; }
				else { aux_pars_ = { 0.5, 1., 1. }; names_aux_pars_ = { "shape", "delta", "kappa" }; information_ll_can_be_negative_ = true; }// hurdle_egpd_power_beta
				num_aux_pars_ = (int)aux_pars_.size();
				num_aux_pars_estim_ = num_aux_pars_;
				num_sets_fixed_effects_ = 2;// eta (response) and zeta (structural-zero logit)
				num_sets_re_ = 1;// random effects only on the response predictor eta
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
				information_ll_can_be_exact_zero_ = true;
			}//end hurdle regression variants
			else if (IsZeroInflatedCountRegression()) {
				// Zero-inflated count with a regression structural-zero model (pi_i = logit^{-1}(x_i^T alpha)). The auxiliary parameters are those of the
				// base count component (none for Poisson, shape for NB2, dispersion for NB1). eta (block 0) carries the random effects; zeta (block 1) is
				// fixed effects only. Unlike the hurdle case, eta and zeta COUPLE at zero counts (l_{eta,zeta} != 0, dJ_eta/dzeta != 0).
				const string_t base = ZICountRegressionBaseType();
				if (base == "zero_inflated_negative_binomial") { aux_pars_ = { 1. }; names_aux_pars_ = { "shape" }; }
				else if (base == "zero_inflated_negative_binomial_1") { aux_pars_ = { 0.5 }; names_aux_pars_ = { "dispersion" }; }
				else { aux_pars_ = {}; names_aux_pars_ = {}; }// zero_inflated_poisson: no base auxiliary parameter
				num_aux_pars_ = (int)aux_pars_.size();
				num_aux_pars_estim_ = num_aux_pars_;
				num_sets_fixed_effects_ = 2;
				num_sets_re_ = 1;
				// Default combined (quasi-)Fisher-Laplace: exact score and (quasi-)Fisher eta curvature for mode finding,
				// observed eta curvature and its derivatives for the determinant. Eta and zeta remain coupled at zero observations.
				if (user_defined_approximation_type_ == "none") {
					approximation_type_ = "laplace";
					if (!user_defined_mode_finding_approach_) use_fisher_for_mode_finding_ = true;
				}
				SetCountApproximationTypeFlags();
				// The (Fisher/observed) information's derivative wrt the mode can vanish at isolated eta values (local extrema of
				// the information as a function of eta), see 'DerivInformationForStochTrace'
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}//end zero-inflated count regression variants
			else if (likelihood_type_ == "zero_censored_power_transformed_normal") {
				aux_pars_ = { 1., 1. };//sigma and lambda
				names_aux_pars_ = { "sigma", "lambda" };
				num_aux_pars_ = 2;
				num_aux_pars_estim_ = 2;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}//end "zero_censored_power_transformed_normal"
			else if (likelihood_type_ == "zero_censored_power_transformed_normal_heteroscedastic") {
				// Same model as "zero_censored_power_transformed_normal", but log(sigma) is a second location parameter block
				// related to fixed effects only (no random effects / GPs), so lambda is the only auxiliary parameter
				aux_pars_ = { 1. };//lambda
				names_aux_pars_ = { "lambda" };
				num_aux_pars_ = 1;
				num_aux_pars_estim_ = 1;
				num_sets_re_ = 1;
				num_sets_fixed_effects_ = 2;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}//end "zero_censored_power_transformed_normal_heteroscedastic"
			else if (likelihood_type_ == "zoctn") {
				aux_pars_ = { 1., 1., 1. };//sigma, transformed exp(a) (-> a = 0), and b
				names_aux_pars_ = { "sigma", "a", "b" };
				num_aux_pars_ = 3;
				num_aux_pars_estim_ = 3;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}
			else if (likelihood_type_ == "zero_one_censored_transformed_beta") {
				aux_pars_ = { 20., 0.01 };//phi and u
				names_aux_pars_ = { "precision", "u" };
				num_aux_pars_ = 2;
				num_aux_pars_estim_ = 2;
				information_ll_can_be_exact_zero_ = true;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}
			else if (likelihood_type_ == "zero_one_censored_shifted_gamma") {
				aux_pars_ = { 1., 0.1 };//shape and shift
				names_aux_pars_ = { "shape", "xi" };
				num_aux_pars_ = 2;
				num_aux_pars_estim_ = 2;
				information_ll_can_be_exact_zero_ = true;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}
			else if (IsZeroCensShiftedGamma()) {
				// Shifted gamma censored at zero only. For the varying-shape variant, log(shape) is an additional
				//	location parameter block related to fixed effects only, so the shift is the only auxiliary parameter
				if (IsZeroCensShiftedGammaVaryingShape()) {
					aux_pars_ = { 0.1 };//shift
					names_aux_pars_ = { "xi" };
					num_sets_re_ = 1;
					num_sets_fixed_effects_ = 2;
				}
				else {
					aux_pars_ = { 1., 0.1 };//shape and shift
					names_aux_pars_ = { "shape", "xi" };
				}
				num_aux_pars_ = (int)aux_pars_.size();
				num_aux_pars_estim_ = num_aux_pars_;
				information_ll_can_be_exact_zero_ = true;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
			}//end zero-censored shifted gamma variants
			aux_pars_original_ = aux_pars_;
			BackTransformAuxPars(aux_pars_.data(), aux_pars_original_.data());
			has_SigmaI_mode_ = has_SigmaI_mode;
			use_random_effects_indices_of_data_ = use_random_effects_indices_of_data;
			if (use_random_effects_indices_of_data_) {
				CHECK(random_effects_indices_of_data != nullptr);
				CHECK(Zt == nullptr);
				random_effects_indices_of_data_ = random_effects_indices_of_data;
			}
			else {
				if (Zt != nullptr) {
					use_Z_ = true;
					Zt_ = Zt;
				}
			}
			only_one_grouped_RE_ = only_one_grouped_RE;
			if (only_one_grouped_RE_) {
				CHECK(use_random_effects_indices_of_data_);
				CHECK(random_effects_indices_of_data != nullptr);
				CHECK(Zt == nullptr);
				CHECK(!has_SigmaI_mode);
				iid_model_ = iid_model;
			}
			dim_mode_ = num_sets_re_ * num_re;
			dim_mode_per_set_re_ = num_re;
			dim_location_par_ = num_sets_fixed_effects_ * num_data_;
			if (use_Z_) {
				CHECK(!use_random_effects_indices_of_data_);
				dim_deriv_ll_ = num_sets_re_ * num_data_; // grouped random effects models calculate fist_deriv_ll_ and information_ll_ on the data-scale and the apply the Z^T transformation
				dim_deriv_ll_per_set_re_ = num_data_;
			}
			else {
				dim_deriv_ll_ = dim_mode_;
				dim_deriv_ll_per_set_re_ = dim_mode_per_set_re_;
			}
			if (!use_random_effects_indices_of_data_ && !use_Z_) {
				CHECK(num_data_ == num_re);
			}
			DetermineWhetherToCapChangeModeNewton();
			if (SUPPORTED_APPROX_TYPE_.find(approximation_type_) == SUPPORTED_APPROX_TYPE_.end()) {
				Log::REFatal("'approximation_type' = '%s' is not supported ", approximation_type_.c_str());
			}
			if (has_weights) {
				has_weights_ = true;
				weights_ = weights;
			}
			else {
				if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "binomial_logit" ||
					likelihood_type_ == "beta_binomial") {
					Log::REFatal("'weights' are missing. For the likelihood '%s', 'weights' should contain the number of trials n_i (and 'y' the ratios of successes / trials). If you are sure that the weights are all 1, manually set 'weights' as a vector of 1's ", likelihood_type_.c_str());
				}
				has_weights_ = false;
			}
			if (num_additional_likelihood_data > 0) {
				CHECK(additional_likelihood_data != nullptr);
				num_additional_likelihood_data_ = num_additional_likelihood_data;
				additional_likelihood_data_ = additional_likelihood_data;
			}
			if (IsTweedieJoint() && num_additional_likelihood_data_ < 1) {
				Log::REFatal("For likelihood = '%s', the number of events N needs to be provided in the first column of 'additional_likelihood_data' ",
					likelihood_type_.c_str());
			}
			CHECK(likelihood_learning_rate > 0.);
			likelihood_learning_rate_ = likelihood_learning_rate;
			if (!TwoNumbersAreEqual<double>(likelihood_learning_rate_, 1.) &&
				!(use_variance_correction_for_prediction_ && var_cor_pred_version_ == "learning_rate")) {
				if (has_weights_) {
					weights_learning_rate_ = Eigen::Map<const vec_t>(weights_, num_data_);
					weights_learning_rate_ *= likelihood_learning_rate_;
				}
				else {
					weights_learning_rate_ = vec_t::Constant(num_data_, likelihood_learning_rate_);
					has_weights_ = true;
				}
				weights_ = weights_learning_rate_.data();
			}//end likelihood_learning_rate_ != 1.
			if (HasEGPDBase() && has_weights_) {
				bool any_positive_weight = false;
				for (data_size_t i = 0; i < num_data_; ++i) {
					if (!std::isfinite(weights_[i]) || weights_[i] < 0.) Log::REFatal("For likelihood='%s', all effective weights must be finite and nonnegative, found %g ", likelihood_type_.c_str(), weights_[i]);
					any_positive_weight = any_positive_weight || weights_[i] > 0.;
					information_ll_can_be_exact_zero_ = information_ll_can_be_exact_zero_ || weights_[i] == 0.;
				}
				if (!any_positive_weight) Log::REFatal("For likelihood='%s', at least one effective weight must be strictly positive ", likelihood_type_.c_str());
			}
			// A zero weight makes the information of the log-likelihood and its derivative wrt the mode exactly zero for any likelihood
			if (has_weights_) {
				has_zero_weights_ = std::any_of(weights_, weights_ + num_data_, [](double w) { return w == 0.; });
				information_ll_can_be_exact_zero_ = information_ll_can_be_exact_zero_ || has_zero_weights_;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = grad_information_wrt_mode_can_be_zero_for_some_points_ || has_zero_weights_;
			}
			has_int_label_ = label_type() == "int";
			if (iid_model_) {
				maxit_mode_newton_ = 0;
				grad_information_wrt_mode_non_zero_ = false;
				information_changes_during_mode_finding_ = false;
			}
			if (kink_cliping_ && likelihood_type_ != "asymmetric_laplace") {
				kink_cliping_ = false;
			}
			if (kink_cliping_) {
				armijo_condition_ = false;// kink-clipping changes the candidate point (projection), so it’s not on the line anymore where the Armijo condition thinks it is
			}
			// Response-scale conversion can be called concurrently without SetAuxPars() having been called
			// first (e.g. when default auxiliary parameters are kept fixed). Populate the cache eagerly so
			// all response-scale consumers are read-only from the start.
			if (HasEGPDBase()) RefreshEGPDMomentsCache();
		}//end constructor

		void ValidateFixedTweediePower(double p) const {
			const char* lik = likelihood_type_.c_str();
			if (TwoNumbersAreEqual<double>(p, -999.)) {
				Log::REFatal("No value was provided for 'likelihood_additional_param'. For likelihood='%s', provide a fixed power p with %g < p < %g ", lik, TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_);
			}
			if (!std::isfinite(p)) {
				Log::REFatal("For likelihood='%s', 'likelihood_additional_param' must be a finite power p with %g < p < %g. Found p = %g ", lik, TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_, p);
			}
			if (p <= 1. || p >= 2.) Log::REFatal("For likelihood='%s', only the compound Poisson--Gamma family with 1 < p < 2 is supported. Found p = %g ", lik, p);
			if (p <= TWEEDIE_POWER_LOWER_) Log::REFatal("For likelihood='%s', p = %g is too close to 1 for stable Tweedie density evaluation. Choose p > %g. Use likelihood='poisson' explicitly if appropriate ", lik, p, TWEEDIE_POWER_LOWER_);
			if (p >= TWEEDIE_POWER_UPPER_) Log::REFatal("For likelihood='%s', p = %g is too close to 2 for stable Tweedie density evaluation. Choose p < %g. Use likelihood='gamma' explicitly if appropriate ", lik, p, TWEEDIE_POWER_UPPER_);
		}

		void ValidateAsymmetricLaplaceQuantile(double quantile) const {
			if (TwoNumbersAreEqual<double>(quantile, -999.)) {
				Log::REFatal("No value was provided for 'likelihood_additional_param'. For likelihood='asymmetric_laplace' (aliases 'quantile' and 'quantile_regression'), provide a quantile q with 0 < q < 1 ");
			}
			if (!std::isfinite(quantile)) {
				Log::REFatal("For likelihood='asymmetric_laplace', 'likelihood_additional_param' must be a finite quantile q with 0 < q < 1. Found q = %g ", quantile);
			}
			if (quantile <= 0. || quantile >= 1.) {
				Log::REFatal("For likelihood='asymmetric_laplace', 'likelihood_additional_param' must be a quantile q with 0 < q < 1. Found q = %g ", quantile);
			}
		}

		/*! \brief True for all Tweedie likelihoods */
		bool IsTweedie() const {
			return is_tweedie_;
		}

		/*! \brief True for the Tweedie likelihoods that use the joint density of the response and the number of events */
		bool IsTweedieJoint() const {
			return is_tweedie_joint_;
		}

		/*! \brief True for the Tweedie likelihoods whose log-dispersion is a second, fixed-effects-only location parameter block */
		bool IsTweedieVaryingDispersion() const {
			return is_tweedie_varying_dispersion_;
		}

		/*! \brief True for the Tweedie likelihoods with a constant dispersion (an auxiliary parameter) */
		bool IsTweedieConstantDispersion() const {
			return is_tweedie_ && !is_tweedie_varying_dispersion_;
		}

		/*! \brief True for the Tweedie likelihoods with a power that is fixed and not estimated */
		bool IsTweedieFixedPower() const {
			return is_tweedie_fixed_p_;
		}

		/*! \brief True for the Tweedie likelihoods with a power that is estimated */
		bool IsTweedieEstimatedPower() const {
			return is_tweedie_ && !is_tweedie_fixed_p_;
		}

		/*! \brief Index of the power in 'aux_pars_' for the Tweedie likelihoods */
		int TweediePowerIndex() const {
			return is_tweedie_varying_dispersion_ ? 0 : 1;
		}

		/*! \brief Transformation between the power p and the parameter theta on which it is optimized (dp/dtheta = 0 for a fixed power) */
		TweediePowerTransform GetTweediePowerTransform() const {
			const double power_par = aux_pars_[TweediePowerIndex()];
			if (is_tweedie_fixed_p_) return TweediePowerTransform{ power_par, 0. };
			return TransformTweediePowerFromQ(power_par, TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_);
		}

		inline double GetTweediePower() const {
			if (is_tweedie_fixed_p_) return aux_pars_[TweediePowerIndex()];
			return TransformTweediePowerFromQ(aux_pars_[TweediePowerIndex()], TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_).p;
		}

		/*!
		* \brief Log-dispersion rho = log(phi) of a Tweedie likelihood at observation i: the second location parameter block
		*		for the varying-dispersion variants and log(aux_pars_[0]) otherwise
		*/
		inline double TweedieLogDispersion(const double* location_par, data_size_t i) const {
			return is_tweedie_varying_dispersion_ ? location_par[i + num_data_] : std::log(aux_pars_[0]);
		}

		/*! \brief True if the likelihood uses 'additional_likelihood_data' */
		bool UsesAdditionalLikelihoodData() const {
			return IsTweedieJoint();
		}

		/*!
		* \brief Log-normalizer (the part of the log-density that does not depend on the location, i.e., the log-density at mu = y)
		*		of one observation of a Tweedie likelihood and its derivatives wrt rho = log(phi) and the transformed power: the series
		*		of the marginal density of Y or, for the joint variants, its term for the observed number of events
		*/
		inline TweedieSeriesResult EvaluateTweedieNormalizerOneObs(double y, data_size_t i, double rho, double p,
			const TweediePowerTransform& transform, TweedieDerivativeOrder order, TweedieSpecialFunctionCache* cache) const {
			if (is_tweedie_joint_) {
				return EvaluateTweedieJointLogNormalizer(y, additional_likelihood_data_[i], rho, p, transform.dp_dtheta,
					order, order != TweedieDerivativeOrder::kValue && IsTweedieEstimatedPower());
			}
			return EvaluateTweedieLogNormalizer(y, rho, p, transform.dp_dtheta, order,
				order != TweedieDerivativeOrder::kValue && IsTweedieEstimatedPower(), 1000000, cache);
		}

		/*!
		* \brief Check the number of events of the joint Tweedie likelihoods: nonnegative integers that are 0 if and only if y = 0
		* \param y_data Response variable data of this likelihood (same ordering as 'additional_likelihood_data_')
		*/
		void CheckAdditionalLikelihoodData(const double* y_data) const {
			if (!IsTweedieJoint()) return;
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double n = additional_likelihood_data_[i];
				double intpart;
				if (!std::isfinite(n) || n < 0. || std::modf(n, &intpart) != 0.) {
					Log::REFatal("For likelihood = '%s', the number of events (first column of 'additional_likelihood_data') must be a nonnegative integer, found %g ",
						likelihood_type_.c_str(), n);
				}
				if ((n == 0.) != (y_data[i] == 0.)) {
					Log::REFatal("For likelihood = '%s', the number of events (first column of 'additional_likelihood_data') must be 0 if and only if "
						"the response variable is 0, found y = %g and N = %g ", likelihood_type_.c_str(), y_data[i], n);
				}
			}
		}

		/*!
		* \brief Invalidate all cached quantities that depend on the response variable (the normalizing constants of the
		*		log-likelihood). Needs to be called whenever the response variable changes
		*/
		void InvalidateResponseDependentCaches() {
			normalizing_constant_has_been_calculated_ = false;
			aux_normalizing_constant_has_been_calculated_ = false;
			tweedie_vd_cache_valid_ = false;
		}

		/*!
		* \brief Calculate the per-observation log-normalizers of a varying-dispersion Tweedie likelihood (and their derivatives
		*		wrt rho_i = log(phi_i) and the transformed power) if they are not up to date. They do not depend on the mean block
		*		and are thus calculated only once for all evaluations of the log-likelihood during mode finding.
		*		If the series cannot be evaluated for an observation (e.g., for a very small dispersion at a trial point of the
		*		optimizer), the log-likelihood is NaN, which the optimizers treat as an unsuccessful trial point.
		*		Observations with a zero weight are not evaluated. The cache is invalidated by 'InvalidateResponseDependentCaches'
		* \param y_data Response variable data
		* \param location_par Location parameter (both blocks)
		*/
		void UpdateTweedieVaryingDispersionNormalizer(const double* y_data,
			const double* location_par) const {
			CHECK(IsTweedieVaryingDispersion());
			const double p = GetTweediePower();
			const Eigen::Map<const vec_t> rho(location_par + num_data_, num_data_);
			if (tweedie_vd_cache_valid_ && tweedie_vd_cache_y_ == y_data && tweedie_vd_cache_p_ == p &&
				tweedie_vd_cache_rho_.size() == num_data_ && tweedie_vd_cache_rho_ == rho) {
				return;
			}
			const TweediePowerTransform transform = GetTweediePowerTransform();
			tweedie_vd_d_rho_.resize(num_data_);
			bool evaluation_failure = false;
			data_size_t fail_index = 0;
			double sum_log_a = 0., sum_d_theta = 0.;
			ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& sum_log_a, double& sum_d_theta) {
				if (has_weights_ && weights_[i] == 0.) {
					tweedie_vd_d_rho_[i] = 0.;
					return;
				}
				thread_local TweedieSpecialFunctionCache cache;
				const auto res = EvaluateTweedieNormalizerOneObs(y_data[i], i, rho[i], p, transform, TweedieDerivativeOrder::kFirst, &cache);
				if (!res.converged || !std::isfinite(res.log_a) || !std::isfinite(res.d_rho) || !std::isfinite(res.d_theta)) {
#pragma omp critical
					{
						evaluation_failure = true;
						fail_index = i;
					}
					tweedie_vd_d_rho_[i] = std::numeric_limits<double>::quiet_NaN();
				}
				else {
					const double w = has_weights_ ? weights_[i] : 1.;
					tweedie_vd_d_rho_[i] = res.d_rho;
					sum_log_a += w * res.log_a;
					sum_d_theta += w * res.d_theta;
				}
			}, sum_log_a, sum_d_theta);
			if (evaluation_failure) {
				Log::REDebug("The Tweedie density could not be evaluated for y = %g, phi = %g, p = %g ", y_data[fail_index], std::exp(rho[fail_index]), p);
				sum_log_a = sum_d_theta = std::numeric_limits<double>::quiet_NaN();
			}
			tweedie_vd_sum_log_a_ = sum_log_a;
			tweedie_vd_sum_d_theta_ = sum_d_theta;
			tweedie_vd_cache_rho_ = rho;
			tweedie_vd_cache_y_ = y_data;
			tweedie_vd_cache_p_ = p;
			tweedie_vd_cache_valid_ = true;
		}

		/*!
		* \brief zeta-block (= log(phi)) gradient of the negative approximate marginal log-likelihood at one observation of a
		*		varying-dispersion Tweedie likelihood: the direct score l_zeta = d log(a)/d rho - deviance term, the log-determinant
		*		term through dJ_eta/dzeta = -J_eta, and the implicit term through the mode through l_{eta,zeta} = -l_eta.
		*		Requires 'UpdateTweedieVaryingDispersionNormalizer' to have been called
		* \param w Sample weight
		* \param diag Data-scale diagonal entry of (Sigma^-1 + W)^-1 at this observation
		* \param inv_d_mll_d_mode Data-scale entry of (Sigma^-1 + W)^-1 * d_mll_d_mode at this observation
		*/
		inline double TweedieVaryingDispersionZetaGrad(double y, data_size_t i, double loc_eta, double loc_zeta, double p, double w,
			double diag, double inv_d_mll_d_mode) const {
			const double log_scaled_a = TweedieLogScaledA(loc_eta, loc_zeta, p);
			const double log_scaled_b = TweedieLogScaledB(y, loc_eta, loc_zeta, p);
			const double deviance_term = EvaluateTweedieDevianceTerm(y, loc_eta, loc_zeta, p, false).value;
			const double score = TweedieLocationQuantityFromLogScaled(TweedieLocationQuantity::kScore, log_scaled_a, log_scaled_b, p);
			const double information = TweedieLocationQuantityFromLogScaled(TweedieLocationQuantity::kInformation, log_scaled_a, log_scaled_b, p);
			const double dZeta = tweedie_vd_d_rho_[i] - deviance_term;
			return -w * dZeta - 0.5 * (w * information) * diag - (w * score) * inv_d_mll_d_mode;
		}

		/*!
		* \brief Standard deviation sigma of the Gaussian variable that is censored, for the censored likelihoods with a constant sigma
		* \param[out] sigma Standard deviation (only set if the return value is true)
		* \return True for 'zero_censored_power_transformed_normal' and 'zoctn', false otherwise
		*/
		bool SigmaOfCensoredNormalLikelihood(double& sigma) const {
			if (likelihood_type_ == "zero_censored_power_transformed_normal" || likelihood_type_ == "zoctn") {
				sigma = aux_pars_[0];
				return true;
			}
			return false;
		}

		void WarnIfTweediePowerAtBoundary() const {
			if (!IsTweedieEstimatedPower() || tweedie_boundary_warning_issued_) return;
			const double p = TransformTweediePowerFromQ(aux_pars_[TweediePowerIndex()], TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_).p;
			const string_t fixed_p_likelihood = likelihood_type_ + "_fixed_p";
			if (p - TWEEDIE_POWER_LOWER_ < TWEEDIE_POWER_BOUNDARY_TOL_) {
				Log::REWarning("The estimated Tweedie power p = %g is close to the lower bound %g of the supported range (%g, %g), where the Tweedie distribution approaches a scaled Poisson distribution. For count data, consider likelihood = 'poisson', or compare fits with likelihood = '%s' ",
					p, TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_, fixed_p_likelihood.c_str());
				tweedie_boundary_warning_issued_ = true;
			}
			else if (TWEEDIE_POWER_UPPER_ - p < TWEEDIE_POWER_BOUNDARY_TOL_) {
				// A varying dispersion phi corresponds to a varying gamma shape 1 / phi. For p close to 2, the probability of a zero,
				//	exp(-mu^(2-p) / (phi (2-p))), hardly depends on mu, but it depends on the covariates through a varying dispersion
				string_t gamma_likelihood = "gamma";
				string_t hurdle_likelihood = "hurdle_gamma";
				if (is_tweedie_varying_dispersion_) {
					gamma_likelihood = "gamma_varying_shape";
					hurdle_likelihood = "hurdle_regression_gamma_varying_shape";
				}
				Log::REWarning("The estimated Tweedie power p = %g is close to the upper bound %g of the supported range (%g, %g), where the Tweedie distribution approaches a gamma distribution. Consider likelihood = '%s' (or '%s' if y contains zeros), or compare fits with likelihood = '%s' ",
					p, TWEEDIE_POWER_UPPER_, TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_, gamma_likelihood.c_str(), hurdle_likelihood.c_str(), fixed_p_likelihood.c_str());
				tweedie_boundary_warning_issued_ = true;
			}
		}

		/*!
		* \brief Transform aux_pars such that they are in (0,infty)
		* \param aux_pars_orig Original aux_pars
		* \param aux_pars_trans Transformed aux_pars
		*/
		void TransformAuxPars(const double* aux_pars_orig,
			double* aux_pars_trans);

		/*!
		* \brief Back-transform aux_pars
		* \param aux_pars_trans Transformed aux_pars
		* \param aux_pars_orig Original aux_pars
		*/
		void BackTransformAuxPars(const double* aux_pars_trans,
			double* aux_pars_orig);

		/*! \brief Set properties (matrix inversion properties, choices for iterative methods, etc.). This function is calle from re_model_template.h which also holds these variables.
		*		'delta_conv_mode_finding_has_been_set' is true if the user has set 'delta_conv_mode_finding'; otherwise, a likelihood can use its own default */
		void SetPropertiesLikelihood(const string_t& matrix_inversion_method,
			int cg_max_num_it,
			int cg_max_num_it_tridiag,
			double cg_delta_conv,
			double cg_delta_conv_pred,
			int num_rand_vec_trace,
			bool reuse_rand_vec_trace,
			int seed_rand_vec_trace,
			const string_t& cg_preconditioner_type,
			int fitc_piv_chol_preconditioner_rank,
			int rank_pred_approx_matrix_lanczos,
			int nsim_var_pred,
			double delta_conv_mode_finding,
			bool delta_conv_mode_finding_has_been_set,
			const CGConvergenceParams& cg_convergence_params,
			const CGConvergenceParams& cg_convergence_params_pred) {
			matrix_inversion_method_ = matrix_inversion_method;
			cg_max_num_it_ = cg_max_num_it;
			cg_max_num_it_tridiag_ = cg_max_num_it_tridiag;
			cg_delta_conv_ = cg_delta_conv;
			cg_delta_conv_pred_ = cg_delta_conv_pred;
			cg_convergence_params_ = cg_convergence_params;
			cg_convergence_params_pred_ = cg_convergence_params_pred;
			num_rand_vec_trace_ = num_rand_vec_trace;
			reuse_rand_vec_trace_ = reuse_rand_vec_trace;
			seed_rand_vec_trace_ = seed_rand_vec_trace;
			cg_preconditioner_type_ = cg_preconditioner_type;
			fitc_piv_chol_preconditioner_rank_ = fitc_piv_chol_preconditioner_rank;
			if (cg_preconditioner_type_ == "pivoted_cholesky") {
				if (fitc_piv_chol_preconditioner_rank_ > dim_mode_) {
					Log::REFatal("'fitc_piv_chol_preconditioner_rank' cannot be larger than the dimension of the mode (= number of unique locations) ");
				}
			}
			rank_pred_approx_matrix_lanczos_ = rank_pred_approx_matrix_lanczos;
			nsim_var_pred_ = nsim_var_pred;
			CHECK(delta_conv_mode_finding > 0.);
			delta_conv_mode_finding_ = delta_conv_mode_finding;
			if (!delta_conv_mode_finding_has_been_set && likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
				// Fisher scoring converges only linearly for this likelihood since the Fisher information of the log-error variance
				//	can differ strongly from the curvature of the log-likelihood. The relative change of the objective per iteration
				//	then falls below the general default long before the mode is reached, and the approximate marginal likelihood
				//	jumps between nearby parameters
				delta_conv_mode_finding_ = DELTA_CONV_MODE_FINDING_HETEROSCEDASTIC_;
			}
			num_rand_vec_sim_post_ = nsim_var_pred;
			reuse_rand_vec_I_sim_post_ = reuse_rand_vec_trace;
		}//end SetPropertiesLikelihood

		/*!
		* \brief Set whether the first covariance parameter is a multiplicative factor of the entire covariance matrix
		* \param first_cov_par_scales_cov_mat True if the first covariance parameter scales the entire covariance matrix
		*/
		void SetFirstCovParScalesCovMat(bool first_cov_par_scales_cov_mat) {
			first_cov_par_scales_cov_mat_ = first_cov_par_scales_cov_mat;
		}

		/*!
		* \brief True if the gradient calculation can use the shortcut dSigma/dpar = Sigma for the first covariance parameter
		* \param num_comps_total Total number of random effect components
		* \param ind_par Index of the covariance parameter within a component
		*/
		bool UseFirstCovParScalingShortcut(int num_comps_total,
			int ind_par) const {
			return(num_comps_total == 1 && ind_par == 0 && first_cov_par_scales_cov_mat_);
		}

		/*!
		* \brief Determine cap_change_mode_newton_
		*/
		void DetermineWhetherToCapChangeModeNewton() {
			if (likelihood_type_ == "poisson" || likelihood_type_ == "gamma" || IsTweedie() || IsEGPDLikelihood() ||
				likelihood_type_ == "negative_binomial" || likelihood_type_ == "negative_binomial_1" ||
				likelihood_type_ == "lognormal" || IsHurdlePositive() || IsZeroInflatedCount() || IsGammaVaryingShape()) {
				cap_change_mode_newton_ = true;
			}
			else {
				cap_change_mode_newton_ = false;
			}
		}

		/*!
		* \brief Use the GPU for the computations that are implemented there, i.e., the conjugate gradient algorithms of
		*		Vecchia-Laplace approximations with the "vadu" preconditioner and of grouped random effects. Without USE_CUDA_GP,
		*		this has no effect
		*/
		void SetUseGPU(bool use_gpu) {
			use_gpu_ = use_gpu;
		}

		/*!
		* \brief Initialize mode vector_ (used in Laplace approximation for non-Gaussian data)
		*/
		void InitializeModeAvec() {
			if (!mode_is_zero_) {
				mode_ = vec_t::Zero(dim_mode_);
				mode_previous_value_ = vec_t::Zero(dim_mode_);
				if (has_SigmaI_mode_) {
					SigmaI_mode_ = vec_t::Zero(dim_mode_);
					SigmaI_mode_previous_value_ = vec_t::Zero(dim_mode_);
				}
				mode_initialized_ = true;
				first_deriv_ll_ = vec_t(dim_deriv_ll_);
				information_ll_ = vec_t(dim_deriv_ll_);
				if (use_random_effects_indices_of_data_) {
					first_deriv_ll_data_scale_ = vec_t(dim_location_par_);
					information_ll_data_scale_ = vec_t(dim_location_par_);
				}
				if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random" && approximation_type_ == "laplace") {
					off_diag_information_ll_ = vec_t(dim_deriv_ll_per_set_re_);
					if (use_random_effects_indices_of_data_) {
						off_diag_information_ll_data_scale_ = vec_t(num_data_);
					}
				}
				mode_has_been_calculated_ = false;
				na_or_inf_during_last_call_to_find_mode_ = false;
				na_or_inf_during_second_last_call_to_find_mode_ = false;
				mode_is_zero_ = true;
			}
		}

		/*!
		* \brief Reset mode to previous value. This is used if too large step-sizes are done which result in increases in the objective function.
		"           The values (covariance parameters and linear coefficients) are then discarded and consequently the mode should also be reset to the previous value)
		*/
		void ResetModeToPreviousValue() {
			CHECK(mode_initialized_);
			mode_ = mode_previous_value_;
			if (has_SigmaI_mode_) {
				SigmaI_mode_ = SigmaI_mode_previous_value_;
			}
			na_or_inf_during_last_call_to_find_mode_ = na_or_inf_during_second_last_call_to_find_mode_;
			failed_cholesky_mode_finding_message_.clear();// it belongs to the last call
			// See the comment in 'RestoreModeState()': all quantities that depend on the mode are not
			//	recalculated here, i.e., the mode is only used as starting value for the next call to a
			//	mode finding algorithm, which recalculates all of them
			mode_has_been_calculated_ = false;
		}

		/*!
		* \brief Save the current mode (and 'SigmaI_mode_') so that it can be restored later with 'RestoreModeState()'.
		*		This is used, e.g., for restarts of the optimizer ('max_num_restarts_lbfgs'): mode finding can be
		*		start-dependent for non-smooth likelihoods, and the objective function values of an optimizer are
		*		thus only reproducible if the corresponding modes are restored as well
		* \param[out] mode Current mode
		* \param[out] SigmaI_mode Current 'SigmaI_mode_' (not used if 'has_SigmaI_mode_' is false)
		*/
		void SaveModeState(vec_t& mode,
			vec_t& SigmaI_mode) const {
			mode = mode_;
			if (has_SigmaI_mode_) {
				SigmaI_mode = SigmaI_mode_;
			}
		}

		/*!
		* \brief Restore a mode that has been saved with 'SaveModeState()'. The mode is used as starting value for
		*		the next call of a mode finding algorithm
		* \param mode Mode
		* \param SigmaI_mode 'SigmaI_mode_' (not used if 'has_SigmaI_mode_' is false)
		*/
		void RestoreModeState(const vec_t& mode,
			const vec_t& SigmaI_mode) {
			CHECK((int)mode.size() == dim_mode_);
			mode_ = mode;
			mode_previous_value_ = mode_;
			if (has_SigmaI_mode_) {
				CHECK((int)SigmaI_mode.size() == dim_mode_);
				SigmaI_mode_ = SigmaI_mode;
				SigmaI_mode_previous_value_ = SigmaI_mode_;
			}
			mode_initialized_ = true;
			mode_is_zero_ = false;
			na_or_inf_during_last_call_to_find_mode_ = false;
			na_or_inf_during_second_last_call_to_find_mode_ = false;
			// All quantities that depend on the mode ('first_deriv_ll_', 'information_ll_', the Cholesky factors,
			//	'approx_marginal_ll_', ...) have been calculated for the mode that is discarded here. They are
			//	not recalculated (this cannot be done here since it requires the covariance matrix / its factorization),
			//	i.e., the restored mode is only used as starting value for the next call to a mode finding algorithm,
			//	which recalculates all of them
			mode_has_been_calculated_ = false;
		}

		/*! \brief Destructor */
		~Likelihood() {
		}

		/*!
		* \brief Returns the type of likelihood
		*/
		string_t GetLikelihood() const {
			return(likelihood_type_);
		}

		/*! \brief True if the information (W) used for the determinant can be negative (observed Hessian). False for the
		* fisher_laplace approximation (nonnegative Fisher information), which is required for the iterative matrix-inversion methods. */
		bool InformationLogLikCanBeNegative() const {
			return information_ll_can_be_negative_;
		}

		bool IsEGPDLikelihood() const {
			return likelihood_type_ == "gpd" || likelihood_type_ == "egpd_power" || likelihood_type_ == "egpd_power_mixture" || likelihood_type_ == "egpd_beta" || likelihood_type_ == "egpd_power_beta";
		}

		/*! \brief True for constant-zero hurdle likelihoods whose positive base is a GPD/EGPD family (auxiliary layout: base EGPD parameters followed by p0). */
		bool IsHurdleEGPD() const {
			return likelihood_type_ == "hurdle_gpd" || likelihood_type_ == "hurdle_egpd_power" || likelihood_type_ == "hurdle_egpd_power_mixture" ||
				likelihood_type_ == "hurdle_egpd_beta" || likelihood_type_ == "hurdle_egpd_power_beta";
		}

		/*! \brief True if the positive base is a GPD/EGPD family (covers constant-zero hurdle EGPD, regression hurdle EGPD, and plain EGPD). */
		bool HasEGPDBase() const {
			if (IsEGPDLikelihood() || IsHurdleEGPD()) return true;
			if (IsHurdleRegression()) {
				const string_t b = EGPDBaseType();
				return b == "gpd" || b == "egpd_power" || b == "egpd_power_mixture" || b == "egpd_beta" || b == "egpd_power_beta";
			}
			return false;
		}

		/*! \brief True for hurdle positive likelihoods with a regression (fixed-effects) structural-zero model: the zero
		* probability is modeled as pi_i = logit^{-1}(x_i^T alpha) via a second fixed-effects-only location-parameter block
		* (zeta = X*alpha), instead of a constant p0. The positive base and the zero model fully decouple (l_{eta,zeta} = 0). */
		bool IsHurdleRegression() const {
			return likelihood_type_ == "hurdle_regression_gamma" || likelihood_type_ == "hurdle_regression_lognormal" ||
				likelihood_type_ == "hurdle_regression_gpd" || likelihood_type_ == "hurdle_regression_egpd_power" ||
				likelihood_type_ == "hurdle_regression_egpd_power_mixture" || likelihood_type_ == "hurdle_regression_egpd_beta" ||
				likelihood_type_ == "hurdle_regression_egpd_power_beta";
		}

		/*! \brief True for any regression (fixed-effects) structural-zero model (hurdle positive or zero-inflated count). */
		bool IsRegressionZeroModel() const {
			return IsHurdleRegression() || IsZeroInflatedCountRegression() || likelihood_type_ == "hurdle_regression_gamma_varying_shape";
		}

		/*!
		* \brief True for the gamma likelihoods whose shape is modeled by an additional fixed-effects-only location parameter
		*		block (log(shape) = the LAST block, see 'ShapeBlockOffset') instead of by the auxiliary parameter "shape"
		*/
		bool IsGammaVaryingShape() const {
			return likelihood_type_ == "gamma_varying_shape" || likelihood_type_ == "hurdle_gamma_varying_shape" ||
				likelihood_type_ == "hurdle_regression_gamma_varying_shape";
		}

		/*! \brief True for the varying-shape gamma likelihoods that have a point mass at zero (constant p0 or regression zero model) */
		bool IsHurdleGammaVaryingShape() const {
			return likelihood_type_ == "hurdle_gamma_varying_shape" || likelihood_type_ == "hurdle_regression_gamma_varying_shape";
		}

		/*! \brief True for the zero-censored shifted gamma likelihoods Y = max(Z - xi, 0), Z ~ Gamma(shape, mean/shape) (constant and varying shape) */
		bool IsZeroCensShiftedGamma() const {
			return likelihood_type_ == "zero_censored_shifted_gamma" || likelihood_type_ == "zero_censored_shifted_gamma_varying_shape";
		}

		/*! \brief True for the zero-censored shifted gamma likelihood whose shape is modeled by a second, fixed-effects-only log(shape) block */
		bool IsZeroCensShiftedGammaVaryingShape() const {
			return likelihood_type_ == "zero_censored_shifted_gamma_varying_shape";
		}

		/*!
		* \brief True for every likelihood whose shape is modeled by an additional fixed-effects-only location parameter block
		*		carrying log(shape) (the last block, see 'ShapeBlockOffset') instead of by an auxiliary parameter "shape"
		*/
		bool HasVaryingShapeBlock() const {
			return IsGammaVaryingShape() || IsZeroCensShiftedGammaVaryingShape();
		}

		/*!
		* \brief Offset into 'location_par' of the last location parameter block, i.e. of the block that carries log(shape)
		*		for the varying-shape gamma likelihoods (num_data_ for 2-block variants, 2 * num_data_ for a hurdle regression)
		*/
		data_size_t ShapeBlockOffset() const {
			return (data_size_t)(num_sets_fixed_effects_ - 1) * num_data_;
		}

		/*! \brief Recover the underlying constant-zero base likelihood name from a regression zero-model name by removing the
		* "regression_" token that follows the family prefix, e.g. "hurdle_regression_gamma" -> "hurdle_gamma" and
		* "zero_inflated_regression_poisson" -> "zero_inflated_poisson". Returns the input unchanged if the token is absent. */
		/*! \brief Cache the quantities that only depend on 'likelihood_type_'. 'StripRegressionInfix' allocates and
		* concatenates strings, and 'EGPDBaseType()' / 'GetEGPDVariant()' were called once PER OBSERVATION via
		* 'EvaluateEGPD' and the hurdle / zero-inflated regression dispatch functions. Must be called whenever
		* 'likelihood_type_' is assigned */
		void CacheLikelihoodTypeDerivedQuantities() {
			regression_base_type_ = StripRegressionInfix(likelihood_type_);
			string_t t = regression_base_type_;
			const string_t prefix = "hurdle_";
			if (t.size() > prefix.size() && t.compare(0, prefix.size(), prefix) == 0) t = t.substr(prefix.size());
			egpd_base_type_ = t;
			if (t == "gpd") egpd_variant_ = EGPDVariant::kGPD;
			else if (t == "egpd_power") egpd_variant_ = EGPDVariant::kPower;
			else if (t == "egpd_power_mixture") egpd_variant_ = EGPDVariant::kPowerMixture;
			else if (t == "egpd_beta") egpd_variant_ = EGPDVariant::kBeta;
			else egpd_variant_ = EGPDVariant::kPowerBeta;
			is_tweedie_joint_ = likelihood_type_ == "tweedie_joint" || likelihood_type_ == "tweedie_joint_fixed_p" ||
				likelihood_type_ == "tweedie_joint_varying_dispersion" || likelihood_type_ == "tweedie_joint_varying_dispersion_fixed_p";
			is_tweedie_varying_dispersion_ = likelihood_type_ == "tweedie_varying_dispersion" || likelihood_type_ == "tweedie_varying_dispersion_fixed_p" ||
				likelihood_type_ == "tweedie_joint_varying_dispersion" || likelihood_type_ == "tweedie_joint_varying_dispersion_fixed_p";
			is_tweedie_ = likelihood_type_ == "tweedie" || likelihood_type_ == "tweedie_fixed_p" || is_tweedie_joint_ || is_tweedie_varying_dispersion_;
			is_tweedie_fixed_p_ = is_tweedie_ && likelihood_type_.size() > 8 && likelihood_type_.compare(likelihood_type_.size() - 8, 8, "_fixed_p") == 0;
		}

		static string_t StripRegressionInfix(const string_t& name) {
			const string_t infix = "_regression_";
			const size_t pos = name.find(infix);
			if (pos == string_t::npos) return name;
			return name.substr(0, pos) + "_" + name.substr(pos + infix.size());
		}

		/*! \brief For a hurdle regression likelihood, the underlying constant-zero hurdle type (with the "regression_" token removed). */
		const string_t& HurdleRegressionBaseType() const {
			return regression_base_type_;
		}

		/*! \brief True for hurdle likelihoods with a positive continuous base (point mass at zero + positive density; the zero part fully decouples from the response predictor eta). Includes both the constant-zero and the regression (fixed-effects) zero models. */
		bool IsHurdlePositive() const {
			return likelihood_type_ == "hurdle_gamma" || likelihood_type_ == "hurdle_lognormal" || IsHurdleEGPD() || IsHurdleRegression() ||
				IsHurdleGammaVaryingShape();
		}

		/*! \brief The underlying EGPD base type of a (possibly hurdle / hurdle-regression) EGPD likelihood, i.e. with any "hurdle_" prefix and "regression_" token stripped. */
		const string_t& EGPDBaseType() const {
			return egpd_base_type_;
		}

		/*! \brief True for zero-inflated count likelihoods (constant or regression structural-zero model). The base count component can itself generate zeros. */
		bool IsZeroInflatedCount() const {
			return likelihood_type_ == "zero_inflated_poisson" || likelihood_type_ == "zero_inflated_regression_poisson" ||
				likelihood_type_ == "zero_inflated_negative_binomial" || likelihood_type_ == "zero_inflated_regression_negative_binomial" ||
				likelihood_type_ == "zero_inflated_negative_binomial_1" || likelihood_type_ == "zero_inflated_regression_negative_binomial_1";
		}

		/*! \brief True for zero-inflated COUNT likelihoods with a regression (fixed-effects) structural-zero model: pi_i = logit^{-1}(x_i^T alpha)
		* via a second fixed-effects-only location-parameter block (zeta). Unlike the hurdle case, the count base and the zero model COUPLE at
		* zero counts (l_{eta,zeta} != 0, dJ_eta/dzeta != 0). */
		bool IsZeroInflatedCountRegression() const {
			return likelihood_type_ == "zero_inflated_regression_poisson" || likelihood_type_ == "zero_inflated_regression_negative_binomial" ||
				likelihood_type_ == "zero_inflated_regression_negative_binomial_1";
		}

		/*! \brief The underlying constant-zero count type for a zero-inflated count regression likelihood (with the "regression_" token removed). */
		const string_t& ZICountRegressionBaseType() const {
			return regression_base_type_;
		}

		/*! \brief Stable log(exp(a) + exp(b)) */
		static inline double LogAddExpStable(double a, double b) {
			const double m = a > b ? a : b;
			if (!std::isfinite(m)) return m;
			return m + std::log1p(std::exp(-std::fabs(a - b)));
		}

		EGPDVariant GetEGPDVariant() const {
			return egpd_variant_;
		}

		EGPDParams GetEGPDParams() const {
			const string_t& base = EGPDBaseType();
			EGPDParams pars;
			pars.shape_shift = aux_pars_[0];
			if (base == "egpd_power") pars.kappa = aux_pars_[1];
			else if (base == "egpd_power_mixture") {
				pars.kappa1 = aux_pars_[1]; pars.delta_kappa = aux_pars_[2]; pars.odds = aux_pars_[3];
			}
			else if (base == "egpd_beta") pars.delta = aux_pars_[1];
			else if (base == "egpd_power_beta") { pars.delta = aux_pars_[1]; pars.kappa = aux_pars_[2]; }
			return pars;
		}

		/*! \brief Number of base (non-structural-zero) auxiliary parameters for a hurdle EGPD likelihood. */
		int NumEGPDBaseAuxPars() const {
			const string_t base = EGPDBaseType();
			if (base == "gpd") return 1;
			if (base == "egpd_power" || base == "egpd_beta") return 2;
			if (base == "egpd_power_beta") return 3;
			return 4;// egpd_power_mixture
		}

		EGPDDerivatives EvaluateEGPD(double y, double eta) const {
			EGPDDerivatives result;
			CalcEGPDLogLikAndDerivatives(y, eta, GetEGPDParams(), GetEGPDVariant(), &result);
			return result;
		}

		/*!
		* \brief Log-density of the EGPD for the test negative log-likelihood. A response outside the support has density
		*		zero, a numerical failure gives NaN, which the adaptive Gauss-Hermite quadrature reports as an evaluation failure
		*/
		double EGPDLogDensityForTestLogLik(double y, double eta) const {
			const auto result = EvaluateEGPD(y, eta);
			if (result.status == EGPDEvalStatus::kValid) {
				return result.log_likelihood;
			}
			if (result.status == EGPDEvalStatus::kOutsideFiniteEndpoint ||
				(result.status == EGPDEvalStatus::kInvalidResponse && std::isfinite(y))) {
				return -std::numeric_limits<double>::infinity();
			}
			return std::numeric_limits<double>::quiet_NaN();
		}

		// The EGPD unit-scale moments depend only on the BASE EGPD auxiliary parameters (those read by
		// GetEGPDParams(), i.e. the leading NumEGPDBaseAuxPars() entries of aux_pars_), not on the location, the
		// data, or a hurdle structural-zero parameter p0. They require numerical quadrature, so they are cached.
		// Note: the cache key must be indexed by NumEGPDBaseAuxPars() and not by num_aux_pars_ -- the latter is 5
		// for 'hurdle_egpd_power_mixture' and would write past the end of the kMaxEGPDAuxPars(=4)-sized array.
		// Refresh this cache only in single-threaded parameter update paths; response-scale consumers can then
		// safely read it concurrently.
		bool EGPDMomentsCacheMatchesAuxPars() const {
			if (!egpd_moments_cache_initialized_) return false;
			const int nb = NumEGPDBaseAuxPars();
			CHECK(nb <= kMaxEGPDAuxPars);
			for (int i = 0; i < nb; ++i) {
				if (egpd_moments_cache_aux_[i] != aux_pars_[i]) return false;
			}
			return true;
		}

		void RefreshEGPDMomentsCache() {
			egpd_moments_cache_ = CalcEGPDUnitScaleMoments(GetEGPDParams(), GetEGPDVariant());
			const int nb = NumEGPDBaseAuxPars();
			CHECK(nb <= kMaxEGPDAuxPars);
			for (int i = 0; i < nb; ++i) egpd_moments_cache_aux_[i] = aux_pars_[i];
			egpd_moments_cache_initialized_ = true;
		}

		const EGPDMoments& GetEGPDMoments() const {
			CHECK(EGPDMomentsCacheMatchesAuxPars());
			return egpd_moments_cache_;
		}

		bool IsGaussianLikelihood() const {
			return(likelihood_type_ == "gaussian" || likelihood_type_ == "gaussian_latent");
		}

		/*!
		* \brief True for both heteroscedastic Gaussian likelihoods ('gaussian_heteroscedastic' and 'gaussian_heteroscedastic_fixed_and_random').
		*		These two likelihoods share the same location parameter layout (location_par[i] = mean, location_par[i + num_data_] = log-error variance)
		*		and thus the same likelihood / gradient / information formulas wrt the location parameter. They differ in how the
		*		log-error variance block is obtained: exclusively from fixed effects for 'gaussian_heteroscedastic' vs. from the sum of fixed
		*		and random effects for 'gaussian_heteroscedastic_fixed_and_random' (num_sets_re_ = 1 vs. 2, respectively)
		*/
		bool IsGaussianHeteroscedastic() const {
			return(likelihood_type_ == "gaussian_heteroscedastic" || likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random");
		}

		/*!
		* \brief True for the heteroscedastic zero-censored power-transformed normal likelihood, where the standard deviation
		*		of the latent normal variable is modeled by a second, fixed-effects-only location parameter block
		*		(location_par[i + num_data_] = log(sigma_i)) instead of by the auxiliary parameter "sigma"
		*/
		bool IsZeroCensPowNormHetero() const {
			return(likelihood_type_ == "zero_censored_power_transformed_normal_heteroscedastic");
		}

		/*! \brief True for both zero-censored power-transformed normal likelihoods (homoscedastic and heteroscedastic) */
		bool IsZeroCensPowNorm() const {
			return(likelihood_type_ == "zero_censored_power_transformed_normal" || IsZeroCensPowNormHetero());
		}

		/*!
		* \brief True if the set 'igp' of fixed effects (location_par[i + igp * num_data_]) is the logarithm of a scale parameter:
		*		the log-error variance of the heteroscedastic Gaussian likelihoods and the log(sigma) of
		*		'zero_censored_power_transformed_normal_heteroscedastic'. The step length of the corresponding linear regression
		*		coefficients is limited like the one of the covariance parameters, which are also optimized on the log-scale,
		*		see 'MaximalLearningRateCoef' in re_model_template.h
		*/
		bool FixedEffectsSetIsLogScaleParameter(int igp) const {
			return(igp == 1 && (IsGaussianHeteroscedastic() || IsZeroCensPowNormHetero()));
		}

		/*!
		* \brief True for likelihoods whose extra, fixed-effects-only location parameter blocks need a SEPARATELY calculated
		*		diagonal of (Sigma^-1 + W)^-1 for their gradient ('gaussian_heteroscedastic' and
		*		'zero_censored_power_transformed_normal_heteroscedastic'). Used to force the calculation of that diagonal
		*		in the gradient functions also when it is not needed for the mean / eta block
		*/
		bool ExtraFEBlocksNeedSigmaIPlusWInvDiag() const {
			return(likelihood_type_ == "gaussian_heteroscedastic" || IsZeroCensPowNormHetero());
		}

		/*!
		* \brief True for likelihoods with one or more extra, fixed-effects-only blocks of the location parameter (the blocks
		*		at location_par[i + igp * num_data_] for igp >= num_sets_re_): the log-error variance of 'gaussian_heteroscedastic',
		*		the log(sigma) of 'zero_censored_power_transformed_normal_heteroscedastic', the structural-zero predictor of a
		*		hurdle / zero-inflated count regression, and the log(shape) of the varying-shape gamma likelihoods (which is a
		*		THIRD block for 'hurdle_regression_gamma_varying_shape'), and the log(dispersion) of the varying-dispersion
		*		Tweedie likelihoods. The gradient of all of these is calculated by 'CalcExtraFEBlocksFixedEffectGrad'.
		*		NOTE: this excludes 'gaussian_heteroscedastic_fixed_and_random', whose second block is a genuine second set of
		*		random effects (num_sets_re_ == 2) and is handled by the loops over 'num_sets_re_'
		*/
		bool HasExtraFEBlocks() const {
			return(likelihood_type_ == "gaussian_heteroscedastic" || IsZeroCensPowNormHetero() || IsRegressionZeroModel() ||
				HasVaryingShapeBlock() || IsTweedieVaryingDispersion());
		}

		/*!
		* \brief True if 'CalcExtraFEBlocksFixedEffectGrad' reads its 'diag' argument, i.e. if at least one extra block has a
		*		log-determinant term. False only for a zero model that contributes nothing but the direct score (a hurdle
		*		regression, which decouples exactly, or a zero-inflated count regression whose coupled terms are dropped).
		*		Lets a caller skip an expensive calculation of that diagonal
		* \param include_coupled_zi_terms As in 'CalcExtraFEBlocksFixedEffectGrad'
		*/
		bool ExtraFEBlocksGradNeedDiag(bool include_coupled_zi_terms) const {
			if (iid_model_) {
				return false;// no random effect / mode at all, so both correction terms vanish
			}
			if (HasVaryingShapeBlock() || IsTweedieVaryingDispersion()) {
				return true;// the log(shape) / log(dispersion) block couples with eta (dJ_eta/dzeta != 0), also for a hurdle regression
			}
			return(!IsRegressionZeroModel() || (!IsHurdleRegression() && include_coupled_zi_terms));
		}

		/*!
		* \brief True if 'CalcExtraFEBlocksFixedEffectGrad' reads its 'impl' argument, i.e. if at least one extra block has an
		*		implicit-through-the-mode term. Additionally false for 'gaussian_heteroscedastic', whose extra block has no
		*		mode at all (l_eta_zeta = 0)
		* \param include_coupled_zi_terms As in 'CalcExtraFEBlocksFixedEffectGrad'
		*/
		bool ExtraFEBlocksGradNeedImpl(bool include_coupled_zi_terms) const {
			return(ExtraFEBlocksGradNeedDiag(include_coupled_zi_terms) && likelihood_type_ != "gaussian_heteroscedastic");
		}

		/*!
		* \brief Pick the diagonal of (Sigma^-1+W)^-1 that the extra blocks' log-determinant term has to use, for the
		*		approximations that calculate a separate estimate of it for those blocks. The heteroscedastic likelihoods use
		*		the separate estimate, since for them the eta block's version is not usable (dJ_eta/deta vanishes where it
		*		matters, see 'ExtraFEBlocksNeedSigmaIPlusWInvDiag'), whereas a zero-model regression and the varying-shape
		*		gamma likelihoods use the eta block's version (for which no separate estimate is calculated in the first place)
		* \param eta_block_diag The diagonal calculated for the eta block
		* \param extra_block_diag The diagonal calculated separately for the extra blocks
		*/
		const vec_t& ExtraFEBlocksDiag(const vec_t& eta_block_diag, const vec_t& extra_block_diag) const {
			return ExtraFEBlocksNeedSigmaIPlusWInvDiag() ? extra_block_diag : eta_block_diag;
		}

		/*!
		* \brief True if the extra blocks' log-determinant term reads the ETA block's diagonal of (Sigma^-1+W)^-1 (see
		*		'ExtraFEBlocksDiag'). The approximations that calculate that diagonal only when the eta block itself needs it
		*		must additionally calculate it when this is true and the gradient wrt the fixed effects is requested
		* \param include_coupled_zi_terms As in 'CalcExtraFEBlocksFixedEffectGrad'
		*/
		bool ExtraFEBlocksNeedEtaBlockDiag(bool include_coupled_zi_terms) const {
			return(HasExtraFEBlocks() && ExtraFEBlocksGradNeedDiag(include_coupled_zi_terms) && !ExtraFEBlocksNeedSigmaIPlusWInvDiag());
		}

		/*!
		* \brief Set the type of likelihood
		* \param type Likelihood name
		*/
		void SetLikelihood(const string_t& type) {
			string_t likelihood = ParseLikelihoodAliasModeRefinement(type);
			likelihood = ParseLikelihoodAlias(likelihood);
			likelihood = ParseLikelihoodAliasModeFindingMethod(likelihood);
			if (SUPPORTED_LIKELIHOODS_.find(likelihood) == SUPPORTED_LIKELIHOODS_.end()) {
				Log::REFatal("Likelihood of type '%s' is not supported.", likelihood.c_str());
			}
			likelihood_type_ = likelihood;
			CacheLikelihoodTypeDerivedQuantities();
			SetCholFactPatternAnalyzedFalse();
			DetermineWhetherToCapChangeModeNewton();
		}

		/*!
		* \brief True if likelihood type is supported
		*/
		bool LikelihoodSupported(const string_t& type) {
			string_t likelihood = ParseLikelihoodAlias(type);
			return(SUPPORTED_LIKELIHOODS_.find(likelihood) != SUPPORTED_LIKELIHOODS_.end());
		}

		bool UseFisherForModeFinding() const {
			return use_fisher_for_mode_finding_ || (approximation_type_  == "fisher_laplace");
		}

		/*!
		* \brief Returns the number of sets of random effects / GPs. This is larger than 1, e.g., heteroscedastic models
		*/
		int GetNumSetsRE() const {
			return(num_sets_re_);
		}

		/*!
		* \brief Returns the number of sets of fixed effects (covariates / boosting scores). This is larger than num_sets_re_
		*		 for likelihoods where some location parameter blocks are related to fixed effects only (no random effects / GPs), e.g., 'gaussian_heteroscedastic'
		*/
		int GetNumSetsFixedEffects() const {
			return(num_sets_fixed_effects_);
		}

		/*!
		* \brief Returns the dimension of the mode per parameter / number of sets of random effects / GPs
		*/
		data_size_t GetDimModePerSetsRE() const {
			return(dim_mode_per_set_re_);
		}

		/*!
		* \brief True if this likelihood requires latent predictive variances for predicting response means
		* \return need_pred_latent_var_for_response_mean_
		*/
		bool NeedPredLatentVarForResponseMean() const {
			return(need_pred_latent_var_for_response_mean_);
		}

		/*!
		* \brief Set chol_fact_pattern_analyzed_ to false
		*/
		void SetCholFactPatternAnalyzedFalse() {
			chol_fact_pattern_analyzed_ = false;
			chol_fact_mode_jacobian_pattern_analyzed_ = false;
#ifdef USE_CUDSS
			chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_.Release();
			chol_fact_vecchia_on_gpu_only_ = false;
			SigmaI_plus_W_vecchia_ = sp_mat_t();
#endif
		}

		/*!
		* \brief True if the matrix "W" that is used for the approximation of the marginal likelihood is not the observed
		*		Hessian of the negative log-likelihood wrt the mode. The mode is a root of the exact score equation
		*		Z^T * l'(mode) = Sigma^-1 * mode also in this case (Fisher scoring converges to that root), so the implicit
		*		function theorem gives d mode / dtheta = -(Sigma^-1 + observed Hessian)^-1 * dSigma^-1/dtheta * mode, i.e.
		*		the derivatives through the mode need the observed Hessian and not "W", see 'CalcObservedHessianLogLik'
		*		The two matrices differ when "W" is the Fisher information ('approximation_type_' = "fisher_laplace"), when
		*		it depends on the mode ('grad_information_wrt_mode_non_zero_', otherwise there is no derivative through the
		*		mode at all), and when it is not replaced by the observed Hessian after the mode finding
		*		('information_changes_after_mode_finding_', which is the default of the zero-inflated count likelihoods and
		*		of 'negative_binomial_1'). An explicit list of likelihoods is used instead of these conditions since the
		*		Fisher information also equals the observed Hessian for canonical links such as 'bernoulli_logit'.
		*		Only 'CalcGradNegMargLikelihoodLaplaceApproxVecchia' implements this, which currently covers every case:
		*		the likelihood below has num_sets_re_ = 2 and is restricted to a Vecchia approximation in
		*		'DetermineCovarianceParameterIndicesNumCovPars'. 'CheckModeJacobianIsImplemented' guards the other versions
		*/
		bool ModeJacobianDiffersFromInformation() const {
			return(likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random" && approximation_type_ == "fisher_laplace");
		}

		/*!
		* \brief Raise an error if the derivatives through the mode need the observed Hessian of the negative log-likelihood
		*		but the calling routine does not implement this, see 'ModeJacobianDiffersFromInformation'
		* \param caller Name of the calling function
		*/
		void CheckModeJacobianIsImplemented(const char* caller) const {
			if (ModeJacobianDiffersFromInformation() && grad_information_wrt_mode_non_zero_) {
				Log::REFatal("%s: the derivatives through the mode need the observed Hessian of the negative log-likelihood "
					"for likelihood = '%s', which is currently only implemented for the Vecchia approximation ", caller, likelihood_type_.c_str());
			}
		}

		/*!
		* \brief Calculate the observed Hessian of the negative log-likelihood wrt the mode, both on the data scale
		*		(used for the gradient wrt the fixed effects) and as a matrix on the mode scale. This is the Jacobian
		*		of the score whose root is the mode, see 'ModeJacobianDiffersFromInformation'
		* \param y_data Response variable data
		* \param location_par Location parameter (random plus fixed effects)
		*/
		void CalcObservedHessianLogLik(const double* y_data,
			const double* location_par) {
			CHECK(ModeJacobianDiffersFromInformation());
			CHECK(num_sets_re_ == 2);
			observed_hessian_ll_data_scale_ = vec_t(num_data_ * 2);
			observed_hessian_off_diag_ll_data_scale_ = vec_t(num_data_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
			for (data_size_t i = 0; i < num_data_; ++i) {
				SecondDerivNegLogLikGaussianHeteroscedastic(y_data[i], location_par[i], location_par[i + num_data_],
					observed_hessian_ll_data_scale_[i], observed_hessian_ll_data_scale_[i + num_data_], observed_hessian_off_diag_ll_data_scale_[i]);
				if (has_weights_) {
					observed_hessian_ll_data_scale_[i] *= weights_[i];
					observed_hessian_ll_data_scale_[i + num_data_] *= weights_[i];
					observed_hessian_off_diag_ll_data_scale_[i] *= weights_[i];
				}
			}
			vec_t diag_mode_scale(dim_mode_), off_diag_mode_scale(dim_mode_per_set_re_);
			if (use_random_effects_indices_of_data_) {
				ReduceToModeScale(observed_hessian_ll_data_scale_, diag_mode_scale);
				CalcZtVGivenIndices(num_data_, dim_mode_per_set_re_, random_effects_indices_of_data_,
					observed_hessian_off_diag_ll_data_scale_.data(), off_diag_mode_scale.data(), true);
			}
			else {
				diag_mode_scale = observed_hessian_ll_data_scale_;
				off_diag_mode_scale = observed_hessian_off_diag_ll_data_scale_;
			}
			observed_hessian_ll_mat_ = sp_mat_t(dim_mode_, dim_mode_);
			std::vector<Triplet_t> triplets(dim_mode_per_set_re_ * 4);
#pragma omp parallel for schedule(static)
			for (int i = 0; i < dim_mode_; ++i) {
				triplets[i] = Triplet_t(i, i, diag_mode_scale[i]);
			}
#pragma omp parallel for schedule(static)
			for (int i = 0; i < dim_mode_per_set_re_; ++i) {
				triplets[dim_mode_ + i] = Triplet_t(i, i + dim_mode_per_set_re_, off_diag_mode_scale[i]);
				triplets[dim_mode_ + dim_mode_per_set_re_ + i] = Triplet_t(i + dim_mode_per_set_re_, i, off_diag_mode_scale[i]);
			}
			observed_hessian_ll_mat_.setFromTriplets(triplets.begin(), triplets.end());
		}//end CalcObservedHessianLogLik

		/*!
		* \brief Returns the type of the response variable (label). Either "double" or "int"
		*/
		string_t label_type() const {
			if (likelihood_type_ == "bernoulli_probit" || likelihood_type_ == "bernoulli_logit" ||
				likelihood_type_ == "poisson" || likelihood_type_ == "negative_binomial" || likelihood_type_ == "negative_binomial_1" ||
				IsZeroInflatedCount()) {
				return("int");
			}
			else {
				return("double");
			}
		}

		/*!
		* \brief Returns the number of CG steps when the CG method was last run
		*/
		int GetNumCGSteps() const {
			return(num_cg_steps_last_);
		}

		/*!
		* \brief Returns the number of CG steps when the CG method was last run for the SLQ method
		*/
		int GetNumCGStepsTridiag() const {
			return(num_cg_steps_tridiag_last_);
		}

		/*!
		* \brief Record a run of a conjugate gradient algorithm of the iterative methods for a Vecchia-Laplace approximation
		* \param num_steps Number of iterations of the run
		* \param converged False if the run has reached the maximal number of iterations without convergence
		* \param has_NA_or_Inf True if NA or Inf has occurred (the run has then not converged either)
		* \param tridiag If true, the run solves for several right-hand sides at once (stochastic Lanczos quadrature)
		*/
		void RecordCGRun(int num_steps,
			bool converged,
			bool has_NA_or_Inf,
			bool tridiag) {
#pragma omp critical(record_cg_run)// the runs for the simulation-based predictive variances are carried out in parallel
			{
				if (tridiag) {
					num_cg_steps_tridiag_last_ = num_steps;
					// for several right-hand sides, a tolerance that has not been met is also reported as NA or Inf
					cg_statistics_tridiag_.Add(num_steps, !converged || has_NA_or_Inf, false);
				}
				else {
					num_cg_steps_last_ = num_steps;
					cg_statistics_.Add(num_steps, !converged || has_NA_or_Inf, has_NA_or_Inf);
			if (cg_runs_for_newton_step_) {
				cg_statistics_newton_.Add(num_steps, !converged || has_NA_or_Inf, has_NA_or_Inf);
			}
				}
			}
		}

		/*!
		* \brief Cholesky factorization of Sigma^-1 + W in the mode finding of the Vecchia-Laplace approximation: on the GPU if
		*		the GPU is used and GPBoost has been built with cuDSS, otherwise on the CPU in chol_fact_SigmaI_plus_ZtWZ_vecchia_.
		*		A factor on the GPU serves the solves and the log-determinant of the mode finding; the calculations after the mode
		*		finding factorize the matrix on the CPU when they need the factor, see 'CholFactSigmaIPlusWVecchiaOnCPU()'
		* \return False if the matrix is not positive definite
		*/
		bool FactorizeSigmaIPlusWVecchia(const sp_mat_t& SigmaI_plus_W) {
#ifdef USE_CUDSS
			chol_fact_vecchia_on_gpu_only_ = FactorizeSigmaIPlusWVecchiaGPU(SigmaI_plus_W);
			if (chol_fact_vecchia_on_gpu_only_) {
				return true;
			}
#endif
			return FactorizeSigmaIPlusWVecchiaCPU(SigmaI_plus_W);
		}

		/*! \brief Cholesky factorization of Sigma^-1 + W on the CPU in chol_fact_SigmaI_plus_ZtWZ_vecchia_ */
		bool FactorizeSigmaIPlusWVecchiaCPU(const sp_mat_t& SigmaI_plus_W) {
			if (!chol_fact_pattern_analyzed_) {
				GPB_PHASE_TIMER("sparse_chol_analyze");
				chol_fact_SigmaI_plus_ZtWZ_vecchia_.analyzePattern(SigmaI_plus_W);
				chol_fact_pattern_analyzed_ = true;
			}
			GPB_PHASE_TIMER("sparse_chol_factorize");
			chol_fact_SigmaI_plus_ZtWZ_vecchia_.factorize(SigmaI_plus_W);//This is the bottleneck for large data
			return chol_fact_SigmaI_plus_ZtWZ_vecchia_.info() == Eigen::Success;
		}

		/*! \brief (Sigma^-1 + W)^-1 rhs with the factor of the last call of 'FactorizeSigmaIPlusWVecchia()' for SigmaI_plus_W */
		vec_t SolveSigmaIPlusWVecchia([[maybe_unused]] const sp_mat_t& SigmaI_plus_W,
			const vec_t& rhs) {
#ifdef USE_CUDSS
			if (chol_fact_vecchia_on_gpu_only_) {
				GPUOperationAttempt attempt(GPUOperation::kSparseCholesky);
				vec_t solution(rhs.size());
				if (chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_.Solve(rhs.data(), solution.data())) {
					attempt.Completed();
					return solution;
				}
				FactorizeSigmaIPlusWVecchiaCPUAfterGPUFailure(SigmaI_plus_W);
			}
#endif
			return chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(rhs);
		}

		/*!
		* \brief Logarithm of the determinant of the Cholesky factor of the last call of 'FactorizeSigmaIPlusWVecchia()' for
		*		SigmaI_plus_W, i.e., half the log-determinant of Sigma^-1 + W
		*/
		double LogDetCholFactSigmaIPlusWVecchia([[maybe_unused]] const sp_mat_t& SigmaI_plus_W) {
#ifdef USE_CUDSS
			if (chol_fact_vecchia_on_gpu_only_) {
				GPUOperationAttempt attempt(GPUOperation::kSparseCholesky);
				double log_det_L;
				if (chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_.LogDeterminantL(log_det_L)) {
					attempt.Completed();
					return log_det_L;
				}
				FactorizeSigmaIPlusWVecchiaCPUAfterGPUFailure(SigmaI_plus_W);
			}
#endif
			return LogDetCholFactor(chol_fact_SigmaI_plus_ZtWZ_vecchia_);
		}

		/*!
		* \brief Factorizes Sigma^-1 + W of the last mode finding on the CPU if it has been factorized only on the GPU; called by
		*		the calculations after the mode finding that use chol_fact_SigmaI_plus_ZtWZ_vecchia_
		*/
		void CholFactSigmaIPlusWVecchiaOnCPU() {
#ifdef USE_CUDSS
			if (chol_fact_vecchia_on_gpu_only_) {
				FactorizeSigmaIPlusWVecchiaCPU(SigmaI_plus_W_vecchia_);
				CheckCholeskyFactorization(chol_fact_SigmaI_plus_ZtWZ_vecchia_, "CholFactSigmaIPlusWVecchiaOnCPU");
				chol_fact_vecchia_on_gpu_only_ = false;
				SigmaI_plus_W_vecchia_ = sp_mat_t();
			}
#endif
		}

#ifdef USE_CUDSS
		/*!
		* \brief Cholesky factorization of Sigma^-1 + W on the GPU with cuDSS. The pattern is analyzed in the first call after
		*		'SetCholFactPatternAnalyzedFalse()'
		* \return False if the GPU is not used or fails, or if the matrix is not positive definite; the CPU then factorizes it
		*/
		bool FactorizeSigmaIPlusWVecchiaGPU(const sp_mat_t& SigmaI_plus_W) {
			if (!use_gpu_ || chol_vecchia_gpu_failed_ || omp_in_parallel() || !SparseCholeskyDevice::Available()) {
				return false;
			}
			GPUOperationAttempt attempt(GPUOperation::kSparseCholesky);
			// The lower triangle in CSR format consists of the entries of each column of the symmetric matrix up to the diagonal
			const int n = (int)SigmaI_plus_W.rows();
			const int* outer = SigmaI_plus_W.outerIndexPtr();
			const int* inner = SigmaI_plus_W.innerIndexPtr();
			std::vector<int>& row_ptr = chol_vecchia_gpu_lower_row_ptr_;
			if (!chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_.Analyzed()) {
				GPB_PHASE_TIMER("gpu_sparse_chol_analyze");
				row_ptr.assign(n + 1, 0);
				for (int i = 0; i < n; ++i) {
					const int* diagonal = std::lower_bound(inner + outer[i], inner + outer[i + 1], i);
					CHECK(diagonal != inner + outer[i + 1] && *diagonal == i);
					row_ptr[i + 1] = row_ptr[i] + (int)(diagonal - (inner + outer[i])) + 1;
				}
				std::vector<int> col_idx(row_ptr[n]);
				for (int i = 0; i < n; ++i) {
					std::copy(inner + outer[i], inner + outer[i] + (row_ptr[i + 1] - row_ptr[i]), col_idx.data() + row_ptr[i]);
				}
				if (!chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_.Analyze(n, row_ptr.data(), col_idx.data(), row_ptr[n])) {
					DisableGPUCholFactVecchia();
					return false;
				}
			}
			std::vector<double> values(row_ptr[n]);
			const double* all_values = SigmaI_plus_W.valuePtr();
#pragma omp parallel for schedule(static)
			for (int i = 0; i < n; ++i) {
				std::copy(all_values + outer[i], all_values + outer[i] + (row_ptr[i + 1] - row_ptr[i]), values.data() + row_ptr[i]);
			}
			GPB_PHASE_TIMER("gpu_sparse_chol_factorize");
			bool positive_definite;
			if (!chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_.Factorize(values.data(), positive_definite)) {
				DisableGPUCholFactVecchia();
				return false;
			}
			attempt.Completed();
			return positive_definite;
		}

		/*! \brief After a failure of the GPU, Sigma^-1 + W is factorized on the CPU, also in all later factorizations */
		void DisableGPUCholFactVecchia() {
			Log::REDebug("The sparse Cholesky factorization on the GPU has failed; it is computed on the CPU from now on");
			chol_vecchia_gpu_failed_ = true;
			chol_fact_vecchia_on_gpu_only_ = false;
			chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_.Release();
		}

		/*! \brief Factorization of Sigma^-1 + W on the CPU when the factor on the GPU cannot be used */
		void FactorizeSigmaIPlusWVecchiaCPUAfterGPUFailure(const sp_mat_t& SigmaI_plus_W) {
			DisableGPUCholFactVecchia();
			FactorizeSigmaIPlusWVecchiaCPU(SigmaI_plus_W);
			CheckCholeskyFactorization(chol_fact_SigmaI_plus_ZtWZ_vecchia_, "FactorizeSigmaIPlusWVecchiaCPUAfterGPUFailure");
		}
#endif

		/*!
		* \brief Solve (Sigma^-1 + W) u = rhs as CGVecchiaLaplaceVec() with the operators B_rm_, B_t_D_inv_rm_, and D_inv_plus_W_B_rm_
		*		and W = information_ll_ on the GPU, if the GPU is used and supports the preconditioner
		* \return False if the system has not been solved on the GPU; it then has to be solved on the CPU
		*/
		bool TryCGVecchiaLaplaceVecGPU([[maybe_unused]] const vec_t& rhs,
			[[maybe_unused]] vec_t& u,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] int cg_max_num_it,
			[[maybe_unused]] bool initialize_to_zero,
			[[maybe_unused]] double delta_conv,
			[[maybe_unused]] const CGConvergenceParams& conv_params,
			[[maybe_unused]] int& num_cg_steps,
			[[maybe_unused]] bool& cg_converged) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "vadu") {
				return CGVecchiaLaplaceVecGPU(cg_device_, information_ll_, B_rm_, B_t_D_inv_rm_, vecchia_factors_version_,
					D_inv_plus_W_B_rm_, vadu_preconditioner_version_, rhs, u, has_NA_or_Inf, cg_max_num_it, initialize_to_zero, delta_conv,
					ZERO_RHS_CG_THRESHOLD, conv_params, &num_cg_steps, &cg_converged);
			}
#endif
			return false;
		}

		/*!
		* \brief Run CGTridiagVecchiaLaplace() for the probe vectors rand_vec_trace_P_ with the operators of TryCGVecchiaLaplaceVecGPU()
		*		on the GPU, if the GPU is used and supports the preconditioner; the solutions are written to SigmaI_plus_W_inv_Z_
		* \return False if the systems have not been solved on the GPU; they then have to be solved on the CPU
		*/
		bool TryCGTridiagVecchiaLaplaceGPU([[maybe_unused]] std::vector<vec_t>& Tdiags,
			[[maybe_unused]] std::vector<vec_t>& Tsubdiags,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] data_size_t num_data,
			[[maybe_unused]] int cg_max_num_it_tridiag,
			[[maybe_unused]] int& num_cg_steps,
			[[maybe_unused]] bool& cg_converged) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "vadu") {
				return CGTridiagVecchiaLaplaceGPU(cg_device_, information_ll_, B_rm_, B_t_D_inv_rm_, vecchia_factors_version_,
					D_inv_plus_W_B_rm_, vadu_preconditioner_version_, rand_vec_trace_P_, Tdiags, Tsubdiags, SigmaI_plus_W_inv_Z_, has_NA_or_Inf,
					num_data, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_, cg_convergence_params_, &num_cg_steps, &cg_converged);
			}
#endif
			return false;
		}

		/*!
		* \brief C = X^T diag(d) A for the cross-covariance A of the "fitc" preconditioner of the VIF approximation (X = A if 'X' is
		*		nullptr) on the GPU, if the GPU is used, with the copy of A that the conjugate gradient algorithms use
		* \return False if C has not been computed on the GPU; it then has to be computed on the CPU
		*/
		bool TryFITCPreconditionerProductGPU([[maybe_unused]] const den_mat_t& cross_cov_preconditioner,
			[[maybe_unused]] int64_t cross_cov_preconditioner_version,
			[[maybe_unused]] const vec_t& d,
			[[maybe_unused]] const den_mat_t* X,
			[[maybe_unused]] den_mat_t& C) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "fitc") {
				return FITCProductGPU(cg_device_, cross_cov_preconditioner, cross_cov_preconditioner_version, d, X, C);
			}
#endif
			return false;
		}

		/*!
		* \brief Solve (Sigma + W^-1) u = rhs of the VIF approximation as CGVIFLaplace_Version_SigmaPlusWinvVec() with the "fitc"
		*		preconditioner on the GPU, if the GPU is used. The operators are B_rm_, D_inv_B_rm_, and chol_ip_cross_cov, and the
		*		preconditioner consists of diagonal_approx_inv_preconditioner_, cross_cov_preconditioner (with the version
		*		'cross_cov_preconditioner_version', see RECompGP::SigmaVersion()), and chol_fact_woodbury_preconditioner_
		* \return False if the system has not been solved on the GPU; it then has to be solved on the CPU
		*/
		bool TryCGVIFLaplaceSigmaPlusWinvVecGPU([[maybe_unused]] const vec_t& diag_W_inv,
			[[maybe_unused]] const den_mat_t& chol_ip_cross_cov,
			[[maybe_unused]] const den_mat_t* cross_cov_preconditioner,
			[[maybe_unused]] int64_t cross_cov_preconditioner_version,
			[[maybe_unused]] const vec_t& rhs,
			[[maybe_unused]] vec_t& u,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] int cg_max_num_it,
			[[maybe_unused]] bool initialize_to_zero) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "fitc") {
				return CGVIFLaplaceSigmaPlusWinvVecGPU(cg_device_, diag_W_inv, D_inv_B_rm_, B_rm_, chol_ip_cross_cov, vecchia_factors_version_,
					chol_fact_woodbury_preconditioner_, *cross_cov_preconditioner, cross_cov_preconditioner_version,
					diagonal_approx_inv_preconditioner_, fitc_preconditioner_version_,
					rhs, u, has_NA_or_Inf, cg_max_num_it, initialize_to_zero, cg_delta_conv_, ZERO_RHS_CG_THRESHOLD, false, cg_convergence_params_);
			}
#endif
			return false;
		}

		/*!
		* \brief Number of systems of the VIF approximation that TryCGVIFLaplaceSigmaPlusWinvVecsGPU() ("fitc" preconditioner) or
		*		TryCGFVIFLaplaceVecsGPU() ("vifdu" preconditioner or none) solve together on the GPU, as many as fit into its free
		*		memory, or 0 if the GPU is not used for them
		*/
		int NumColumnsCGVIFLaplaceGPU() const {
#ifdef USE_CUDA_GP
			if (use_gpu_ && (cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none")) {
				return CGDevice::NumColumnsThatFit(dim_mode_);
			}
#endif
			return 0;
		}

		/*!
		* \brief Solve (Sigma + W^-1) u = rhs for the first 'num_columns' columns of 'rhs', each as CGVIFLaplace_Version_SigmaPlusWinvVec()
		*		with the "fitc" preconditioner, a starting value of 0, and the given settings does, together on the GPU if it is used.
		*		The operators are those of TryCGVIFLaplaceSigmaPlusWinvVecGPU()
		* \param[out] solutions Solutions in the first 'num_columns' columns (dim_mode_ x at least num_columns)
		* \param[out] has_NA_or_Inf True if NA or Inf has occurred in a system
		* \return False if the systems have not been solved on the GPU; they then have to be solved on the CPU
		*/
		bool TryCGVIFLaplaceSigmaPlusWinvVecsGPU([[maybe_unused]] const vec_t& diag_W_inv,
			[[maybe_unused]] const den_mat_t& chol_ip_cross_cov,
			[[maybe_unused]] const den_mat_t* cross_cov_preconditioner,
			[[maybe_unused]] int64_t cross_cov_preconditioner_version,
			[[maybe_unused]] const den_mat_t& rhs,
			[[maybe_unused]] int num_columns,
			[[maybe_unused]] den_mat_t& solutions,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] double delta_conv,
			[[maybe_unused]] bool run_in_parallel_do_not_report_non_convergence,
			[[maybe_unused]] const CGConvergenceParams& convergence_params) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "fitc") {
				std::vector<bool> NA_or_Inf;
				if (CGVIFLaplaceSigmaPlusWinvVecsGPU(cg_device_, diag_W_inv, D_inv_B_rm_, B_rm_, chol_ip_cross_cov, vecchia_factors_version_,
					chol_fact_woodbury_preconditioner_, *cross_cov_preconditioner, cross_cov_preconditioner_version,
					diagonal_approx_inv_preconditioner_, fitc_preconditioner_version_,
					rhs, num_columns, solutions, NA_or_Inf, cg_max_num_it_, delta_conv, ZERO_RHS_CG_THRESHOLD,
					run_in_parallel_do_not_report_non_convergence, convergence_params)) {
					has_NA_or_Inf = std::find(NA_or_Inf.begin(), NA_or_Inf.end(), true) != NA_or_Inf.end();
					return true;
				}
			}
#endif
			return false;
		}

		/*!
		* \brief Run CGTridiagVIFLaplace_Version_SigmaPlusWinv() for the probe vectors rand_vec_trace_I_ with the operators of
		*		TryCGVIFLaplaceSigmaPlusWinvVecGPU() on the GPU, if the GPU is used; the solutions are written to SigmaI_plus_W_inv_Z_
		* \return False if the systems have not been solved on the GPU; they then have to be solved on the CPU
		*/
		bool TryCGTridiagVIFLaplaceSigmaPlusWinvGPU([[maybe_unused]] const vec_t& diag_W_inv,
			[[maybe_unused]] const den_mat_t& chol_ip_cross_cov,
			[[maybe_unused]] const den_mat_t* cross_cov_preconditioner,
			[[maybe_unused]] int64_t cross_cov_preconditioner_version,
			[[maybe_unused]] std::vector<vec_t>& Tdiags,
			[[maybe_unused]] std::vector<vec_t>& Tsubdiags,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] data_size_t num_data,
			[[maybe_unused]] int cg_max_num_it_tridiag) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "fitc") {
				return CGTridiagVIFLaplaceSigmaPlusWinvGPU(cg_device_, diag_W_inv, D_inv_B_rm_, B_rm_, chol_ip_cross_cov, vecchia_factors_version_,
					chol_fact_woodbury_preconditioner_, *cross_cov_preconditioner, cross_cov_preconditioner_version,
					diagonal_approx_inv_preconditioner_, fitc_preconditioner_version_,
					rand_vec_trace_I_, Tdiags, Tsubdiags, SigmaI_plus_W_inv_Z_, has_NA_or_Inf, num_data, num_rand_vec_trace_,
					cg_max_num_it_tridiag, cg_delta_conv_, cg_convergence_params_);
			}
#endif
			return false;
		}

		/*!
		* \brief Solve (Sigma^-1 + W) u = rhs of the VIF approximation as CGFVIFLaplaceVec() with the "vifdu" preconditioner or none
		*		on the GPU, if the GPU is used. The operators are B_rm_, B_t_D_inv_rm_, D_inv_B_rm_, information_ll_, cross_cov, and
		*		chol_fact_sigma_woodbury, and the "vifdu" preconditioner consists of W_D_inv_inv and
		*		chol_fact_sigma_woodbury_woodbury. The other parameters are those of CGFVIFLaplaceVec()
		* \return False if the system has not been solved on the GPU; it then has to be solved on the CPU
		*/
		bool TryCGFVIFLaplaceVecGPU([[maybe_unused]] const chol_den_mat_t& chol_fact_sigma_woodbury,
			[[maybe_unused]] const den_mat_t* cross_cov,
			[[maybe_unused]] const vec_t& W_D_inv_inv,
			[[maybe_unused]] const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
			[[maybe_unused]] const vec_t& rhs,
			[[maybe_unused]] vec_t& u,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] int cg_max_num_it,
			[[maybe_unused]] bool initialize_to_zero,
			[[maybe_unused]] double delta_conv,
			[[maybe_unused]] bool run_in_parallel_do_not_report_non_convergence,
			[[maybe_unused]] const CGConvergenceParams& convergence_params) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none")) {
				return CGFVIFLaplaceVecGPU(cg_device_, information_ll_, B_rm_, B_t_D_inv_rm_, D_inv_B_rm_, *cross_cov, chol_fact_sigma_woodbury,
					vecchia_factors_version_, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, rhs, u, has_NA_or_Inf, cg_max_num_it,
					initialize_to_zero, delta_conv, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, run_in_parallel_do_not_report_non_convergence,
					convergence_params);
			}
#endif
			return false;
		}

		/*!
		* \brief Several systems (Sigma^-1 + W) u = rhs, each as TryCGFVIFLaplaceVecGPU() with a starting value of 0 and the given
		*		settings solves it, together on the GPU if it is used
		* \param[out] solutions Solutions in the first 'num_columns' columns (dim_mode_ x at least num_columns)
		* \param[out] has_NA_or_Inf True if NA or Inf has occurred in a system
		* \return False if the systems have not been solved on the GPU; they then have to be solved on the CPU
		*/
		bool TryCGFVIFLaplaceVecsGPU([[maybe_unused]] const chol_den_mat_t& chol_fact_sigma_woodbury,
			[[maybe_unused]] const den_mat_t* cross_cov,
			[[maybe_unused]] const vec_t& W_D_inv_inv,
			[[maybe_unused]] const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
			[[maybe_unused]] const den_mat_t& rhs,
			[[maybe_unused]] int num_columns,
			[[maybe_unused]] den_mat_t& solutions,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] double delta_conv,
			[[maybe_unused]] bool run_in_parallel_do_not_report_non_convergence,
			[[maybe_unused]] const CGConvergenceParams& convergence_params) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none")) {
				std::vector<bool> NA_or_Inf;
				if (CGFVIFLaplaceVecsGPU(cg_device_, information_ll_, B_rm_, B_t_D_inv_rm_, D_inv_B_rm_, *cross_cov, chol_fact_sigma_woodbury,
					vecchia_factors_version_, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, rhs, num_columns, solutions, NA_or_Inf,
					cg_max_num_it_, delta_conv, ZERO_RHS_CG_THRESHOLD, cg_preconditioner_type_, run_in_parallel_do_not_report_non_convergence,
					convergence_params)) {
					has_NA_or_Inf = std::find(NA_or_Inf.begin(), NA_or_Inf.end(), true) != NA_or_Inf.end();
					return true;
				}
			}
#endif
			return false;
		}

		/*!
		* \brief Run CGTridiagVIFLaplace() for the probe vectors rand_vec_trace_I_ with the operators of TryCGFVIFLaplaceVecGPU() on the
		*		GPU, if the GPU is used; the solutions are written to SigmaI_plus_W_inv_Z_
		* \return False if the systems have not been solved on the GPU; they then have to be solved on the CPU
		*/
		bool TryCGTridiagVIFLaplaceGPU([[maybe_unused]] const chol_den_mat_t& chol_fact_sigma_woodbury,
			[[maybe_unused]] const den_mat_t* cross_cov,
			[[maybe_unused]] const vec_t& W_D_inv_inv,
			[[maybe_unused]] const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
			[[maybe_unused]] std::vector<vec_t>& Tdiags,
			[[maybe_unused]] std::vector<vec_t>& Tsubdiags,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] data_size_t num_data,
			[[maybe_unused]] int cg_max_num_it_tridiag) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && (cg_preconditioner_type_ == "vifdu" || cg_preconditioner_type_ == "none")) {
				return CGTridiagVIFLaplaceGPU(cg_device_, information_ll_, B_rm_, B_t_D_inv_rm_, D_inv_B_rm_, *cross_cov, chol_fact_sigma_woodbury,
					vecchia_factors_version_, W_D_inv_inv, chol_fact_sigma_woodbury_woodbury, rand_vec_trace_I_, Tdiags, Tsubdiags,
					SigmaI_plus_W_inv_Z_, has_NA_or_Inf, num_data, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_,
					cg_preconditioner_type_, cg_convergence_params_);
			}
#endif
			return false;
		}

		/*!
		* \brief The Gram matrix (D^-1 B C)^T diag(s^2) (D^-1 B C) of the Woodbury matrix of the "vifdu" preconditioner on the GPU,
		*		if the GPU is used, from the operators of TryCGFVIFLaplaceVecGPU(), so that D^-1 B C is not uploaded
		* \return False if the Gram matrix has not been calculated on the GPU; it then has to be calculated on the CPU
		*/
		bool TryVIFDUGramGPU([[maybe_unused]] const chol_den_mat_t& chol_fact_sigma_woodbury,
			[[maybe_unused]] const den_mat_t* cross_cov,
			[[maybe_unused]] const vec_t& s,
			[[maybe_unused]] den_mat_t& gram) {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "vifdu") {
				const vec_t D_inv_diag = D_inv_rm_.diagonal();
				return VIFDUGramGPU(cg_device_, B_rm_, B_t_D_inv_rm_, D_inv_B_rm_, *cross_cov, chol_fact_sigma_woodbury,
					vecchia_factors_version_, D_inv_diag, s, gram);
			}
#endif
			return false;
		}

		/*!
		* \brief The Woodbury matrix sigma_woodbury - (D^-1 B C)^T diag(W_D_inv_sqrt^2) (D^-1 B C) of the "vifdu" preconditioner and
		*		its Cholesky factor, for the cross-covariance C, D^-1 B C in D_inv_B_cross_cov_, and W_D_inv_sqrt = (W + D^-1)^(-1/2)
		*/
		void CalcVIFDUWoodbury(const den_mat_t& sigma_woodbury,
			const den_mat_t* cross_cov,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			const vec_t& W_D_inv_sqrt,
			bool GPU_use,
			den_mat_t& sigma_woodbury_woodbury,
			chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
			const char* caller) {
			den_mat_t gram;
			if (!TryVIFDUGramGPU(chol_fact_sigma_woodbury, cross_cov, W_D_inv_sqrt, gram)) {
				const den_mat_t W_D_inv_sqrt_D_inv_B_cross_cov = W_D_inv_sqrt.asDiagonal() * D_inv_B_cross_cov_;
				GPBoost::matmul_AtDA(W_D_inv_sqrt_D_inv_B_cross_cov, nullptr, gram, GPU_use);
			}
			sigma_woodbury_woodbury = sigma_woodbury - gram;
			chol_fact_sigma_woodbury_woodbury.compute(sigma_woodbury_woodbury);
			CheckCholeskyFactorization(chol_fact_sigma_woodbury_woodbury, caller);
		}

		/*!
		* \brief Solve (Sigma^-1 + Z^T W Z) u = rhs as CGRandomEffectsVec() with the operators SigmaI_plus_ZtWZ_rm_ and its
		*		preconditioner on the GPU, if the GPU is used
		* \return False if the system has not been solved on the GPU; it then has to be solved on the CPU
		*/
		bool TryCGRandomEffectsVecGPU([[maybe_unused]] const vec_t& rhs,
			[[maybe_unused]] vec_t& u,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] int cg_max_num_it,
			[[maybe_unused]] double delta_conv,
			[[maybe_unused]] bool initialize_to_zero,
			[[maybe_unused]] bool run_in_parallel_do_not_report_non_convergence,
			[[maybe_unused]] int& num_cg_steps,
			[[maybe_unused]] const CGConvergenceParams& conv_params) {
#ifdef USE_CUDA_GP
			if (use_gpu_) {
				return CGRandomEffectsVecGPU(cg_device_, SigmaI_plus_ZtWZ_rm_, re_system_version_, rhs, u, has_NA_or_Inf, cg_max_num_it,
					delta_conv, initialize_to_zero, ZERO_RHS_CG_THRESHOLD, run_in_parallel_do_not_report_non_convergence,
					cg_preconditioner_type_, L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps,
					conv_params);
			}
#endif
			return false;
		}

		/*!
		* \brief Run CGTridiagRandomEffects() for the probe vectors rand_vec_trace_P_ with the operators of TryCGRandomEffectsVecGPU()
		*		on the GPU, if the GPU is used; the solutions are written to SigmaI_plus_ZtWZ_inv_RV_
		* \return False if the systems have not been solved on the GPU; they then have to be solved on the CPU
		*/
		bool TryCGTridiagRandomEffectsGPU([[maybe_unused]] std::vector<vec_t>& Tdiags,
			[[maybe_unused]] std::vector<vec_t>& Tsubdiags,
			[[maybe_unused]] bool& has_NA_or_Inf,
			[[maybe_unused]] int cg_max_num_it_tridiag,
			[[maybe_unused]] int& num_cg_steps) {
#ifdef USE_CUDA_GP
			if (use_gpu_) {
				return CGTridiagRandomEffectsGPU(cg_device_, SigmaI_plus_ZtWZ_rm_, re_system_version_, rand_vec_trace_P_, Tdiags, Tsubdiags,
					SigmaI_plus_ZtWZ_inv_RV_, has_NA_or_Inf, dim_mode_, num_rand_vec_trace_, cg_max_num_it_tridiag, cg_delta_conv_,
					cg_preconditioner_type_, L_SigmaI_plus_ZtWZ_rm_, P_SSOR_L_D_sqrt_inv_rm_, SigmaI_plus_ZtWZ_inv_diag_, num_cg_steps,
					cg_convergence_params_);
			}
#endif
			return false;
		}

		/*!
		* \brief Number of systems (Sigma^-1 + W) u = rhs that are solved together on the GPU by SolveVecchiaLaplacePredictionSystems(),
		*		as many as fit into its free memory, or 0 if the GPU is not used for them
		*/
		int NumColumnsCGVecchiaLaplaceGPU() const {
#ifdef USE_CUDA_GP
			if (use_gpu_ && cg_preconditioner_type_ == "vadu") {
				return CGDevice::NumColumnsThatFit(dim_mode_);
			}
#endif
			return 0;
		}

		/*!
		* \brief Solve (Sigma^-1 + W) u = rhs for the first 'num_columns' columns of 'rhs' with the settings of the predictions, as
		*		Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC() does for one column: together on the GPU if it is used,
		*		otherwise (or if the GPU fails) in parallel on the CPU
		* \param rhs Right-hand sides (dim_mode_ x at least num_columns)
		* \param num_columns Number of systems
		* \param[out] solutions Solutions in the first 'num_columns' columns (dim_mode_ x at least num_columns)
		* \param re_comps_cross_cov_cluster_i As for Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC()
		* \param[in,out] try_gpu If false, the systems are solved on the CPU. Set to false if the GPU fails, so that the later
		*		batches of a loop are solved on the CPU without trying the GPU again
		* \return True if NA or Inf has occurred in a system
		*/
		bool SolveVecchiaLaplacePredictionSystems(const den_mat_t& rhs,
			int num_columns,
			den_mat_t& solutions,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			bool& try_gpu) {
			if (try_gpu && use_gpu_ && cg_preconditioner_type_ == "vadu") {
#ifdef USE_CUDA_GP
				std::vector<bool> NA_or_Inf;
				std::vector<bool> converged;
				std::vector<int> num_cg_steps;
				if (CGVecchiaLaplaceVecsGPU(cg_device_, information_ll_, B_rm_, B_t_D_inv_rm_, vecchia_factors_version_,
					D_inv_plus_W_B_rm_, vadu_preconditioner_version_, rhs, num_columns, solutions, NA_or_Inf, cg_max_num_it_,
					cg_delta_conv_pred_, ZERO_RHS_CG_THRESHOLD, cg_convergence_params_pred_, num_cg_steps, converged)) {
					bool has_NA_or_Inf = false;
					for (int k = 0; k < num_columns; ++k) {
						RecordCGRun(num_cg_steps[k], converged[k], NA_or_Inf[k], false);
						has_NA_or_Inf = has_NA_or_Inf || NA_or_Inf[k];
					}
					return has_NA_or_Inf;
				}
#endif
				try_gpu = false;
			}
			bool has_NA_or_Inf = false;
#pragma omp parallel for schedule(static) reduction(||:has_NA_or_Inf)
			for (int k = 0; k < num_columns; ++k) {
				const vec_t rhs_k = rhs.col(k);
				vec_t solution(dim_mode_);
				bool has_NA_or_Inf_k = false;
				Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(cg_max_num_it_, re_comps_cross_cov_cluster_i, rhs_k, solution, true,
					has_NA_or_Inf_k, /*for_prediction=*/true);
				solutions.col(k) = solution;
				has_NA_or_Inf = has_NA_or_Inf || has_NA_or_Inf_k;
			}
			return has_NA_or_Inf;
		}

		/*! \brief Reset the statistics of 'RecordCGRun()' */
		void ResetCGStatistics() {
			cg_statistics_ = CGStatistics();
			cg_statistics_tridiag_ = CGStatistics();
			mode_finding_statistics_ = CGStatistics();
			cg_statistics_newton_ = CGStatistics();
			num_factorizations_cholesky_equivalent_ = 0.;
		}

		/*! \brief Statistics of the runs with one right-hand side since the last call to 'ResetCGStatistics()' */
		const CGStatistics& GetCGStatistics() const {
			return(cg_statistics_);
		}

		/*! \brief Statistics of the runs with several right-hand sides since the last call to 'ResetCGStatistics()' */
		const CGStatistics& GetCGStatisticsTridiag() const {
			return(cg_statistics_tridiag_);
		}

		/*!
		* \brief Floating-point operations of an iteration of the conjugate gradient algorithm with one right-hand side and the 'vadu'
		*		preconditioner for a Vecchia approximation: a product with B^T D^-1 B + W and two triangular solves with B
		* \return The floating-point operations, or 0 if the matrices of the iterative methods are not available
		*/
		double FlopsCGIterationVecchia() const {
			return(8. * (double)B_rm_.nonZeros() + 10. * (double)B_rm_.rows());
		}

		/*!
		* \brief Lower bound of the floating-point operations of a Cholesky factorization of Sigma^-1 + W for a Vecchia approximation:
		*		the sparsity pattern of B^T B contains the one of B, so the factor has at least the column counts of B, and the sum
		*		of their squares is at least nnz(B)^2 / n
		* \return The lower bound, or 0 if the matrices of the iterative methods are not available
		*/
		double FlopsFactorizationLowerBoundVecchia() const {
			const double nnz_B = (double)B_rm_.nonZeros();
			return(B_rm_.rows() > 0 ? nnz_B * nnz_B / (double)B_rm_.rows() : 0.);
		}

		/*!
		* \brief Floating-point operations of a Cholesky factorization of Sigma^-1 + W for a Vecchia approximation, from a symbolic
		*		analysis of the sparsity pattern of B^T B, without a numeric factorization and without forming B^T B. The cost of the
		*		analysis grows with the number of nonzeros of B but not with the fill-in. The flops hardly depend on which neighbors
		*		are chosen, but the analysis is repeated when the sparsity pattern changes
		* \return The floating-point operations, or 0 if the matrices of the iterative methods are not available
		*/
		double FlopsFactorizationVecchia() {
			if (B_rm_.rows() == 0 || B_rm_.nonZeros() == 0) {
				return 0.;
			}
			// The neighbors can be redetermined during the estimation, which changes the sparsity pattern but not the number of nonzeros
			uint64_t pattern_hash = 1469598103934665603ULL;
			auto add_to_hash = [&pattern_hash](uint64_t value) {
				pattern_hash ^= value;
				pattern_hash *= 1099511628211ULL;
			};
			for (Eigen::Index i = 0; i <= B_rm_.outerSize(); ++i) {
				add_to_hash((uint64_t)B_rm_.outerIndexPtr()[i]);
			}
			for (Eigen::Index k = 0; k < B_rm_.nonZeros(); ++k) {
				add_to_hash((uint64_t)B_rm_.innerIndexPtr()[k]);
			}
			if (!flops_factorization_vecchia_determined_ || pattern_hash != pattern_hash_flops_factorization_vecchia_) {
				flops_factorization_vecchia_determined_ = true;
				pattern_hash_flops_factorization_vecchia_ = pattern_hash;
				flops_factorization_vecchia_ = 0.;
				nnz_factor_vecchia_ = 0.;
				// The arrays of the row-major B are the ones of B^T in column-major format. For a matrix that is not symmetric, CHOLMOD
				//	analyzes the matrix times its transpose, here B^T B. COLAMD orders it without forming it (AMD would form its pattern)
				cholmod_sparse Bt = Eigen::viewAsCholmod(static_cast<const sp_mat_rm_t&>(B_rm_));
				cholmod_common common;
				Eigen::internal::cm_start<int>(common);
				common.nmethods = 1;
				common.method[0].ordering = CHOLMOD_COLAMD;
				cholmod_factor* factor = Eigen::internal::cm_analyze<int>(Bt, common);
				if (factor != nullptr) {
					flops_factorization_vecchia_ = common.fl;
					nnz_factor_vecchia_ = common.lnz;
					Eigen::internal::cm_free_factor<int>(factor, common);
				}
				Eigen::internal::cm_finish<int>(common);
			}
			return(flops_factorization_vecchia_);
		}

		/*! \brief Number of mode findings, how many of them have not converged within 'maxit_mode_newton_' iterations, and their total number of iterations since 'ResetCGStatistics()' */
		const CGStatistics& GetModeFindingStatistics() const {
			return(mode_finding_statistics_);
		}

		/*!
		* \brief Floating-point operations of a solve with a Cholesky factor of Sigma^-1 + W for a Vecchia approximation (two
		*		triangular solves), from the number of nonzeros of the factor of the analysis of 'FlopsFactorizationVecchia()'
		* \return The floating-point operations, or 0 if they are not available
		*/
		double FlopsSolveVecchia() {
			FlopsFactorizationVecchia();
			return(4. * nnz_factor_vecchia_);
		}

		/*! \brief Lower bound of 'FlopsSolveVecchia()': a factor has at least the nonzeros of B */
		double FlopsSolveLowerBoundVecchia() const {
			return(4. * (double)B_rm_.nonZeros());
		}

		/*! \brief Statistics of the runs of the conjugate gradient algorithm for the Newton steps of the mode finding since 'ResetCGStatistics()' */
		const CGStatistics& GetCGStatisticsNewton() const {
			return(cg_statistics_newton_);
		}

		/*! \brief Number of Cholesky factorizations that the direct method needs for the mode findings since 'ResetCGStatistics()' */
		double NumFactorizationsCholeskyEquivalent() const {
			return(num_factorizations_cholesky_equivalent_);
		}

		/*! \brief Dimension of the mode, which limits the number of iterations of the conjugate gradient algorithm */
		data_size_t DimMode() const {
			return(dim_mode_);
		}

		/*! \brief Maximal number of iterations of the mode finding */
		int MaxItModeNewton() const {
			return(maxit_mode_newton_);
		}

		/*! \brief True if the "fitc" preconditioner can be used for the Vecchia-Laplace approximation of this likelihood. It requires W^(-1), which zero weights rule out */
		bool FITCPreconditionerIsSupported() const {
			return(num_sets_re_ == 1 && !information_ll_can_be_negative_ && !has_zero_weights_);
		}

		int GetNumModeFindingSteps() const {
			return(num_it_mode_finding_);
		}

		/*!
		* \brief Returns a pointer to mode_
		*/
		const vec_t* GetMode() const {
			return(&mode_);
		}

		/*!
		* \brief Returns a pointer to first_deriv_ll_
		*/
		const vec_t* GetFirstDerivLL() const {
			return(&first_deriv_ll_);
		}

		/*!
		* \brief Checks whether the response variables (labels) have the correct values
		* \param y_data Response variable data
		* \param num_data Number of data points
		*/
		template <typename T>//T can be double or float
		void CheckY(const T* y_data, data_size_t num_data) const {
			if (likelihood_type_ == "bernoulli_probit" || likelihood_type_ == "bernoulli_logit") {
				//#pragma omp parallel for schedule(static)//problematic with error message below, not worth parallelizing as other overheads (e.g. model construction) dominate
				for (data_size_t i = 0; i < num_data; ++i) {
					if (fabs(y_data[i]) >= EPSILON_NUMBERS && !TwoNumbersAreEqual<T>(y_data[i], 1.)) {
						Log::REFatal("The response variable ('y') needs to be 0 or 1 for likelihood = '%s' ", likelihood_type_.c_str());
					}
				}
			}
			else if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "binomial_logit" || likelihood_type_ == "beta_binomial" || 
				likelihood_type_ == "quasi_bernoulli_probit" || likelihood_type_ == "quasi_bernoulli_logit") {
				for (data_size_t i = 0; i < num_data; ++i) {// not worth parallelizing as other overheads (e.g. model construction) dominate
					if (y_data[i] < 0. || y_data[i] > 1.) {
						Log::REFatal(" Must have 0 <= y <= 1 for the response variable ('y') for likelihood = '%s', found %g. Note that the response variable should be the proportion of successes / trials ", likelihood_type_.c_str(), y_data[i]);
					}
				}
			}
			else if (likelihood_type_ == "poisson" || likelihood_type_ == "negative_binomial" || likelihood_type_ == "negative_binomial_1" ||
				IsZeroInflatedCount()) {
				for (data_size_t i = 0; i < num_data; ++i) {
					if (y_data[i] < 0.) {
						Log::REFatal(" Must have y >= 0 for the response variable ('y') for likelihood = '%s', found %g ", likelihood_type_.c_str(), y_data[i]);
					}
					else {
						double intpart;
						if (std::modf(y_data[i], &intpart) != 0.0) {
							Log::REFatal("Found non-integer response variable ('y'). Response variable can only be integer valued for likelihood = '%s' ", likelihood_type_.c_str());
						}
					}
				}
				if (IsZeroInflatedCount()) {
					double sw = 0., avg_zero = 0.;
					ParallelSum(num_data, [&](data_size_t i, double& sw, double& avg_zero) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						if (y_data[i] <= 0.) avg_zero += w;
						sw += w;
					}, sw, avg_zero);
					avg_zero /= sw;
					if (TwoNumbersAreEqual<double>(avg_zero, 1.)) {
						Log::REFatal("Only 0's in the response variable 'y' but used likelihood = '%s' ", likelihood_type_.c_str());
					}
				}
			}
			else if (likelihood_type_ == "gamma" || likelihood_type_ == "gamma_varying_shape" || likelihood_type_ == "lognormal" || IsEGPDLikelihood()) {
				for (data_size_t i = 0; i < num_data; ++i) {
					if (!std::isfinite(y_data[i]) || y_data[i] <= 0.) {
						Log::REFatal(" Must have y > 0 for the response variable ('y') for likelihood = '%s', found %g ", likelihood_type_.c_str(), y_data[i]);
					}
				}
			}
			else if (IsTweedie()) {
				bool any_positive = false;
				for (data_size_t i = 0; i < num_data; ++i) {
					if (!std::isfinite(y_data[i]) || y_data[i] < 0.) Log::REFatal("The response variable ('y') must be finite and nonnegative for likelihood = '%s', found %g.", likelihood_type_.c_str(), y_data[i]);
					any_positive = any_positive || y_data[i] > 0.;
				}
				if (!any_positive) Log::REFatal("The response variable ('y') contains only zeros for likelihood = '%s'; at least one positive value is required.", likelihood_type_.c_str());
			}
			else if (IsHurdlePositive() || IsZeroCensPowNorm() || IsZeroCensShiftedGamma()) {
				for (data_size_t i = 0; i < num_data; ++i) {
					if (!std::isfinite(y_data[i]) || y_data[i] < 0.) {
						Log::REFatal(" Must have finite y >= 0 for the response variable ('y') for likelihood = '%s', found %g ", likelihood_type_.c_str(), y_data[i]);
					}
				}
				double sw = 0., avg_zero = 0.;
				ParallelSum(num_data, [&](data_size_t i, double& sw, double& avg_zero) {
					const double w = has_weights_ ? weights_[i] : 1.0;
					if (y_data[i] <= 0.) {
						avg_zero += w;
					}
					sw += w;
				}, sw, avg_zero);
				avg_zero /= sw;
				if (GPBoost::IsZero<double>(avg_zero)) {
					Log::REWarning("No 0's in the response variable 'y' but used likelihood = '%s ", likelihood_type_.c_str());
				}
				if (TwoNumbersAreEqual<double>(avg_zero, 1.)) {
					Log::REFatal("Only 0's in the response variable 'y' but used likelihood = '%s' ", likelihood_type_.c_str());
				}
			}
			else if (likelihood_type_ == "beta") {
				for (data_size_t i = 0; i < num_data; ++i) {
					if (y_data[i] <= 0. || y_data[i] >= 1.) {
						Log::REFatal(" Must have 0 < y < 1 for the response variable ('y') for likelihood = '%s', found %g ", likelihood_type_.c_str(), y_data[i]);
					}
				}
			}
			else if (likelihood_type_ == "zoctn" || likelihood_type_ == "zero_one_censored_transformed_beta" ||
				likelihood_type_ == "zero_one_censored_shifted_gamma") {
				for (data_size_t i = 0; i < num_data; ++i) {
					if (y_data[i] < 0. || y_data[i] > 1.) {
						Log::REFatal(" Must have 0 <= y <= 1 for the response variable ('y') for likelihood = '%s', found %g ", likelihood_type_.c_str(), y_data[i]);
					}
				}
				double sw = 0., avg_zero = 0., avg_one = 0.;
				ParallelSum(num_data, [&](data_size_t i, double& sw, double& avg_zero, double& avg_one) {
					const double w = has_weights_ ? weights_[i] : 1.0;
					if (y_data[i] <= 0.) {
						avg_zero += w;
					}
					if (y_data[i] >= 1.) {
						avg_one += w;
					}
					sw += w;
				}, sw, avg_zero, avg_one);
				avg_zero /= sw;
				avg_one /= sw;
				if (TwoNumbersAreEqual<double>(avg_zero, 1.)) {
					Log::REFatal("Only 0's in the response variable 'y' but used likelihood = '%s' ", likelihood_type_.c_str());
				}
				if (TwoNumbersAreEqual<double>(avg_one, 1.)) {
					Log::REFatal("Only 1's in the response variable 'y' but used likelihood = '%s' ", likelihood_type_.c_str());
				}
				if (GPBoost::IsZero<double>(avg_zero) && GPBoost::IsZero<double>(avg_one)) {
					Log::REWarning("No 0's and 1's in the response variable 'y' but used likelihood = '%s ", likelihood_type_.c_str());
				}
			}
			else if (!IsGaussianLikelihood() && likelihood_type_ != "t" && !IsGaussianHeteroscedastic() &&
				likelihood_type_ != "asymmetric_laplace") {
				NotSupportedForLikelihood(__func__);
			}
		}//end CheckY

		/*!
		* \brief Method-of-moments anchors for the mean and the log standard deviation of the latent normal variable of the
		*		'zero_censored_power_transformed_normal_heteroscedastic' likelihood at a given lambda. With u_i = y_i^(1/lambda)
		*		for the positive observations, the latent X is a normal variable censored at 0, so that the zero fraction
		*		p0 = Phi(a) with a = -mu / sigma anchors the standardized threshold, and the truncated normal identities
		*		Var[X | X > 0] = sigma^2 * (1 + a * tau(a) - tau(a)^2) and E[X | X > 0] = mu + sigma * tau(a), with
		*		tau(a) = phi(a) / (1 - Phi(a)), give sigma and mu from the sample moments of the u_i
		* \param y_data Response variable data
		* \param num_data Number of data points
		* \param weights_ptr Sample weights (can be a nullptr if 'has_weights_' is false)
		* \param lambda Power transformation parameter
		* \param[out] mu_anchor Anchor for the mean of the latent normal variable
		* \param[out] log_sigma_anchor Anchor for the log standard deviation of the latent normal variable
		*/
		void ZeroCensPowNormHeteroAnchors(const double* y_data,
			const data_size_t num_data,
			const double* weights_ptr,
			double lambda,
			double& mu_anchor,
			double& log_sigma_anchor) const;

		/*!
		* \brief Determine initial value for intercept (=constant)
		* \param y_data Response variable data
		* \param num_data Number of data points
		* \param rand_eff_var Variance of random effects
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset)
		* \param ind_set_re Conuter for number of GPs / REs (e.g. for heteroscedastic GPs)
		*/
		double FindInitialIntercept(const double* y_data,
			const data_size_t num_data,
			double rand_eff_var,
			const double* fixed_effects,
			int ind_set_re,
			const double* weights = nullptr) const;

		/*!
		* \brief Should there be an intercept or not (might raise a warning)
		* \param y_data Response variable data
		* \param num_data Number of data points
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset) (can be nullptr)
		* \param weights Weights of all data points (if nullptr, the weights of this object are used)
		*/
		bool ShouldHaveIntercept(const double* y_data,
			const data_size_t num_data,
			const double* fixed_effects,
			const double* weights = nullptr) const;

		/*!
		* \brief Determine initial value for additional likelihood parameters (e.g., shape for gamma)
		* \param y_data Response variable data
		* \param fixed_effects Fixed effects component of location parameter
		* \param num_data Number of data points
		* \param weights Weights of all data points in the order of 'y_data'. If nullptr, the weights of this cluster are used
		*/
		const double* FindInitialAuxPars(const double* y_data,
			const double* fixed_effects,
			const data_size_t num_data,
			const double* weights = nullptr);

		/*!
		* \brief Limit initial values of additional likelihood parameters that come from an auxiliary model without the random
		*		effects (see 'InitCoefAuxParsFromIidModel' in re_model.cpp). This model attributes the variability of the random
		*		effects to the likelihood, and the sum of Gaussian random effects and heavy-tailed errors is closer to a normal
		*		distribution than the errors. The degrees of freedom of a "t" likelihood of this model can thus be very large, and
		*		there, the likelihood hardly depends on them and the optimization does not leave this region. Similarly, multiplicative
		*		random effects add variance proportional to mu^2, so the power of a Tweedie likelihood of this model can be close to
		*		its upper bound, where the likelihood hardly depends on the transformed power and the optimization does not leave this region
		* \param[out] aux_pars Additional likelihood parameters (on the scale of 'aux_pars_')
		*/
		void LimitInitialAuxParsFromModelWithoutRandomEffects(double* aux_pars) const {
			if (likelihood_type_ == "t" && estimate_df_t_) {
				aux_pars[1] = std::min(aux_pars[1], MAX_INITIAL_DF_T_);
			}
			else if (IsTweedieEstimatedPower()) {
				// The transformed power is (p - lower) / (upper - p), see 'TransformAuxPars'
				const double max_transformed_power = (MAX_INITIAL_POWER_TWEEDIE_ - TWEEDIE_POWER_LOWER_) / (TWEEDIE_POWER_UPPER_ - MAX_INITIAL_POWER_TWEEDIE_);
				aux_pars[TweediePowerIndex()] = std::min(aux_pars[TweediePowerIndex()], max_transformed_power);
			}
		}

		/*!
		* \brief Determine constants C_mu and C_sigma2 used for checking whether step sizes for linear regression coefficients are clearly too large.
		*		They concern the first set of fixed effects, see 'FixedEffectsSetIsLogScaleParameter' for the other sets
		* \param y_data Response variable data
		* \param num_data Number of data points
		* \param fixed_effects Additional fixed effects that are added to the linear predictor (= offset)
		* \param[out] C_mu
		* \param[out] C_sigma2
		*/
		void FindConstantsCapTooLargeLearningRateCoef(const double* y_data,
			const data_size_t num_data,
			const double* fixed_effects,
			double& C_mu,
			double& C_sigma2,
			const double* weights = nullptr) const;

		/*!
		* \brief Weighted mean and variance of 'value(i)' over the data points i with 'include(i)'. The variance is calculated
		*		from the deviations from the mean: E[x^2] - E[x]^2 cancels when the mean is large relative to the spread
		* \param num_data Number of data points
		* \param weights Weights (nullptr if there are none)
		* \param value Function that returns the value of data point i
		* \param include Function that returns true if data point i is included
		* \param[out] mean Weighted mean
		* \param[out] var Weighted variance
		*/
		template <typename F_value, typename F_include>
		void WeightedMeanAndVariance(const data_size_t num_data,
			const double* weights,
			F_value value,
			F_include include,
			double& mean,
			double& var) const {
			double sum_w = 0., sum_w_x = 0.;
			ParallelSum(num_data, [&](data_size_t i, double& sum_w, double& sum_w_x) {
				if (include(i)) {
					const double w = (weights == nullptr) ? 1. : weights[i];
					sum_w += w;
					sum_w_x += w * value(i);
				}
			}, sum_w, sum_w_x);
			mean = sum_w_x / sum_w;
			double sum_w_dev2 = 0.;
			ParallelSum(num_data, [&](data_size_t i, double& sum_w_dev2) {
				if (include(i)) {
					const double w = (weights == nullptr) ? 1. : weights[i];
					const double dev = value(i) - mean;
					sum_w_dev2 += w * dev * dev;
				}
			}, sum_w_dev2);
			var = sum_w_dev2 / sum_w;
		}

		/*!
		* \brief Returns the number of additional parameters
		*/
		int NumAuxPars() const {
			return(num_aux_pars_);
		}

		/*!
		* \brief Returns a pointer to aux_pars_
		*/
		const double* GetAuxPars() const {
			return(aux_pars_.data());
		}

		/*!
		* \brief Set aux_pars_
		* \param aux_pars New values for aux_pars_
		*/
		void SetAuxPars(const double* aux_pars);

		const char* GetNameAuxPars(int ind_aux_par) const {
			CHECK(ind_aux_par < num_aux_pars_);
			return(names_aux_pars_[ind_aux_par].c_str());
		}

		void GetNamesAuxPars(string_t& name) const {
			name = names_aux_pars_[0];
			for (int i = 1; i < num_aux_pars_; ++i) {
				name += "_SEP_" + names_aux_pars_[i];
			}
		}

		/*! \brief True if (effective) weights are used */
		bool HasWeights() const {
			return(has_weights_);
		}

		/*! \brief Returns a pointer to the EFFECTIVE weights of this object (i.e. including a potential
		* scaling by 'likelihood_learning_rate_'). The array has length 'num_data_', i.e. it only contains
		* the weights of the cluster of this object. Returns nullptr if no weights are used */
		const double* GetWeights() const {
			return(has_weights_ ? weights_ : nullptr);
		}

		bool AuxParsHaveBeenSet() const {
			return(aux_pars_have_been_set_);
		}

		/*! \brief Set whether the auxiliary parameters count as set, e.g., when default values that have been changed temporarily are restored */
		void SetAuxParsHaveBeenSet(bool aux_pars_have_been_set) {
			aux_pars_have_been_set_ = aux_pars_have_been_set;
		}

		/*!
		* \brief Find the mode of the posterior of the latent random effects using Newton's method and calculate the approximative marginal log-likelihood..
		*       Calculations are done using a numerically stable variant based on factorizing ("inverting") B = (Id + Wsqrt * Z*Sigma*Zt * Wsqrt).
		*       In the notation of the paper: "Sigma = Z*Sigma*Z^T" and "Z = Id".
		*       This version is used for the Laplace approximation when dense matrices are used (e.g. GP models).
		*       If use_random_effects_indices_of_data_, calculations are done on the random effects (b) scale and not the "data scale" (Zb)
		*       factorizing ("inverting") B = (Id + ZtWZsqrt * Sigma * ZtWZsqrt).
		*       This version (use_random_effects_indices_of_data_ == true) is used for the Laplace approximation when there is only one Gaussian process and
		*       there are multiple observations at the same location, i.e., the dimenion of the random effects b is much smaller than Zb
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param Sigma Covariance matrix of latent random effects ("Sigma = Z*Sigma*Z^T" if !use_random_effects_indices_of_data_)
		* \param[out] approx_marginal_ll Approximate marginal log-likelihood evaluated at the mode
		*/
		void FindModePostRandEffCalcMLLStable(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const std::shared_ptr<T_mat>& Sigma,
			double& approx_marginal_ll);

		/*!
		* \brief Find the mode of the posterior of the latent random effects using Newton's method and calculate the approximative marginal log-likelihood.
		*       Calculations are done by directly factorizing ("inverting) (Sigma^-1 + Zt*W*Z).
		*       NOTE: IT IS ASSUMED THAT SIGMA IS A DIAGONAL MATRIX
		*       This version is used for the Laplace approximation when there are only grouped random effects.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param SigmaI Inverse covariance matrix of latent random effect. Currently, this needs to be a diagonal matrix
		* \param True, if grouped REs are used together with a Vecchia-approximated GP
		* \param B Matrix B in Vecchia approximation with grouped REs such that Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
		* \param D_inv Diagonal matrix D^-1 in Vecchia approximation with grouped REs
		* \param first_update If true, the covariance parameters or linear regression coefficients are updated for the first time and the max. number of iterations for the CG should be decreased
		* \param calc_mll If true the marginal log-likelihood is also calculated (only relevant for matrix_inversion_method_ == "iterative")
		* \param[out] approx_marginal_ll Approximate marginal log-likelihood evaluated at the mode
		*/
		void FindModePostRandEffCalcMLLGroupedRE(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const sp_mat_t& SigmaI,
			bool has_vecchia_gp,
			const sp_mat_t& B,
			const sp_mat_t& D_inv,
			const bool first_update,
			bool calc_mll,
			double& approx_marginal_ll);

		/*!
		* \brief If Z has few nonzero entries per observation (e.g., grouped random effects), determine the sparsity pattern
		*		of Sigma^-1 + Z^T W Z and, for every entry, the contributions Z^T(k, i) W_i Z(i, l) of the observations i, so
		*		that no sparse matrix product has to be calculated in every iteration of the mode finding. They are determined
		*		again only if the sparsity pattern of Sigma^-1 or the matrix Z has changed
		* \param SigmaI Inverse covariance matrix of the random effects
		*/
		void UpdatePatternSigmaIPlusZtWZ(const sp_mat_t& SigmaI);

		/*!
		* \brief Values of Sigma^-1 + Z^T W Z with W = 'information_ll_' from the contributions of
		*		'UpdatePatternSigmaIPlusZtWZ()', in the order of the entries of 'SigmaI_plus_ZtWZ_pattern_' or, if 'row_major',
		*		of its row-major storage. The contributions are summed in the order of the observations, as in the sparse
		*		matrix product, which gives the same result
		* \param SigmaI Inverse covariance matrix of the random effects
		* \param row_major If true, the values are in the order of the row-major storage
		* \param[out] values Values of Sigma^-1 + Z^T W Z (as many as 'SigmaI_plus_ZtWZ_pattern_' has nonzero entries)
		*/
		void SumContributionsSigmaIPlusZtWZ(const sp_mat_t& SigmaI,
			bool row_major,
			double* values);

		/*!
		* \brief Calculate Sigma^-1 + Z^T W Z with W = 'information_ll_'
		* \param SigmaI Inverse covariance matrix of the random effects
		* \param[out] SigmaI_plus_ZtWZ Sigma^-1 + Z^T W Z
		*/
		void CalcSigmaIPlusZtWZ(const sp_mat_t& SigmaI,
			sp_mat_t& SigmaI_plus_ZtWZ);

		/*!
		* \brief Calculate Sigma^-1 + Z^T W Z with W = 'information_ll_' in 'SigmaI_plus_ZtWZ_rm_'. With the contributions of
		*		'UpdatePatternSigmaIPlusZtWZ()', only its values are calculated, and its sparsity pattern is kept
		* \param SigmaI Inverse covariance matrix of the random effects
		*/
		void CalcSigmaIPlusZtWZRowMajor(const sp_mat_t& SigmaI);

		/*! \brief 'SigmaI_plus_ZtWZ_rm_' with the sparsity pattern of 'SigmaI_plus_ZtWZ_pattern_', if that has changed */
		void UpdateRowMajorPatternSigmaIPlusZtWZ();

		/*!
		* \brief Calculate the SSOR preconditioner P = L D^-1 L^T of 'SigmaI_plus_ZtWZ_rm_', with L its lower triangle and D its
		*		diagonal: 'P_SSOR_D_inv_' = D^-1 and 'P_SSOR_L_D_sqrt_inv_rm_' = L D^(-1/2). The sparsity pattern of the latter
		*		is kept as long as that of 'SigmaI_plus_ZtWZ_rm_' does not change
		*/
		void CalcSSORPreconditionerSigmaIPlusZtWZ();

		/*!
		* \brief The sparsity pattern of 'P_SSOR_L_D_sqrt_inv_rm_' (the lower triangle of 'SigmaI_plus_ZtWZ_rm_') and the positions
		*		'P_SSOR_diag_pos_' of the diagonal in the rows of 'SigmaI_plus_ZtWZ_rm_', if the pattern of the latter has changed
		*/
		void UpdatePatternSSORPreconditioner();

		/*!
		* \brief Calculate Sigma^-1 + Z^T W Z in 'SigmaI_plus_ZtWZ_rm_' and its 'ssor' preconditioner on the GPU, with the values
		*		of 'CalcSigmaIPlusZtWZRowMajor()' and 'CalcSSORPreconditionerSigmaIPlusZtWZ()'. The GPU keeps them for its conjugate
		*		gradient algorithms with the version 're_system_version_', and they are copied to the host
		* \param SigmaI Inverse covariance matrix of the random effects
		* \return False if they have not been calculated on the GPU (no GPU, another preconditioner, no contributions of
		*		'UpdatePatternSigmaIPlusZtWZ()', or a failure); they then have to be calculated on the CPU
		*/
		bool CalcSigmaIPlusZtWZAndSSORPreconditionerGPU(const sp_mat_t& SigmaI);

		/*!
		* \brief Find the mode of the posterior of the latent random effects using Newton's method and calculate the approximative marginal log-likelihood.
		*       Calculations are done by directly factorizing ("inverting) (Sigma^-1 + Zt*W*Z).
		*       This version is used for the Laplace approximation when there are only grouped random effects with only one grouping variable.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma2 Variance of random effects
		* \param[out] approx_marginal_ll Approximate marginal log-likelihood evaluated at the mode
		*/
		void FindModePostRandEffCalcMLLOnlyOneGroupedRECalculationsOnREScale(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const double sigma2,
			double& approx_marginal_ll);

		/*!
		* \brief Find the mode of the posterior of the latent random effects using Newton's method and calculate the approximative marginal log-likelihood.
		*       Calculations are done by factorizing ("inverting) (Sigma^-1 + W) where it is assumed that an approximate Cholesky factor
		*       of Sigma^-1 has previously been calculated using a Full-scale Vecchia approximation.
		*       This version is used for the Laplace approximation when there are only GP random effects and the Full-scale Vecchia approximation is used.
		*       Caveat: Sigma^-1 + W can be not very sparse
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma_ip Covariance matrix of inducing point process
		* \param chol_fact_sigma_ip Cholesky factor of 'sigma_ip'
		* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
		* \param cross_cov Cross-covariance matrix between inducing points and all data points
		* \param sigma_woodbury Matrix 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
		* \param B Matrix B in Vecchia approximation Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
		* \param D_inv Diagonal matrix D^-1 in Vecchia approximation Sigma^-1 = B^T D^-1 B
		* \param first_update If true, the covariance parameters or linear regression coefficients are updated for the first time and the max. number of iterations for the CG should be decreased
		* \param Sigma_L_k Pivoted Cholseky decomposition of Sigma - Version Habrecht: matrix of dimension nxk with rank(Sigma_L_k_) <= fitc_piv_chol_preconditioner_rank generated in re_model_template.h
		* \param calc_mll If true the marginal log-likelihood is also calculated (only relevant for matrix_inversion_method_ == "iterative")
		* \param[out] approx_marginal_ll Approximate marginal log-likelihood evaluated at the mode
		*/
		void FindModePostRandEffCalcMLLFSVA(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const den_mat_t& sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			const den_mat_t& chol_ip_cross_cov,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			const den_mat_t& sigma_woodbury,
			const sp_mat_t& B,
			const sp_mat_t& D_inv,
			const den_mat_t& Bt_D_inv_B_cross_cov,
			const den_mat_t& D_inv_B_cross_cov,
			const bool first_update,
			bool calc_mll,
			double& approx_marginal_ll,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_preconditioner_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
			const den_mat_t& chol_ip_cross_cov_preconditioner,
			const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
			bool GPU_use);

		/*!
		* \brief Find the mode of the posterior of the latent random effects using Newton's method and calculate the approximative marginal log-likelihood.
		*		Calculations are done by factorizing ("inverting) (Sigma^-1 + W) where it is assumed that an approximate Cholesky factor
		*		of Sigma^-1 has previously been calculated using a Vecchia approximation.
		*		This version is used for the Laplace approximation when there are only GP random effects and the Vecchia approximation is used.
		*		Caveat: Sigma^-1 + W can be not very sparse
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param B Matrix B in Vecchia approximation Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
		* \param D_inv Diagonal matrix D^-1 in Vecchia approximation Sigma^-1 = B^T D^-1 B
		* \param first_update If true, the covariance parameters or linear regression coefficients are updated for the first time and the max. number of iterations for the CG should be decreased
		* \param Sigma_L_k Pivoted Cholseky decomposition of Sigma - Version Habrecht: matrix of dimension nxk with rank(Sigma_L_k_) <= fitc_piv_chol_preconditioner_rank generated in re_model_template.h
		* \param calc_mll If true the marginal log-likelihood is also calculated (only relevant for matrix_inversion_method_ == "iterative")
		* \param[out] approx_marginal_ll Approximate marginal log-likelihood evaluated at the mode
		* \param re_comps_ip_cluster_i IP component for FITC preconditioner
		* \paramre_comps_cross_cov_cluster_i cross-coariance component for FITC preconditioner
		* \param chol_fact_sigma_ip Cholesky factor of IP component for FITC preconditioner
		* \param cluster_i Cluster index for which this is run
		* \param REModelTemplate REModelTemplate object for calling functions from it
		*/
		void FindModePostRandEffCalcMLLVecchia(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			std::map<int, sp_mat_t>& B,
			std::map<int, sp_mat_t>& D_inv,
			const bool first_update,
			const den_mat_t& Sigma_L_k,
			bool calc_mll,
			double& approx_marginal_ll,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			const den_mat_t& chol_ip_cross_cov,
			const chol_den_mat_t& chol_fact_sigma_ip,
			data_size_t cluster_i,
			REModelTemplate<T_mat, T_chol>* re_model);

		/*!
		* \brief Find the mode of the posterior of the latent random effects using Newton's method and
		*           calculate the approximative marginal log-likelihood when the 'fitc' aproximation is used
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma_ip Covariance matrix of inducing point process
		* \param chol_fact_sigma_ip Cholesky factor of 'sigma_ip'
		* \param cross_cov Cross-covariance matrix between inducing points and all data points
		* \param fitc_resid_diag Diagonal correction of predictive process
		* \param[out] approx_marginal_ll Approximate marginal log-likelihood evaluated at the mode
		*/
		void FindModePostRandEffCalcMLLFITC(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const std::shared_ptr<den_mat_t> sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const den_mat_t* cross_cov,
			const vec_t& fitc_resid_diag,
			double& approx_marginal_ll,
			bool GPU_use);

		/*!
		* \brief Refine the posterior mode of an 'asymmetric_laplace' likelihood with a semismooth Newton method applied to
		*			the subproblems of an augmented Lagrangian method (SSN-ALM), optionally warm started by an alternating
		*			direction method of multipliers (ADMM) at a fixed penalty. This is the common, approximation-independent
		*			driver: it performs the exact KKT check that gates the refinement, the observation-scale prox and
		*			multiplier updates, the line search on the reduced augmented Lagrangian, and the outer penalty updates.
		*			The only approximation-specific ingredient is the linear solve with the generalized Hessian, which is
		*			passed in by the calling 'FindModePostRandEffCalcMLL*' routine.
		*			On success 'mode_', 'Qmode', 'location_par' / '*location_par_ptr', and 'approx_marginal_ll' (the
		*			log-posterior at the mode, i.e., without the log-determinant term) are updated consistently. The mode is
		*			only accepted if it improves the exact non-smooth MAP objective, so the refinement can never make the
		*			returned mode worse than the one found by the quasi-Newton iteration
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of the location parameter
		* \param solve_H Solves '(Q + Z^T W Z) d = rhs' for 'd', where W is the active-set curvature in the convention of
		*			'information_ll_' (see 'AggregateActiveSetToInformationScale'). Must return false if the solve failed.
		*			It must not overwrite any member matrix or factorization that the final Laplace approximation uses
		* \param apply_Q Applies the prior precision Q to a vector. Along the semismooth Newton steps 'Q b' is maintained
		*			incrementally as 'Q d = -g - Z^T W Z d', which avoids an application of Q per line search step but
		*			accumulates rounding errors; if this callback is not empty, it is used to recompute 'Q b' exactly once
		*			per outer iteration. Pass an empty function on the branches where Q is not available cheaply
		* \param[in,out] Qmode Q * mode_ (the prior precision applied to the mode), maintained by the driver
		* \param[in,out] location_par Location parameter (see 'UpdateLocationParNewMode')
		* \param[in,out] location_par_ptr Pointer to the location parameter
		* \param[in,out] approx_marginal_ll Log-posterior at the mode without the log-determinant term
		* \return True if the mode was changed
		*/
		bool RefineModeAsymLaplaceSSNALM(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const std::function<bool(const vec_t&, const vec_t&, vec_t&)>& solve_H,
			const std::function<void(const vec_t&, vec_t&)>& apply_Q,
			vec_t& Qmode,
			vec_t& location_par,
			double** location_par_ptr,
			double& approx_marginal_ll);

		/*!
		* \brief Matrix-free preconditioned conjugate gradient for the semismooth Newton system '(Q + Z^T W Z) d = rhs' of
		*			the SSN-ALM refinement, used by the branches with 'matrix_inversion_method_ == "iterative"'.
		*			The preconditioner is provided by the calling branch. It must not rely on W^(-1), since the active-set
		*			curvature 'rho * A' contains exact zeros; this excludes the FITC and pivoted Cholesky preconditioners of
		*			the Laplace approximation, but not the diagonal of the system and not the VADU preconditioner
		*			'B^T (D^-1 + W) B', which only requires 'D^-1 + W > 0'.
		*			The convergence test uses a residual norm relative to the norm of the right-hand side. This differs from
		*			the conjugate gradient routines of the Laplace approximation, whose 'delta_conv' is an absolute bound
		* \param apply_H Applies the generalized Hessian to a vector
		* \param apply_P_inv Applies the inverse of the preconditioner to a vector
		* \param rhs Right-hand side
		* \param[out] sol Solution
		* \return True if the solve succeeded
		*/
		bool SolveSSNALMCG(const std::function<void(const vec_t&, vec_t&)>& apply_H,
			const std::function<void(const vec_t&, vec_t&)>& apply_P_inv,
			const vec_t& rhs,
			vec_t& sol) const;

		/*!
		* \brief Stochastic (Hutchinson) estimate of the DATA-scale diagonal of Z (Sigma^-1 + Z^T W Z)^-1 Z^T on the iterative
		*       grouped random effects path. Needed for the log-determinant term of the second (zeta) block's fixed-effect
		*       gradient: the ratio trick used for the eta block is not applicable there since dJ_eta/deta vanishes at all
		*       observations that matter for these likelihoods.
		*       NOTE: 'SigmaI_plus_ZtWZ_inv_RV_' cannot be reused here since it is solved against the preconditioned vectors
		*       'rand_vec_trace_P_' (Cov = P, the preconditioner), whereas an unbiased diagonal estimate requires solving
		*       against the raw vectors 'rand_vec_trace_I_' (Cov = I, generated for the log-determinant's trace estimation)
		* \return The estimated diagonal, of length num_data_
		*/
		vec_t CalcStochDataScaleDiagSigmaIPlusZtWZInv() const;

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt the fixed effects of
		*       the second, fixed-effects-only block of the location parameter (the "zeta" block, see 'HasExtraFEBlocks').
		*       All likelihoods with such a block share the same three-term structure
		*           d(-mll)/dzeta_i = -w_i * (dl/dzeta)_i  +  0.5 * w_i * (dJ_eta/dzeta)_i * diag_i  +  w_i * (l_eta_zeta)_i * impl_i,
		*       i.e., direct score + log-determinant term + implicit-through-the-mode term, and they differ only in the three
		*       likelihood-specific quantities (dl/dzeta, dJ_eta/dzeta, l_eta_zeta). The likelihood is dispatched once here,
		*       outside the loops over the data, so that no per-observation type comparison is done.
		*       The eta block of 'fixed_effect_grad' must already have been filled in by the caller.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (both blocks, i.e. of length dim_location_par_)
		* \param information_data_scale Diagonal of W on the DATA scale. Only read for 'gaussian_heteroscedastic', for which
		*       w * dJ_eta/dzeta = -W and l_eta_zeta = 0
		* \param diag Diagonal of (Sigma^-1+W)^-1 (or its Z-projected / stochastic analogue) used by the log-determinant term.
		*       May be left empty if 'ExtraFEBlocksGradNeedDiag' is false, in which case it is not read
		* \param impl (Sigma^-1+W)^-1 * dmll/dmode (or its Z-projected analogue) used by the implicit-derivative term.
		*       May be left empty if 'ExtraFEBlocksGradNeedImpl' is false, in which case it is not read
		* \param index_map Maps a data index into 'diag' and 'impl'. Pass nullptr if those two are already on the data scale
		* \param include_coupled_zi_terms If false, only the direct score is used for a zero-inflated count regression. This is
		*       needed for the approximations on which the coupled terms would require a data-scale diagonal of (Sigma^-1+W)^-1
		*       that is only available as a stochastic estimate (the gradient is then approximate for ZI counts). Has no effect
		*       for hurdle regressions (which decouple exactly, l_eta_zeta = dJ_eta/dzeta = 0) or the heteroscedastic likelihoods
		* \param[out] fixed_effect_grad Gradient wrt fixed effects. Grown to 'dim_location_par_' if needed (the eta block, which
		*       the caller has already written, is preserved)
		*/
		void CalcExtraFEBlocksFixedEffectGrad(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			const vec_t& information_data_scale,
			const vec_t& diag,
			const vec_t& impl,
			const data_size_t* index_map,
			bool include_coupled_zi_terms,
			vec_t& fixed_effect_grad) const;

		/*!
		* \brief Accumulate the two data-scale sums that appear in the gradient wrt an additional likelihood parameter in
		*       every Laplace approximation: the log-determinant term sum_i (dW/daux)_i * ((Sigma^-1+W)^-1)_ii and the
		*       implicit-derivative term sum_i (d^2l / (dlocpar daux))_i * ((Sigma^-1+W)^-1 dmll/dmode)_i.
		*       The mapping from the data scale to the mode scale (Z^T aggregation vs. identity) is resolved internally
		*       via 'use_random_effects_indices_of_data_', and the implicit-derivative term is only accumulated if
		*       'grad_information_wrt_mode_non_zero_'.
		* \param deriv_information_aux_par dW/daux on the data scale
		* \param second_deriv_loc_aux_par d^2l / (dlocpar daux) on the data scale
		* \param SigmaI_plus_W_inv_diag Diagonal of (Sigma^-1+W)^-1 on the mode scale
		* \param SigmaI_plus_W_inv_d_mll_d_mode (Sigma^-1+W)^-1 dmll/dmode on the mode scale
		* \param accumulate_log_det If false, 'd_detmll_d_aux_par' is left untouched (used when the log-determinant term is
		*       obtained from a stochastic trace estimator instead of this exact sum)
		* \param[out] d_detmll_d_aux_par Log-determinant term, accumulated into (not overwritten)
		* \param[out] implicit_derivative Implicit-derivative term, accumulated into (not overwritten)
		*/
		void AccumulateAuxParGradTerms(const vec_t& deriv_information_aux_par,
			const vec_t& second_deriv_loc_aux_par,
			const vec_t& SigmaI_plus_W_inv_diag,
			const vec_t& SigmaI_plus_W_inv_d_mll_d_mode,
			bool accumulate_log_det,
			double& d_detmll_d_aux_par,
			double& implicit_derivative) const;

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt the additional
		*       likelihood parameters for the approximations in which the diagonal of (Sigma^-1+W)^-1 is available exactly
		*       (i.e., all Cholesky-based variants). The stochastic (iterative) variants cannot use this since they obtain
		*       the log-determinant term from a trace estimator; they call 'AccumulateAuxParGradTerms' directly.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter
		* \param SigmaI_plus_W_inv_diag Diagonal of (Sigma^-1+W)^-1 on the mode scale
		* \param SigmaI_plus_W_inv_d_mll_d_mode (Sigma^-1+W)^-1 dmll/dmode on the mode scale
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters (needs to be preallocated of size num_aux_pars_estim_)
		*/
		void CalcAuxParGradLaplaceExactDiag(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			const vec_t& SigmaI_plus_W_inv_diag,
			const vec_t& SigmaI_plus_W_inv_d_mll_d_mode,
			double* aux_par_grad);// not const: 'CalcGradNegLogLikAuxPars' is non-const

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt covariance parameters,
		*       fixed effects (e.g., for linear regression coefficients), and additional likelihood-related parameters.
		*       Calculations are done using a numerically stable variant based on factorizing ("inverting") B = (Id + Wsqrt * Z*Sigma*Zt * Wsqrt).
		*       In the notation of the paper: "Sigma = Z*Sigma*Z^T" and "Z = Id".
		*       This version is used for the Laplace approximation when dense matrices are used (e.g. GP models).
		*       If use_random_effects_indices_of_data_, calculations are done on the random effects (b) scale and not the "data scale" (Zb)
		*       factorizing ("inverting") B = (Id + ZtWZsqrt * Sigma * ZtWZsqrt).
		*       This version (use_random_effects_indices_of_data_ == true) is used for the Laplace approximation when there is only one Gaussian process and
		*       there are multiple observations at the same location, i.e., the dimenion of the random effects b is much smaller than Zb
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param Sigma Covariance matrix of latent random effects ("Sigma = Z*Sigma*Z^T" if !use_random_effects_indices_of_data_)
		* \param re_comps_cluster_i Vector with different random effects components. We pass the component pointers to save memory in order to avoid passing a large collection of gardient covariance matrices in memory//TODO: better way than passing this? (relying on all gradients in a vector can lead to large memory consumption)
		* \param calc_cov_grad If true, the gradient wrt the covariance parameters is calculated
		* \param calc_F_grad If true, the gradient wrt the fixed effects mean function F is calculated
		* \param calc_aux_par_grad If true, the gradient wrt additional likelihood parameters is calculated
		* \param[out] cov_grad Gradient of approximate marginal log-likelihood wrt covariance parameters (needs to be preallocated of size num_cov_par)
		* \param[out] fixed_effect_grad Gradient of approximate marginal log-likelihood wrt fixed effects F (note: this is passed as a Eigen vector in order to avoid the need for copying)
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param call_for_std_dev_coef If true, the function is called for calculating standard deviations of linear regression coefficients
		*/
		void CalcGradNegMargLikelihoodLaplaceApproxStable(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const std::shared_ptr<T_mat>& Sigma,
			const std::vector<std::shared_ptr<RECompBase<T_mat>>>& re_comps_cluster_i,
			bool calc_cov_grad,
			bool calc_F_grad,
			bool calc_aux_par_grad,
			double* cov_grad,
			vec_t& fixed_effect_grad,
			double* aux_par_grad,
			bool calc_mode,
			bool call_for_std_dev_coef,
			const std::vector<int>& estimate_cov_par_index);

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt covariance parameters,
		*       fixed effects (e.g., for linear regression coefficients), and additional likelihood-related parameters.
		*       Calculations are done by directly factorizing ("inverting) (Sigma^-1 + Zt*W*Z).
		*       NOTE: IT IS ASSUMED THAT SIGMA IS A DIAGONAL MATRIX
		*       This version is used for the Laplace approximation when there are only grouped random effects.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param SigmaI Inverse covariance matrix of latent random effect. Currently, this needs to be a diagonal matrix
		* \param calc_cov_grad If true, the gradient wrt the covariance parameters is calculated
		* \param calc_F_grad If true, the gradient wrt the fixed effects mean function F is calculated
		* \param calc_aux_par_grad If true, the gradient wrt additional likelihood parameters is calculated
		* \param[out] cov_grad Gradient wrt covariance parameters (needs to be preallocated of size num_cov_par)
		* \param[out] fixed_effect_grad Gradient wrt fixed effects F (note: this is passed as a Eigen vector in order to avoid the need for copying)
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param call_for_std_dev_coef If true, the function is called for calculating standard deviations of linear regression coefficients
		*/
		void CalcGradNegMargLikelihoodLaplaceApproxGroupedRE(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const sp_mat_t& SigmaI,
			bool has_vecchia_gp,
			const sp_mat_t& B,
			const sp_mat_t& D_inv,
			const std::vector<sp_mat_t>& B_grad,
			const std::vector<sp_mat_t>& D_grad,
			const std::vector<data_size_t>& cum_num_rand_eff_cluster_i,
			bool calc_cov_grad,
			bool calc_F_grad,
			bool calc_aux_par_grad,
			double* cov_grad,
			vec_t& fixed_effect_grad,
			double* aux_par_grad,
			bool calc_mode,
			bool call_for_std_dev_coef,
			const std::vector<int>& estimate_cov_par_index);

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt covariance parameters,
		*       fixed effects (e.g., for linear regression coefficients), and additional likelihood-related parameters.
		*       Calculations are done by directly factorizing ("inverting) (Sigma^-1 + Zt*W*Z).
		*       This version is used for the Laplace approximation when there are only grouped random effects with only one grouping variable.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma2 Variance of random effects
		* \param calc_cov_grad If true, the gradient wrt the covariance parameters is calculated
		* \param calc_F_grad If true, the gradient wrt the fixed effects mean function F is calculated
		* \param calc_aux_par_grad If true, the gradient wrt additional likelihood parameters is calculated
		* \param[out] cov_grad Gradient wrt covariance parameters (needs to be preallocated of size num_cov_par)
		* \param[out] fixed_effect_grad Gradient wrt fixed effects F (note: this is passed as a Eigen vector in order to avoid the need for copying)
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param call_for_std_dev_coef If true, the function is called for calculating standard deviations of linear regression coefficients
		*/
		void CalcGradNegMargLikelihoodLaplaceApproxOnlyOneGroupedRECalculationsOnREScale(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const double sigma2,
			bool calc_cov_grad,
			bool calc_F_grad,
			bool calc_aux_par_grad,
			double* cov_grad,
			vec_t& fixed_effect_grad,
			double* aux_par_grad,
			bool calc_mode,
			bool call_for_std_dev_coef,
			const std::vector<int>& estimate_cov_par_index);

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt covariance parameters,
		*		fixed effects (e.g., for linear regression coefficients), and additional likelihood-related parameters.
		*		Calculations are done by factorizing ("inverting) (Sigma^-1 + W) where it is assumed that an approximate Cholesky factor
		*		of Sigma^-1 has previously been calculated using a Full-scale-Vecchia approximation.
		*		This version is used for the Laplace approximation when there are only GP random effects and the Vecchia approximation is used.
		*		Caveat: Sigma^-1 + W can be not very sparse
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma_ip Covariance matrix of inducing point process
		* \param chol_fact_sigma_ip Cholesky factor of 'sigma_ip'
		* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
		* \param cross_cov Cross-covariance matrix between inducing points and all data points
		* \param sigma_woodbury Matrix 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
		* \param re_comps_ip_cluster_i
		* \param re_comps_cross_cov_cluster_i
		* \param B Matrix B in Vecchia approximation Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
		* \param D_inv Diagonal matrix D^-1 in Vecchia approximation Sigma^-1 = B^T D^-1 B
		* \param B_grad Derivatives of matrices B ( = derivative of matrix -A) for Vecchia approximation
		* \param D_grad Derivatives of matrices D for Vecchia approximation
		* \param calc_cov_grad If true, the gradient wrt the covariance parameters is calculated
		* \param calc_F_grad If true, the gradient wrt the fixed effects mean function F is calculated
		* \param calc_aux_par_grad If true, the gradient wrt additional likelihood parameters is calculated
		* \param[out] cov_grad Gradient of approximate marginal log-likelihood wrt covariance parameters (needs to be preallocated of size num_cov_par)
		* \param[out] fixed_effect_grad Gradient of approximate marginal log-likelihood wrt fixed effects F (note: this is passed as a Eigen vector in order to avoid the need for copying)
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param call_for_std_dev_coef If true, the function is called for calculating standard deviations of linear regression coefficients
		*/
		void CalcGradNegMargLikelihoodLaplaceApproxFSVA(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			const den_mat_t& chol_ip_cross_cov,
			const den_mat_t& sigma_woodbury,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			const sp_mat_t& B,
			const sp_mat_t& D_inv,
			const den_mat_t& Bt_D_inv_B_cross_cov,
			const den_mat_t& D_inv_B_cross_cov,
			const den_mat_t& sigma_ip_inv_cross_cov_T_cluster_i,
			const std::vector<sp_mat_t>& B_grad,
			const std::vector<sp_mat_t>& D_grad,
			bool calc_cov_grad,
			bool calc_F_grad,
			bool calc_aux_par_grad,
			double* cov_grad,
			vec_t& fixed_effect_grad,
			double* aux_par_grad,
			bool calc_mode,
			bool call_for_std_dev_coef,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_preconditioner_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
			const den_mat_t& chol_ip_cross_cov_preconditioner,
			const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
			const std::vector<int>& estimate_cov_par_index,
			bool GPU_use);

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt covariance parameters,
		*       fixed effects (e.g., for linear regression coefficients), and additional likelihood-related parameters.
		*       Calculations are done by factorizing ("inverting) (Sigma^-1 + W) where it is assumed that an approximate Cholesky factor
		*       of Sigma^-1 has previously been calculated using a Vecchia approximation.
		*       This version is used for the Laplace approximation when there are only GP random effects and the Vecchia approximation is used.
		*       Caveat: Sigma^-1 + W can be not very sparse
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param B Matrix B in Vecchia approximation Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
		* \param D_inv Diagonal matrix D^-1 in Vecchia approximation Sigma^-1 = B^T D^-1 B
		* \param B_grad Derivatives of matrices B ( = derivative of matrix -A) for Vecchia approximation
		* \param D_grad Derivatives of matrices D for Vecchia approximation
		* \param calc_cov_grad If true, the gradient wrt the covariance parameters is calculated
		* \param calc_F_grad If true, the gradient wrt the fixed effects mean function F is calculated
		* \param calc_aux_par_grad If true, the gradient wrt additional likelihood parameters is calculated
		* \param[out] cov_grad Gradient of approximate marginal log-likelihood wrt covariance parameters (needs to be preallocated of size num_cov_par)
		* \param[out] fixed_effect_grad Gradient of approximate marginal log-likelihood wrt fixed effects F (note: this is passed as a Eigen vector in order to avoid the need for copying)
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param num_comps_total Total number of random effect components ( = number of GPs)
		* \param call_for_std_dev_coef If true, the function is called for calculating standard deviations of linear regression coefficients
		*/
		void CalcGradNegMargLikelihoodLaplaceApproxVecchia(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			std::map<int, sp_mat_t>& B,
			std::map<int, sp_mat_t>& D_inv,
			std::map<int, std::vector<sp_mat_t>>& B_grad,
			std::map<int, std::vector<sp_mat_t>>& D_grad,
			bool calc_cov_grad,
			bool calc_F_grad,
			bool calc_aux_par_grad,
			double* cov_grad,
			vec_t& fixed_effect_grad,
			double* aux_par_grad,
			bool calc_mode,
			int num_comps_total,
			bool call_for_std_dev_coef,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			const den_mat_t& chol_ip_cross_cov,
			const chol_den_mat_t& chol_fact_sigma_ip,
			data_size_t cluster_i,
			REModelTemplate<T_mat, T_chol>* re_model,
			const std::vector<int>& estimate_cov_par_index,
			bool GPU_use);

		/*!
		* \brief Calculate the gradient of the negative Laplace-approximated marginal log-likelihood wrt covariance parameters,
		*       fixed effects (e.g., for linear regression coefficients), and additional likelihood-related parameters.
		*       Calculations are done by factorizing ("inverting) (Sigma^-1 + W) where it is assumed that an approximate Cholesky factor
		*       of Sigma^-1 has previously been calculated using a Vecchia approximation.
		*       This version is used for the Laplace approximation when there are only GP random effects and the Vecchia approximation is used.
		*       Caveat: Sigma^-1 + W can be not very sparse
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma_ip Covariance matrix of inducing point process
		* \param chol_fact_sigma_ip Cholesky factor of 'sigma_ip'
		* \param cross_cov Cross-covariance matrix between inducing points and all data points
		* \param fitc_resid_diag Diagonal correction of predictive process
		* \param re_comps_ip_cluster_i
		* \param re_comps_cross_cov_cluster_i
		* \param calc_cov_grad If true, the gradient wrt the covariance parameters is calculated
		* \param calc_F_grad If true, the gradient wrt the fixed effects mean function F is calculated
		* \param calc_aux_par_grad If true, the gradient wrt additional likelihood parameters is calculated
		* \param[out] cov_grad Gradient of approximate marginal log-likelihood wrt covariance parameters (needs to be preallocated of size num_cov_par)
		* \param[out] fixed_effect_grad Gradient of approximate marginal log-likelihood wrt fixed effects F (note: this is passed as a Eigen vector in order to avoid the need for copying)
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param call_for_std_dev_coef If true, the function is called for calculating standard deviations of linear regression coefficients
		*/
		void CalcGradNegMargLikelihoodLaplaceApproxFITC(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const std::shared_ptr<den_mat_t> sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const den_mat_t* cross_cov,
			const vec_t& fitc_resid_diag,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			bool calc_cov_grad,
			bool calc_F_grad,
			bool calc_aux_par_grad,
			double* cov_grad,
			vec_t& fixed_effect_grad,
			double* aux_par_grad,
			bool calc_mode,
			bool call_for_std_dev_coef,
			const std::vector<int>& estimate_cov_par_index,
			bool GPU_use);

		/*!
		* \brief Make predictions for the (latent) random effects when using the Laplace approximation.
		*       This version is used for the Laplace approximation when dense matrices are used (e.g. GP models).
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param ZSigmaZt Covariance matrix of latent random effects
		* \param Cross_Cov Cross covariance matrix between predicted and observed random effects ("=Cov(y_p,y)")
		* \param pred_mean[out] Predictive mean
		* \param pred_cov[out] Predictive covariance matrix
		* \param pred_var[out] Predictive variances
		* \param calc_pred_cov If true, predictive covariance matrix is also calculated
		* \param calc_pred_var If true, predictive variances are also calculated
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		*/
		void PredictLaplaceApproxStable(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const std::shared_ptr<T_mat>& ZSigmaZt,
			const T_mat& Cross_Cov,
			vec_t& pred_mean,
			T_mat& pred_cov,
			vec_t& pred_var,
			bool calc_pred_cov,
			bool calc_pred_var,
			bool calc_mode);

		/*!
		* \brief Make predictions for the (latent) random effects when using the Laplace approximation.
		*       Calculations are done by directly factorizing ("inverting) (Sigma^-1 + Zt*W*Z).
		*       NOTE: IT IS ASSUMED THAT SIGMA IS A DIAGONAL MATRIX
		*       This version is used for the Laplace approximation when there are only grouped random effects.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param SigmaI Inverse covariance matrix of latent random effect. Currently, this needs to be a diagonal matrix
		* \param Ztilde matrix which relates existing random effects to prediction samples
		* \param Sigma Covariance matrix of random effects
		* \param pred_mean[out] Predictive mean
		* \param pred_cov[out] Predictive covariance matrix
		* \param pred_var[out] Predictive variances
		* \param calc_pred_cov If true, predictive covariance matrix is also calculated
		* \param calc_pred_var If true, predictive variances are also calculated
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		*/
		void PredictLaplaceApproxGroupedRE(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const sp_mat_t& SigmaI,
			bool has_vecchia_gp,
			const sp_mat_t& B,
			const sp_mat_t& D_inv,
			const sp_mat_t& Bpo,
			sp_mat_t& Bp,
			const vec_t& Dp,
			bool VecchiaCondObsOnly,
			const sp_mat_t& Ztilde,
			const sp_mat_t& Sigma,
			vec_t& pred_mean,
			T_mat& pred_cov,
			vec_t& pred_var,
			bool calc_pred_cov,
			bool calc_pred_var,
			bool calc_mode);

		/*!
		* \brief Make predictions for the (latent) random effects when using the Laplace approximation.
		*       Calculations are done by directly factorizing ("inverting) (Sigma^-1 + Zt*W*Z).
		*       This version is used for the Laplace approximation when there are only grouped random effects with only one grouping variable.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma2 Variance of random effects
		* \param random_effects_indices_of_pred Indices that indicate to which training data random effect every prediction point is related. -1 means to none in the training data
		* \param num_data_pred Number of prediction points
		* \param Cross_Cov Cross covariance matrix between predicted and observed random effects ("=Cov(y_p,y)", = Ztilde * Sigma)
		* \param pred_mean[out] Predictive mean
		* \param pred_cov[out] Predictive covariance matrix
		* \param pred_var[out] Predictive variances
		* \param calc_pred_cov If true, predictive covariance matrix is also calculated
		* \param calc_pred_var If true, predictive variances are also calculated
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		*/
		void PredictLaplaceApproxOnlyOneGroupedRECalculationsOnREScale(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const double sigma2,
			const data_size_t* const random_effects_indices_of_pred,
			const data_size_t num_data_pred,
			const T_mat& Cross_Cov,
			vec_t& pred_mean,
			T_mat& pred_cov,
			vec_t& pred_var,
			bool calc_pred_cov,
			bool calc_pred_var,
			bool calc_mode);

		/*!
		* \brief Make predictions for the (latent) random effects when using the Laplace approximation.
		*		Calculations are done by factorizing ("inverting) (Sigma^-1 + W) where it is assumed that an approximate Cholesky factor
		*		of Sigma^-1 has previously been calculated using a Full-Scale-Vecchia approximation.
		*		This version is used for the Laplace approximation when there are only GP random effects and the full-scale Vecchia approximation is used.
		*		Caveat: Sigma^-1 + W can be not very sparse
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param B Matrix B in Vecchia approximation for observed locations, Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
		* \param D_inv Diagonal matrix D^-1 in Vecchia approximation for observed locations
		* \param Bpo Lower left part of matrix B in joint Vecchia approximation for observed and prediction locations with non-zero off-diagonal entries corresponding to the nearest neighbors of the prediction locations among the observed locations
		* \param Bp Lower right part of matrix B in joint Vecchia approximation for observed and prediction locations with non-zero off-diagonal entries corresponding to the nearest neighbors of the prediction locations among the prediction locations
		* \param Dp Diagonal matrix with lower right part of matrix D in joint Vecchia approximation for observed and prediction locations
		* \param chol_fact_sigma_ip Cholesky factor of 'sigma_ip'
		* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_mn sigma_resid^-1 sigma_mn'
		* \param cross_cov Cross - covariance matrix between inducing points and all data points
		* \param cross_cov_pred_ip Cross covariance matrix between prediction points and inducing points
		* \param sample_posterior If true, posterior samples are generated
		* \param num_post_samples Number of posterior samples
		* \param post_samples_id Sample from posterior without the mean, the mean is added at then end
		* \param base_seed Random number generator seed for the posterior samples
		* \param run_id Counter for seeding, increased by one if posterior samples are drawn
		* \param pred_mean[out] Predictive mean
		* \param pred_cov[out] Predictive covariance matrix
		* \param pred_var[out] Predictive variances
		* \param calc_pred_cov If true, predictive covariance matrix is also calculated
		* \param calc_pred_var If true, predictive variances are also calculated
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param CondObsOnly If true, the nearest neighbors for the predictions are found only among the observed data and Bp is an identity matrix
		*/
		void PredictLaplaceApproxFSVA(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const sp_mat_t& B,
			const sp_mat_t& D_inv,
			const sp_mat_t& Bpo,
			sp_mat_t& Bp,
			const vec_t& Dp,
			const std::shared_ptr<den_mat_t> sigma_ip,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_preconditioner_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
			const den_mat_t& sigma_woodbury,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			const den_mat_t& chol_ip_cross_cov,
			const den_mat_t& chol_ip_cross_cov_preconditioner,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			const den_mat_t& cross_cov_pred_ip,
			const den_mat_t& Bt_D_inv_B_cross_cov,
			const den_mat_t& D_inv_B_cross_cov,
			bool sample_posterior,
			int num_post_samples,
			den_mat_t& post_samples_id,
			int base_seed,
			uint64_t& run_id,
			vec_t& pred_mean,
			den_mat_t& pred_cov,
			vec_t& pred_var,
			bool calc_pred_cov,
			bool calc_pred_var,
			bool calc_mode,
			bool CondObsOnly,
			bool GPU_use);

		/*!
		* \brief Make predictions for the (latent) random effects when using the Laplace approximation.
		*       Calculations are done by factorizing ("inverting) (Sigma^-1 + W) where it is assumed that an approximate Cholesky factor
		*       of Sigma^-1 has previously been calculated using a Vecchia approximation.
		*       This version is used for the Laplace approximation when there are only GP random effects and the Vecchia approximation is used.
		*       Caveat: Sigma^-1 + W can be not very sparse
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param B Matrix B in Vecchia approximation for observed locations, Sigma^-1 = B^T D^-1 B ("=" Cholesky factor)
		* \param D_inv Diagonal matrix D^-1 in Vecchia approximation for observed locations
		* \param Bpo Lower left part of matrix B in joint Vecchia approximation for observed and prediction locations with non-zero off-diagonal entries corresponding to the nearest neighbors of the prediction locations among the observed locations
		* \param Bp Lower right part of matrix B in joint Vecchia approximation for observed and prediction locations with non-zero off-diagonal entries corresponding to the nearest neighbors of the prediction locations among the prediction locations
		* \param Dp Diagonal matrix with lower right part of matrix D in joint Vecchia approximation for observed and prediction locations
		* \param sample_posterior If true, posterior samples are generated
		* \param num_post_samples Number of posterior samples
		* \param post_samples_id Sample from posterior without the mean, the mean is added at then end
		* \param base_seed Random number generator seed for the posterior samples
		* \param run_id Counter for seeding, increased by one if posterior samples are drawn
		* \param pred_mean[out] Predictive mean
		* \param pred_cov[out] Predictive covariance matrix
		* \param pred_var[out] Predictive variances
		* \param calc_pred_cov If true, predictive covariance matrix is also calculated
		* \param calc_pred_var If true, predictive variances are also calculated
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		* \param CondObsOnly If true, the nearest neighbors for the predictions are found only among the observed data and Bp is an identity matrix
		* \param num_gp GP number in case there are multiple parameters with GPs (e.g., heteroscedastic regression)
		*/
		void PredictLaplaceApproxVecchia(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			std::map<int, sp_mat_t>& B,
			std::map<int, sp_mat_t>& D_inv,
			const sp_mat_t& Bpo,
			sp_mat_t& Bp,
			const vec_t& Dp,
			bool sample_posterior,
			int num_post_samples,
			den_mat_t& post_samples_id,
			int base_seed,
			uint64_t& run_id,
			vec_t& pred_mean,
			den_mat_t& pred_cov,
			vec_t& pred_var,
			bool calc_pred_cov,
			bool calc_pred_var,
			bool calc_mode,
			bool CondObsOnly,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			const den_mat_t& chol_ip_cross_cov,
			const chol_den_mat_t& chol_fact_sigma_ip,
			int num_gp,
			data_size_t cluster_i,
			REModelTemplate<T_mat, T_chol>* re_model);

		/*!
		* \brief Sampling from the Laplace-approximated posterior
		*/
		void Sample_Posterior_LaplaceApprox_Stable(const std::shared_ptr<T_mat>& Sigma);

		/*!
		* \brief Sampling from the Laplace-approximated posterior when there are multiple levels of grouped random effects
		*/
		void Sample_Posterior_LaplaceApprox_GroupedRE(const sp_mat_t& SigmaI,
			bool has_vecchia_gp,
			const sp_mat_t& B,
			const sp_mat_t& D_inv);

			/*!
		* \brief Sampling from the Laplace-approximated posterior when there are only single-level grouped random effects
		*/
		void Sample_Posterior_LaplaceApprox_OnlyOneGroupedRE();

		/*!
		* \brief Sampling from the Laplace-approximated posterior when using a Vecchia approximation
		*/
		void Sample_Posterior_LaplaceApprox_Vecchia(const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i);

		/*!
		* \brief Sampling from the Laplace-approximated posterior when using a Full-scale Vecchia approximation
		*/
		void Sample_Posterior_LaplaceApprox_FSVA(const den_mat_t* cross_cov,
			const den_mat_t& Bt_D_inv_B_cross_cov,
			const den_mat_t& sigma_woodbury,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_woodbury_2,
			const den_mat_t& chol_ip_cross_cov,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i);

		/*!
		* \brief Sampling from the Laplace-approximated posterior when using an FITC approximation
		*/
		void Sample_Posterior_LaplaceApprox_FITC(const den_mat_t* cross_cov,
			const vec_t& fitc_resid_diag);

		void SamplePosterior_LaplaceApprox_ScaleCovariance_AddMean();

		/*!
		* \brief Make predictions for the (latent) random effects when using the Laplace approximation.
		*       This version is used for the Laplace approximation when dense matrices are used (e.g. GP models).
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param fixed_effects Fixed effects component of location parameter
		* \param sigma_ip Covariance matrix of inducing point process
		* \param chol_fact_sigma_ip Cholesky factor of 'sigma_ip'
		* \param cross_cov Cross - covariance matrix between inducing points and all data points
		* \param fitc_resid_diag Diagonal correction of predictive process
		* \param cross_cov_pred_ip Cross covariance matrix between prediction points and inducing points
		* \param has_fitc_correction If true, there is an 'fitc_resid_pred_obs' otherwise not
		* \param fitc_resid_pred_obs FITC residual "correction" for entries for which the prediction and training coordinates are the same
		* \param pred_mean[out] Predictive mean
		* \param pred_cov[out] Predictive covariance matrix
		* \param pred_var[out] Predictive variances
		* \param calc_pred_cov If true, predictive covariance matrix is also calculated
		* \param calc_pred_var If true, predictive variances are also calculated
		* \param calc_mode If true, the mode of the random effects posterior is calculated otherwise the values in mode and SigmaI_mode_ are used (default=false)
		*/
		void PredictLaplaceApproxFITC(const double* y_data,
			const int* y_data_int,
			const double* fixed_effects,
			const std::shared_ptr<den_mat_t> sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const den_mat_t* cross_cov,
			const vec_t& fitc_resid_diag,
			const den_mat_t& cross_cov_pred_ip,
			bool has_fitc_correction,
			const sp_mat_t& fitc_resid_pred_obs,
			vec_t& pred_mean,
			T_mat& pred_cov,
			vec_t& pred_var,
			bool calc_pred_cov,
			bool calc_pred_var,
			bool calc_mode,
			bool GPU_use);

//Note: the following is currently not used
//      /*!
//      * \brief Calculate variance of Laplace-approximated posterior
//      * \param ZSigmaZt Covariance matrix of latent random effect
//      * \param[out] pred_var Variance of Laplace-approximated posterior
//      */
//      void CalcVarLaplaceApproxStable(const std::shared_ptr<T_mat>& ZSigmaZt,
//          vec_t& pred_var) {
//          if (na_or_inf_during_last_call_to_find_mode_) {
//              Log::REFatal(NA_OR_INF_ERROR_);
//          }
//          CHECK(mode_has_been_calculated_);
//          pred_var = vec_t(num_re_);
//          vec_t diag_Wsqrt(information_ll_.size());
//          diag_Wsqrt.array() = information_ll_.array().sqrt();
//          T_mat L_inv_W_sqrt_ZSigmaZt = diag_Wsqrt.asDiagonal() * (*ZSigmaZt);
//          TriangularSolveGivenCholesky<T_chol, T_mat, T_mat, T_mat>(chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, L_inv_W_sqrt_ZSigmaZt, L_inv_W_sqrt_ZSigmaZt, false);
//#pragma omp parallel for schedule(static)
//          for (int i = 0; i < num_re_; ++i) {
//              pred_var[i] = (*ZSigmaZt).coeff(i,i) - L_inv_W_sqrt_ZSigmaZt.col(i).squaredNorm();
//          }
//      }//end CalcVarLaplaceApproxStable

		/*!
		* \brief Calculate variance of Laplace-approximated posterior
		* \param Sigma Covariance matrix of latent random effect
		* \param[out] pred_var Variance of Laplace-approximated posterior
		*/
		void CalcVarLaplaceApproxOnlyOneGPCalculationsOnREScale(const std::shared_ptr<T_mat>& Sigma,
			vec_t& pred_var);

		/*!
		* \brief Calculate variance of Laplace-approximated posterior
		* \param[out] pred_var Variance of Laplace-approximated posterior
		*/
		void CalcVarLaplaceApproxGroupedRE(vec_t& pred_var);

		/*!
		* \brief Calculate variance of Laplace-approximated posterior
		* \param[out] pred_var Variance of Laplace-approximated posterior
		*/
		void CalcVarLaplaceApproxOnlyOneGroupedRECalculationsOnREScale(vec_t& pred_var);

		/*!
		* \brief Calculate variance of Laplace-approximated posterior
		* \param[out] pred_var Variance of Laplace-approximated posterior
		*/
		void CalcVarLaplaceApproxVecchia(vec_t& pred_var,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i);

		/*!
		* \brief Make predictions for the response variable (label) based on predictions for the mean and variance of the latent random effects (the latent predictive distribution is marginalized out)
		* \param pred_mean[in & out] Predictive mean of latent random effects for mean. The Predictive mean for the response variables is written on this
		* \param pred_var[in & out] Predictive variances of latent random effects for mean. The predicted variance for the response variables is written on this
		* \param pred_var_mean Predictive mean of the SECOND location parameter block (the variance parameter in heteroscedastic models,
		*		the structural-zero predictor of a regression zero model, or log(shape) of a 2-block varying-shape gamma)
		* \param pred_var_var Predictive variances of latent random effects for variance parameter in heteroscedastic models
		* \param predict_var If true, predictive response variances are also calculated
		* \param pred_third_block_mean Predictive mean of the THIRD location parameter block. Only read for the likelihoods with
		*		three blocks ('hurdle_regression_gamma_varying_shape', where it is log(shape))
		*/
		void PredictResponse(vec_t& pred_mean,
			vec_t& pred_var,
			const vec_t& pred_var_mean,
			const vec_t& pred_var_var,
			bool predict_var,
			const vec_t& pred_third_block_mean = vec_t());

		/*!
		* \brief True if the predictive variance of a latent variable is zero (up to the precision of its inverse), e.g., for a Hurst
		*		process at its anchor. The predictive distribution is then a point mass at the predictive mean, and an integral over it
		*		is the value of the integrand at the predictive mean
		*/
		static bool LatentVarIsZero(double latent_var) {
			return latent_var >= 0. && std::isinf(1. / latent_var);
		}

		/*!
		* \brief Adaptive GH quadrature to calculate predictive mean of response variable
		* \param latent_mean Predictive mean of latent random effects
		* \param latent_var Predictive variances of latent random effects
		* \param second_moment If true, the second moment E( E(yp|bp)^2 | y) is calculated
		*/
		double RespMeanAdaptiveGHQuadrature(const double latent_mean,
			const double latent_var,
			bool second_moment);

		/*!
		* \brief Adaptive GH quadrature to calculate E( Var(yp | bp) | y), where Var(yp | bp) is variance of the likelihood given the location parameter bp
		* \param latent_mean Predictive mean of latent random effects
		* \param latent_var Predictive variances of latent random effects
		*/
		double ExpectedValueCondRespVarAdaptiveGHQuadrature(const double latent_mean,
			const double latent_var);

		/*!
		* \brief Calculate test negative log-likelihood using adaptive GH quadrature
		* \param y_test Test response variable
		* \param pred_mean Predictive means of the location parameter blocks (num_data x num_sets_fixed_effects_, column-major)
		* \param pred_var Predictive variances of the location parameter blocks (num_data x num_sets_fixed_effects_, column-major)
		* \param num_data Number of data points
		*/
		inline double TestNegLogLikelihoodAdaptiveGHQuadrature(const label_t* y_test,
			const double* pred_mean,
			const double* pred_var,
			const data_size_t num_data) const;

		/*!
		* \brief Find the mode of the integrand p(y | x) * N(x; pred_mean, pred_var) of the adaptive GH quadrature, starting from the
		*		best point of a grid around pred_mean and using Newton steps that are halved if they leave the support of the density
		* \param log_dens Log-density log p(y | x) as a function of x
		* \param first_deriv Its first derivative wrt x
		* \param information Its negative second derivative wrt x
		* \param pred_mean Predictive mean
		* \param pred_var Predictive variance
		* \param[out] information_at_mode Non-negative information at the mode (0 if it is not finite)
		* \return Mode
		*/
		template <typename LogDens, typename FirstDeriv, typename Information>
		inline double FindModeIntegrandAdaptiveGHQuadrature(LogDens log_dens,
			FirstDeriv first_deriv,
			Information information,
			double pred_mean,
			double pred_var,
			double& information_at_mode) const;

		/*!
		* \brief Logarithm of the integral of p(y | x) * N(x; pred_mean, pred_var) over x using adaptive GH quadrature
		* \param log_dens Log-density log p(y | x) as a function of x
		* \param mode Mode of the integrand (center of the nodes)
		* \param sqrt2_sigma_hat sqrt(2) times the standard deviation of the Gaussian approximation of the integrand at the mode
		* \param pred_mean Predictive mean
		* \param sqrt_sigma2_inv 1 / sqrt(pred_var)
		* \param[out] evaluation_failure True if the log-density is NaN or +inf at a node (a numerical failure)
		* \return Logarithm of the integral (-inf if the density is zero at all nodes, NaN if evaluation_failure)
		*/
		template <typename LogDens>
		inline double LogIntegralAdaptiveGHQuadrature(LogDens log_dens,
			double mode,
			double sqrt2_sigma_hat,
			double pred_mean,
			double sqrt_sigma2_inv,
			bool& evaluation_failure) const;

		/*!
		* \brief Logarithm of the integral of p(y | x) * N(x; pred_mean, pred_var) over x using adaptive GH quadrature with nodes
		*		around the mode of the integrand, or log p(y | pred_mean) if pred_var is zero
		* \param log_dens Log-density log p(y | x) as a function of x
		* \param first_deriv Its first derivative wrt x
		* \param information Its negative second derivative wrt x
		* \param pred_mean Predictive mean
		* \param pred_var Predictive variance
		* \param[out] evaluation_failure True if the log-density is NaN or +inf at a node (a numerical failure)
		*/
		template <typename LogDens, typename FirstDeriv, typename Information>
		inline double LogPredictiveDensityAdaptiveGHQuadrature(LogDens log_dens,
			FirstDeriv first_deriv,
			Information information,
			double pred_mean,
			double pred_var,
			bool& evaluation_failure) const;

		/*!
		* \brief Calculate the test negative log-likelihood using adaptive GH quadrature for likelihoods with additional
		*		fixed-effects-only location parameter blocks, see 'TestNegLogLikelihoodAdaptiveGHQuadrature'
		*/
		inline double TestNegLogLikelihoodAdaptiveGHQuadratureExtraBlocks(const label_t* y_test,
			const double* pred_mean,
			const double* pred_var,
			const data_size_t num_data) const;

		/*!
		* \brief Calculate the test negative log-likelihood for 'gaussian_heteroscedastic_fixed_and_random', see
		*		'TestNegLogLikelihoodAdaptiveGHQuadrature'. The mean f and the log-variance g are independent under the
		*		(Fisher-)Laplace approximation. The integral over f is N(y; mean of f, variance of f + exp(g)), and the one over g
		*		is calculated in 'LogPredictiveDensityGaussianHeteroscedastic'
		*/
		inline double TestNegLogLikelihoodGaussianHeteroscedasticFixedAndRandom(const label_t* y_test,
			const double* pred_mean,
			const double* pred_var,
			const data_size_t num_data) const;

		/*!
		* \brief Logarithm of the integral of N(y; mean of f, var_mean + exp(g)) * N(g; mean_g, var_g) over the log-variance g, using
		*		adaptive GH quadrature if the log integrand is concave where the integrand is not negligible, and adaptive
		*		Gauss-Kronrod quadrature otherwise (e.g., if the integrand has two modes)
		* \param resid2 Squared difference between y and the predictive mean of f
		* \param var_mean Predictive variance of f
		* \param mean_g Predictive mean of g
		* \param var_g Predictive variance of g
		* \param[out] evaluation_failure True if the integrand is NaN or +inf at a node (a numerical failure)
		*/
		inline double LogPredictiveDensityGaussianHeteroscedastic(double resid2,
			double var_mean,
			double mean_g,
			double var_g,
			bool& evaluation_failure) const;

		/*!
		* \brief Find the modes of the log integrand of 'LogPredictiveDensityGaussianHeteroscedastic' as a function of g and the
		*		boundaries of the interval where it is convex, if it is not concave
		* \param resid2 Squared difference between y and the predictive mean of f
		* \param var_mean Predictive variance of f
		* \param mean_g Predictive mean of g
		* \param var_g Predictive variance of g (positive)
		* \param first_deriv First derivative of log N(y; mean of f, var_mean + exp(g)) wrt g
		* \param[out] modes The one or two modes (in increasing order)
		* \param[out] points The boundaries of the interval where the log integrand is convex, followed by the minimum between the
		*		modes if there are two
		* \return False if the log integrand is concave or its derivative is not finite (then, the outputs are not used)
		*/
		template <typename FirstDeriv>
		inline bool FindCriticalPointsIntegrandGaussianHeteroscedastic(double resid2,
			double var_mean,
			double mean_g,
			double var_g,
			FirstDeriv first_deriv,
			std::vector<double>& modes,
			std::vector<double>& points) const;

		/*!
		* \brief Logarithm of the integral of exp(log_integrand(x)) over [breakpoints.front(), breakpoints.back()] using adaptive
		*		Gauss-Kronrod (7-15) quadrature: starting with the intervals between the breakpoints, the interval with the largest
		*		error estimate is bisected until the sum of the error estimates is at most 1e-10 times the integral
		* \param log_integrand Logarithm of the integrand
		* \param breakpoints Sorted breakpoints (e.g., the modes of the integrand)
		* \param log_scale Logarithm of a value of the order of the largest value of the integrand (e.g., at the largest mode)
		* \param[out] evaluation_failure True if log_integrand is NaN or +inf at a node (a numerical failure)
		* \return Logarithm of the integral (NaN if evaluation_failure)
		*/
		template <typename LogIntegrand>
		inline double LogIntegralAdaptiveGaussKronrod(LogIntegrand log_integrand,
			const std::vector<double>& breakpoints,
			double log_scale,
			bool& evaluation_failure) const;

		/*!
		* \brief Root of a function on [lower, upper] using bisection, where the function has different signs at lower and upper
		*/
		template <typename Function>
		static double RootBisection(Function function,
			double lower,
			double upper);

		static string_t ParseLikelihoodAlias(const string_t& likelihood) {
			if (likelihood == string_t("binary_probit")) {
				return "bernoulli_probit";
			}
			else if (likelihood == string_t("binary") || likelihood == string_t("binary_logit")) {
				return "bernoulli_logit";
			}
			else if (likelihood == string_t("binomial")) {
				return "binomial_logit";
			}
			else if (likelihood == string_t("quasi_binary_probit")) {
				return "quasi_bernoulli_probit";
			}
			else if (likelihood == string_t("quasi_binary") || likelihood == string_t("quasi_binary_logit")) {
				return "quasi_bernoulli_logit";
			}
			else if (likelihood == string_t("regression")) {
				return "gaussian";
			}
			else if (likelihood == string_t("nbinom2") || likelihood == string_t("negative_binomial_2") || likelihood == string_t("negative_binomial2")) {
				return "negative_binomial";
			}
			else if (likelihood == string_t("nbinom1") || likelihood == string_t("negative_binomial1")) {
				return "negative_binomial_1";
			}
			else if (likelihood == string_t("student_t") || likelihood == string_t("student-t") ||
				likelihood == string_t("t_distribution") || likelihood == string_t("t-distribution")) {
				return "t";
			}
			else if (likelihood == string_t("log-normal") || likelihood == string_t("log_normal")) {
				return "lognormal";
			}
			else if (likelihood == string_t("beta-binomial") || likelihood == string_t("betabinomial")) {
				return "beta_binomial";
			}
			else if (likelihood == string_t("zero-inflated-gamma") || likelihood == string_t("zero_inflated_gamma")) {
				return "hurdle_gamma";
			}
			else if (likelihood == string_t("zero_inflated_lognormal") || likelihood == string_t("zero-inflated-lognormal")) {
				return "hurdle_lognormal";
			}
			else if (likelihood == string_t("hurdle_poisson")) {
				return "zero_inflated_poisson";
			}
			else if (likelihood == string_t("zero_inflated_nbinom2") || likelihood == string_t("zero_inflated_negative_binomial_2") || likelihood == string_t("zero_inflated_nbinom") ||
				likelihood == string_t("hurdle_negative_binomial") || likelihood == string_t("hurdle_nbinom2") || likelihood == string_t("hurdle_negative_binomial_2")) {
				return "zero_inflated_negative_binomial";
			}
			else if (likelihood == string_t("zero_inflated_nbinom1") || likelihood == string_t("hurdle_negative_binomial_1") || likelihood == string_t("hurdle_nbinom1")) {
				return "zero_inflated_negative_binomial_1";
			}
			else if (likelihood == string_t("zero_inflated_gpd")) {
				return "hurdle_gpd";
			}
			else if (likelihood == string_t("zero_inflated_egpd_power")) {
				return "hurdle_egpd_power";
			}
			else if (likelihood == string_t("zero_inflated_egpd_power_mixture")) {
				return "hurdle_egpd_power_mixture";
			}
			else if (likelihood == string_t("zero_inflated_egpd_beta")) {
				return "hurdle_egpd_beta";
			}
			else if (likelihood == string_t("zero_inflated_egpd_power_beta")) {
				return "hurdle_egpd_power_beta";
			}
			// Regression (fixed-effects) structural-zero-model aliases, analogous to the constant ones above (with "regression"
			// inserted after the family prefix). Positive-continuous bases have canonical name "hurdle_regression_<base>"; count
			// bases have canonical name "zero_inflated_regression_<base>"; the other prefix is accepted as an alias.
			else if (likelihood == string_t("zero-inflated-regression-gamma") || likelihood == string_t("zero_inflated_regression_gamma")) {
				return "hurdle_regression_gamma";
			}
			else if (likelihood == string_t("zero_inflated_regression_lognormal") || likelihood == string_t("zero-inflated-regression-lognormal")) {
				return "hurdle_regression_lognormal";
			}
			else if (likelihood == string_t("hurdle_regression_poisson")) {
				return "zero_inflated_regression_poisson";
			}
			else if (likelihood == string_t("zero_inflated_regression_nbinom2") || likelihood == string_t("zero_inflated_regression_negative_binomial_2") || likelihood == string_t("zero_inflated_regression_nbinom") ||
				likelihood == string_t("hurdle_regression_negative_binomial") || likelihood == string_t("hurdle_regression_nbinom2") || likelihood == string_t("hurdle_regression_negative_binomial_2")) {
				return "zero_inflated_regression_negative_binomial";
			}
			else if (likelihood == string_t("zero_inflated_regression_nbinom1") || likelihood == string_t("hurdle_regression_negative_binomial_1") || likelihood == string_t("hurdle_regression_nbinom1")) {
				return "zero_inflated_regression_negative_binomial_1";
			}
			else if (likelihood == string_t("zero_inflated_regression_gpd")) {
				return "hurdle_regression_gpd";
			}
			else if (likelihood == string_t("zero_inflated_regression_egpd_power")) {
				return "hurdle_regression_egpd_power";
			}
			else if (likelihood == string_t("zero_inflated_regression_egpd_power_mixture")) {
				return "hurdle_regression_egpd_power_mixture";
			}
			else if (likelihood == string_t("zero_inflated_regression_egpd_beta")) {
				return "hurdle_regression_egpd_beta";
			}
			else if (likelihood == string_t("zero_inflated_regression_egpd_power_beta")) {
				return "hurdle_regression_egpd_power_beta";
			}
			else if (likelihood == string_t("zero-censored-power-normal")) {
				return "zero_censored_power_transformed_normal";
			}
			else if (likelihood == string_t("zero-censored-power-normal-heteroscedastic") ||
				likelihood == string_t("zero_censored_power_transformed_normal_het")) {
				return "zero_censored_power_transformed_normal_heteroscedastic";
			}
			else if (likelihood == string_t("quantile") || likelihood == string_t("quantile_regression")) {
				return "asymmetric_laplace";
			}
			return likelihood;
		}

		string_t ParseLikelihoodAliasVarianceCorrection(const string_t& likelihood) {
			if (likelihood.size() > 23) {
				if (likelihood.substr(likelihood.size() - 23) == string_t("_var_cor_pred_freq_asym")) {
					use_variance_correction_for_prediction_ = true;
					var_cor_pred_version_ = "freq_asymptotic";
					return likelihood.substr(0, likelihood.size() - 23);
				}
			}
			if (likelihood.size() > 16) {
				if (likelihood.substr(likelihood.size() - 16) == string_t("_var_cor_pred_lr")) {
					use_variance_correction_for_prediction_ = true;
					var_cor_pred_version_ = "learning_rate";
					return likelihood.substr(0, likelihood.size() - 16);
				}
			}
			return likelihood;
		}

		string_t ParseLikelihoodAliasKinkClipping(const string_t& likelihood) {
			if (likelihood.size() > 14) {
				if (likelihood.substr(likelihood.size() - 14) == string_t("_kink_clipping")) {
					kink_cliping_ = true;
					return likelihood.substr(0, likelihood.size() - 14);
				}
			}
			return likelihood;
		}

		/*!
		* \brief Parse the suffix that enables the refinement of the posterior mode after the quasi-Newton mode finding.
		*			'_ssn_alm' runs a semismooth Newton method applied to the subproblems of an augmented Lagrangian method
		*			(SSN-ALM), '_admm_ssn_alm' additionally warm starts it with an alternating direction method of multipliers
		*			(ADMM), and '_admm' runs that method alone, which is a baseline for measuring what the warm start
		*			contributes. All three refine the mode only when the exact non-smooth KKT conditions are violated after the
		*			(Fisher) quasi-Newton mode finding; the '_always' variants run it unconditionally, which is mainly meant
		*			for testing and for measuring the cost of the refinement.
		*			The suffixes are tested from the longest to the shortest one because they are suffixes of one another
		*/
		string_t ParseLikelihoodAliasModeRefinement(const string_t& likelihood) {
			const std::vector<std::pair<string_t, ModeRefinement>> refinement_suffixes = {
				{ "_admm_ssn_alm_always", ModeRefinement::kADMMSSNALMAlways },
				{ "_ssn_alm_always", ModeRefinement::kSSNALMAlways },
				{ "_admm_ssn_alm", ModeRefinement::kADMMSSNALMIfNeeded },
				{ "_admm_always", ModeRefinement::kADMMAlways },
				{ "_ssn_alm", ModeRefinement::kSSNALMIfNeeded },
				{ "_admm", ModeRefinement::kADMMIfNeeded } };
			for (const auto& suffix : refinement_suffixes) {
				const size_t length = suffix.first.size();
				if (likelihood.size() > length && likelihood.substr(likelihood.size() - length) == suffix.first) {
					mode_refinement_ = suffix.second;
					return likelihood.substr(0, likelihood.size() - length);
				}
			}
			return likelihood;
		}

		string_t ParseLikelihoodAliasModeFindingMethod(const string_t& likelihood) {
			if (likelihood.size() > 29) {
				if (likelihood.substr(likelihood.size() - 29) == string_t("_fisher_mode_finding_continue")) {
					use_fisher_for_mode_finding_ = true;
					continue_mode_finding_after_fisher_ = true;
					user_defined_mode_finding_approach_ = true;
					return likelihood.substr(0, likelihood.size() - 29);
				}
			}
			if (likelihood.size() > 24) {
				if (likelihood.substr(likelihood.size() - 24) == string_t("_not_fisher_mode_finding")) {
					use_fisher_for_mode_finding_ = false;
					user_defined_mode_finding_approach_ = true;
					return likelihood.substr(0, likelihood.size() - 24);
				}
			}
			if (likelihood.size() > 20) {
				if (likelihood.substr(likelihood.size() - 20) == string_t("_fisher_mode_finding")) {
					use_fisher_for_mode_finding_ = true;
					user_defined_mode_finding_approach_ = true;
					return likelihood.substr(0, likelihood.size() - 20);
				}
			}
			return likelihood;
		}

		string_t ParseLikelihoodAliasApproximationType(const string_t& likelihood) {
			if (likelihood.size() > 24) {
				if (likelihood.substr(likelihood.size() - 24) == string_t("_fisher_laplace_combined")) {
					approximation_type_ = "laplace";
					user_defined_approximation_type_ = "laplace";
					use_fisher_for_mode_finding_ = true;
					return likelihood.substr(0, likelihood.size() - 24);
				}
			}
			if (likelihood.size() > 15) {
				if (likelihood.substr(likelihood.size() - 15) == string_t("_fisher-laplace") ||
					likelihood.substr(likelihood.size() - 15) == string_t("_fisher_laplace")) {
					approximation_type_ = "fisher_laplace";
					user_defined_approximation_type_ = "fisher_laplace";
					return likelihood.substr(0, likelihood.size() - 15);
				}
			}
			if (likelihood.size() > 19) {
				if (likelihood.substr(likelihood.size() - 19) == string_t("_triangular_kernel_curvature")) {
					approximation_type_ = "triangular_kernel_curvature";
					user_defined_approximation_type_ = "triangular_kernel_curvature";
					return likelihood.substr(0, likelihood.size() - 19);
				}
			}
			if (likelihood.size() > 4) {
				if (likelihood.substr(likelihood.size() - 4) == string_t("_tkc") || likelihood.substr(likelihood.size() - 4) == string_t("_TKC")) {
					approximation_type_ = "triangular_kernel_curvature";
					user_defined_approximation_type_ = "triangular_kernel_curvature";
					return likelihood.substr(0, likelihood.size() - 4);
				}
			}
			if (likelihood.size() > 8) {
				if (likelihood.substr(likelihood.size() - 8) == string_t("_laplace") && likelihood != string_t("asymmetric_laplace")) {
					approximation_type_ = "laplace";
					user_defined_approximation_type_ = "laplace";
					return likelihood.substr(0, likelihood.size() - 8);
				}
			}
			return likelihood;
		}

		string_t ParseLikelihoodAliasEstimateAdditionalPars(const string_t& likelihood) {
			if (likelihood.size() > 16) {
				if (likelihood.substr(likelihood.size() - 16) == string_t("_use_likelihoods")) {
					use_likelihoods_file_for_gaussian_ = true;
					return likelihood.substr(0, likelihood.size() - 16);
				}
			}
			if (likelihood.size() > 7) {
				if (likelihood.substr(likelihood.size() - 7) == string_t("_fix_df")) {
					estimate_df_t_ = false;
					return likelihood.substr(0, likelihood.size() - 7);
				}
			}
			return likelihood;
		}

		/*!
		* \brief Transform from the latent to the response variable scale (often this is the inverse link function) conditional on the random and fixed effects
		*			This is only used by the 'ConvertOutput()' function in regression_objective.hpp
		*/
		double TransformToResponseScale(const double value) const;

	private:

		/*!
		* \brief Apply a per-sample kernel to all data points and write the results, multiplied by the sample weights, to 'out'
		*			This factors out the OpenMP loop that is used by the per-sample log-likelihood, gradient, and information calculations
		* \param[out] out Vector of length at least num_data_
		* \param kernel Callable that takes a sample index and returns the unweighted value for this sample
		*/
		template <class Kernel>
		void ForEachSampleWeighted(vec_t& out, Kernel kernel) const {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.0;
				out[i] = w * kernel(i);
			}
		}//end ForEachSampleWeighted

		/*!
		* \brief Sum a per-sample kernel over all data points, weighted by the sample weights
		* \param kernel Callable that takes a sample index and returns the unweighted value for this sample
		* \return sum_i w_i * kernel(i)
		*/
		template <class Kernel>
		double SumOverSamplesWeighted(Kernel kernel) const {
			double sum_kernel = 0.;
			ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& sum_kernel) {
				const double w = has_weights_ ? weights_[i] : 1.0;
				sum_kernel += w * kernel(i);
			}, sum_kernel);
			return sum_kernel;
		}//end SumOverSamplesWeighted

		/*!
		* \brief Aggregate a per-sample quantity to the scale of the modes (= Z^T v), separately for every set of random effects
		* \param v_data_scale Vector of length num_data_ * num_sets_re_ on the scale of the data
		* \param[out] v_mode_scale Vector of length dim_mode_per_set_re_ * num_sets_re_ on the scale of the modes
		*/
		void ReduceToModeScale(const vec_t& v_data_scale, vec_t& v_mode_scale) const {
			for (int igp = 0; igp < num_sets_re_; ++igp) {
				CalcZtVGivenIndices(num_data_, dim_mode_per_set_re_, random_effects_indices_of_data_,
					v_data_scale.data() + num_data_ * igp, v_mode_scale.data() + dim_mode_per_set_re_ * igp, true);
			}
		}//end ReduceToModeScale

		/*!
		* \brief Sum of the sample weights (= num_data_ if no weights are used)
		*			The log-likelihood contribution of every sample is multiplied by its weight, so the parts of the
		*			logarithmic normalizing constant that are identical for all samples must be scaled by this sum and
		*			not by the number of samples
		*/
		double SumOfWeights() const {
			if (!has_weights_) {
				return (double)num_data_;
			}
			return SumOverSamplesWeighted([](data_size_t) { return 1.; });
		}//end SumOfWeights

		/*! \brief Report that the calling function does not support the current likelihood */
		void NotSupportedForLikelihood(const char* caller) const {
			Log::REFatal("%s: Likelihood of type '%s' is not supported ", caller, likelihood_type_.c_str());
		}

		/*! \brief Report that the calling function does not support the current likelihood in combination with 'approximation_type' */
		void NotSupportedForLikelihoodAndApproximation(const char* caller, const string_t& approximation_type) const {
			Log::REFatal("%s: Likelihood of type '%s' is not supported for approximation_type = '%s' ", caller, likelihood_type_.c_str(), approximation_type.c_str());
		}

		/*! \brief True for the likelihoods for which the single-sample functions (used only by 'TestNegLogLikelihoodAdaptiveGHQuadrature()') are not implemented */
		bool NotImplementedForOneSample() const {
			return likelihood_type_ == "binomial_probit" || likelihood_type_ == "binomial_logit" ||
				likelihood_type_ == "beta_binomial" || likelihood_type_ == "quasi_bernoulli_probit" || likelihood_type_ == "quasi_bernoulli_logit" ||
				HasVaryingShapeBlock() || IsTweedieVaryingDispersion();// the density depends on a second location parameter block, which the single-sample interface does not provide
		}

		/*!
		* \brief True for the likelihoods with additional location parameter blocks that are related to fixed effects only
		*		(num_sets_re_ = 1), for which the single-sample functions '*OneSampleExtraBlocks' are implemented
		*/
		bool SupportsTestLogLikExtraBlocks() const {
			return num_sets_re_ == 1 && num_sets_fixed_effects_ > 1 && (likelihood_type_ == "gaussian_heteroscedastic" || IsZeroCensPowNormHetero() ||
				IsHurdleRegression() || IsZeroInflatedCountRegression() || IsGammaVaryingShape() || IsZeroCensShiftedGammaVaryingShape() ||
				IsTweedieVaryingDispersion());
		}

		/*!
		* \brief Complete log-density of one observation of a likelihood with additional fixed-effects-only location parameter
		*		blocks (see 'SupportsTestLogLikExtraBlocks'), i.e., including the parts that 'LogLikelihood' keeps in
		*		'log_normalizing_constant_'. For the varying-dispersion Tweedie likelihoods, the normalizer of the marginal
		*		density of y is included only if 'incl_norm_const' is true (the joint variants use the marginal density here)
		* \param y Response variable
		* \param y_int Response variable if it is integer-valued
		* \param loc_eta Location parameter of the first block (random plus fixed effects)
		* \param extra Values of the additional location parameter blocks (block 1 in extra[0], block 2 in extra[1])
		* \param incl_norm_const Only relevant for the Tweedie likelihoods, see above
		*/
		inline double LogLikOneSampleExtraBlocks(double y, int y_int, double loc_eta, const double* extra, bool incl_norm_const) const {
			if (likelihood_type_ == "gaussian_heteroscedastic") {
				return LogLikGaussianHeteroscedastic(y, loc_eta, extra[0], true);
			}
			else if (IsZeroCensPowNormHetero()) {
				return LogLikZeroCensPowNormHetero(y, loc_eta, extra[0], true);
			}
			else if (IsHurdleRegression()) {
				if (y <= 0.) return -SoftplusStable(-extra[0]);// log(pi)
				const string_t& base = HurdleRegressionBaseType();
				const bool egpd_base = base != "hurdle_gamma" && base != "hurdle_lognormal";
				double ll = (egpd_base ? EGPDLogDensityForTestLogLik(y, loc_eta) : HurdleRegressionBaseLogLikLocDep(y, loc_eta)) -
					SoftplusStable(extra[0]);// + log(1 - pi)
				if (base == "hurdle_gamma") {
					ll += aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0]) + (aux_pars_[0] - 1.) * std::log(y);
				}
				else if (base == "hurdle_lognormal") {
					ll += -M_LOGSQRT2PI - 0.5 * std::log(aux_pars_[0]) - std::log(y);
				}
				return ll;// the EGPD bases return the complete density
			}
			else if (IsZeroInflatedCountRegression()) {
				double ll = LogLikZICountRegression(y_int, loc_eta, extra[0]);
				if (y_int > 0) {
					const string_t& base = ZICountRegressionBaseType();
					if (base == "zero_inflated_negative_binomial") {
						const double kappa = aux_pars_[0];
						ll += std::lgamma((double)y_int + kappa) - std::lgamma((double)y_int + 1.) + kappa * std::log(kappa) - std::lgamma(kappa);
					}
					else if (base == "zero_inflated_negative_binomial_1") {
						ll += LogNormalizingConstantNegBin1OneSample(y_int);
					}
					else {
						ll -= std::lgamma((double)y_int + 1.);
					}
				}
				return ll;
			}
			else if (IsGammaVaryingShape()) {
				if (likelihood_type_ == "hurdle_regression_gamma_varying_shape") {// extra[0] = structural-zero logit, extra[1] = log(shape)
					if (y <= 0.) return -SoftplusStable(-extra[0]);
					return LogLikGammaVarShape(y, loc_eta, extra[1]) - SoftplusStable(extra[0]);
				}
				if (likelihood_type_ == "hurdle_gamma_varying_shape") {
					const double p0 = aux_pars_original_[0];
					if (y <= 0.) return std::log(p0);
					return LogLikGammaVarShape(y, loc_eta, extra[0]) + std::log1p(-p0);
				}
				return LogLikGammaVarShape(y, loc_eta, extra[0]);
			}
			else if (IsZeroCensShiftedGammaVaryingShape()) {
				return LogLikZeroCensGamma_at(y, loc_eta, ZeroCensGammaVarShapeShape(extra[0]), aux_pars_[0], true);
			}
			else if (IsTweedieVaryingDispersion()) {
				const double p = GetTweediePower();
				double ll = EvaluateTweedieDevianceTerm(y, loc_eta, extra[0], p, false).value;
				if (incl_norm_const) {
					thread_local TweedieSpecialFunctionCache cache;
					const auto res = EvaluateTweedieLogNormalizer(y, extra[0], p, 0., TweedieDerivativeOrder::kValue, false, 1000000, &cache);
					ll = res.converged ? ll + res.log_a : std::numeric_limits<double>::quiet_NaN();
				}
				return ll;
			}
			NotSupportedForLikelihood(__func__);
			return 0.;
		}

		/*! \brief First derivative wrt the first location parameter block of 'LogLikOneSampleExtraBlocks' */
		inline double FirstDerivLogLikOneSampleExtraBlocks(double y, int y_int, double loc_eta, const double* extra) const {
			if (likelihood_type_ == "gaussian_heteroscedastic") return FirstDerivLogLikGaussianHeteroscedasticMean(y, loc_eta, extra[0]);
			if (IsZeroCensPowNormHetero()) return FirstDerivLogLikZeroCensPowNormHetero(y, loc_eta, extra[0]);
			if (IsHurdleRegression()) return HurdleRegression_dEta(y, loc_eta);
			if (IsZeroInflatedCountRegression()) {
				ZICountRegQuant o; ZICountRegressionQuantities(y_int, loc_eta, extra[0], o);
				return o.dEta;
			}
			if (IsGammaVaryingShape()) {
				return FirstDerivLogLikGammaVarShape(y, loc_eta, likelihood_type_ == "hurdle_regression_gamma_varying_shape" ? extra[1] : extra[0]);
			}
			if (IsZeroCensShiftedGammaVaryingShape()) return FirstDerivLogLikZeroCensGamma_at(y, loc_eta, ZeroCensGammaVarShapeShape(extra[0]), aux_pars_[0]);
			if (IsTweedieVaryingDispersion()) return EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kScore, y, loc_eta, extra[0], GetTweediePower());
			NotSupportedForLikelihood(__func__);
			return 0.;
		}

		/*! \brief Negative second derivative wrt the first location parameter block of 'LogLikOneSampleExtraBlocks' */
		inline double InformationLogLikOneSampleExtraBlocks(double y, int y_int, double loc_eta, const double* extra) const {
			if (likelihood_type_ == "gaussian_heteroscedastic") return std::exp(-extra[0]);
			if (IsZeroCensPowNormHetero()) return SecondDerivNegLogLikZeroCensPowNormHetero(y, loc_eta, extra[0]);
			if (IsHurdleRegression()) return HurdleRegression_Jeta(y, loc_eta);
			if (IsZeroInflatedCountRegression()) {
				ZICountRegQuant o; ZICountRegressionQuantities(y_int, loc_eta, extra[0], o);
				return o.Jeta;
			}
			if (IsGammaVaryingShape()) {
				return SecondDerivNegLogLikGammaVarShape(y, loc_eta, likelihood_type_ == "hurdle_regression_gamma_varying_shape" ? extra[1] : extra[0]);
			}
			if (IsZeroCensShiftedGammaVaryingShape()) return SecondDerivNegLogLikZeroCensGamma_at(y, loc_eta, ZeroCensGammaVarShapeShape(extra[0]), aux_pars_[0]);
			if (IsTweedieVaryingDispersion()) return EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kInformation, y, loc_eta, extra[0], GetTweediePower());
			NotSupportedForLikelihood(__func__);
			return 0.;
		}

		/*! \brief Report that the calling single-sample function is not implemented for the current likelihood */
		void FatalOneSampleNotImplemented(const char* caller) const {
			Log::REFatal("%s: not implemented for likelihood = '%s'. If this error happened during the GPBoost algorithm, use another 'metric' instead of the (default) 'test_neg_log_likelihood' metric ", caller, likelihood_type_.c_str());
		}



		/*!
		* \brief Calculate the part of the logarithmic normalizing constant of the likelihood that does not depend neither on aux_pars_ nor on location_par
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		*/
		void CalculateAuxQuantLogNormalizingConstant(const double* y_data,
			const int* y_data_int) {
			if (!aux_normalizing_constant_has_been_calculated_) {
				if (likelihood_type_ == "gamma") {
					double log_aux_normalizing_constant = 0.;
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						log_aux_normalizing_constant += w * AuxQuantLogNormalizingConstantGammaOneSample(y_data[i]);
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (likelihood_type_ == "negative_binomial") {
					double log_aux_normalizing_constant = 0.;
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						log_aux_normalizing_constant += w * AuxQuantLogNormalizingConstantNegBinOneSample(y_data_int[i]);
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (likelihood_type_ == "negative_binomial_1") {
					double log_aux_normalizing_constant = 0.;
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						log_aux_normalizing_constant += w * AuxQuantLogNormalizingConstantNegBin1OneSample(y_data_int[i]);
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (IsZeroInflatedCount()) {
					double log_aux_normalizing_constant = 0.;// -sum_i w_i * log(y_i!) (count-component factorial term)
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						log_aux_normalizing_constant += w * (-std::lgamma((double)y_data_int[i] + 1.));
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "binomial_logit" || likelihood_type_ == "beta_binomial") {
					CHECK(has_weights_);
					double log_aux_normalizing_constant = 0.;
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						const double w = weights_[i];// w = n = y
						const double k = w * y_data[i];// y = k / n
						log_aux_normalizing_constant += std::lgamma(w + 1.) - std::lgamma(k + 1.) - std::lgamma(w - k + 1.);
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (likelihood_type_ == "lognormal") {
					double log_aux_normalizing_constant = 0.;
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						log_aux_normalizing_constant -= w * std::log(y_data[i]);
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (likelihood_type_ == "hurdle_lognormal") {
					double log_aux_normalizing_constant = 0.;// -sum_{y>0} w * log(y)
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						if (y_data[i] > 0.) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							log_aux_normalizing_constant -= w * std::log(y_data[i]);
						}
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (likelihood_type_ == "hurdle_gamma") {
					double log_aux_normalizing_constant = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						if (y_data[i] > 0.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							log_aux_normalizing_constant += w * std::log(y_data[i]);
						}
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (IsZeroCensPowNorm()) {
					double s_logy_pos = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& s_logy_pos) {
						const double yi = y_data[i];
						if (yi > 0.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							s_logy_pos += w * std::log(yi);
						}
					}, s_logy_pos);
					aux_log_normalizing_constant_ = s_logy_pos;
				}
				else if (likelihood_type_ == "zoctn") {
					double log_aux_normalizing_constant = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& log_aux_normalizing_constant) {
						const double yi = y_data[i];
						if (yi > 0.0 && yi < 1.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							log_aux_normalizing_constant += w * (-std::log(yi) - std::log1p(-yi));
						}
					}, log_aux_normalizing_constant);
					aux_log_normalizing_constant_ = log_aux_normalizing_constant;
				}
				else if (IsHurdleRegression()) {
					const string_t base = HurdleRegressionBaseType();
					double c = 0.;
					if (base == "hurdle_gamma" || base == "hurdle_lognormal") {
						const double sgn = (base == "hurdle_gamma") ? 1. : -1.;// +log(y) for gamma, -log(y) for lognormal (over positive observations)
						ParallelSum(num_data_, [&](data_size_t i, double& c) {
							if (y_data[i] > 0.) { const double w = has_weights_ ? weights_[i] : 1.0; c += sgn * w * std::log(y_data[i]); }
						}, c);
					}
					aux_log_normalizing_constant_ = c;// 0 for EGPD bases (EvaluateEGPD returns the complete density)
				}
				else if (IsGammaVaryingShape()) {
					aux_log_normalizing_constant_ = 0.;// every term of the density depends on the location parameters (through the shape)
				}
				else if (!IsGaussianLikelihood() && !IsGaussianHeteroscedastic() && !IsEGPDLikelihood() && !IsHurdleEGPD() &&
					likelihood_type_ != "bernoulli_probit" && likelihood_type_ != "bernoulli_logit" &&
					likelihood_type_ != "poisson" && !IsTweedie() && likelihood_type_ != "t" && likelihood_type_ != "beta" &&
					likelihood_type_ != "zero_one_censored_transformed_beta" && likelihood_type_ != "zero_one_censored_shifted_gamma" && !IsZeroCensShiftedGamma() &&
					likelihood_type_ != "asymmetric_laplace" && likelihood_type_ != "quasi_bernoulli_probit" && likelihood_type_ != "quasi_bernoulli_logit") {
					NotSupportedForLikelihood(__func__);
				}
				aux_normalizing_constant_has_been_calculated_ = true;
			}
		}//end CalculateAuxQuantLogNormalizingConstant

		inline double AuxQuantLogNormalizingConstantGammaOneSample(const double y) const {
			return(std::log(y));
		}

		inline double AuxQuantLogNormalizingConstantNegBinOneSample(const int y) const {
			return(-std::lgamma(y + 1));
		}

		inline double AuxQuantLogNormalizingConstantNegBin1OneSample(const int y) const {
			return(-std::lgamma(y + 1));
		}

		/*!
		* \brief Calculate the logarithmic normalizing constant of the likelihood (not depending on location_par)
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		*/
		void CalculateLogNormalizingConstant(const double* y_data,
			const int* y_data_int) {
			if (!normalizing_constant_has_been_calculated_) {
				CalculateAuxQuantLogNormalizingConstant(y_data, y_data_int);
				if (IsEGPDLikelihood()) {
					log_normalizing_constant_ = 0.;
				}
				else if (IsHurdleRegression()) {
					// The structural-zero mixture terms log(pi_i)/log(q_i) depend on zeta and are handled per-sample; only the aux-dependent
					// base normalizer over positive observations remains (0 for EGPD bases, whose density is complete in EvaluateEGPD).
					const string_t base = HurdleRegressionBaseType();
					if (base == "hurdle_gamma" || base == "hurdle_lognormal") {
						double w_pos = 0.;
						ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& w_pos) {
							if (y_data[i] > 0.) w_pos += has_weights_ ? weights_[i] : 1.0;
						}, w_pos);
						if (base == "hurdle_gamma") log_normalizing_constant_ = w_pos * (aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0])) + (aux_pars_[0] - 1.) * aux_log_normalizing_constant_;
						else log_normalizing_constant_ = w_pos * (-M_LOGSQRT2PI - 0.5 * std::log(aux_pars_[0])) + aux_log_normalizing_constant_;
					}
					else log_normalizing_constant_ = 0.;// EGPD bases
				}
				else if (IsGammaVaryingShape()) {
					// The gamma density is fully evaluated per-sample (it depends on the location parameters through the shape).
					// Only the constant structural-zero mixture terms of 'hurdle_gamma_varying_shape' remain; for
					// 'hurdle_regression_gamma_varying_shape' they depend on zeta and are handled per-sample as well.
					if (likelihood_type_ == "hurdle_gamma_varying_shape") {
						const double p0 = aux_pars_original_[0];
						const double log_q = std::log1p(-p0), log_p0 = std::log(p0);
						double w_pos = 0., w_zero = 0.;
						ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& w_pos, double& w_zero) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							if (y_data[i] > 0.) w_pos += w; else w_zero += w;
						}, w_pos, w_zero);
						log_normalizing_constant_ = w_zero * log_p0 + w_pos * log_q;
					}
					else log_normalizing_constant_ = 0.;
				}
				else if (IsHurdleEGPD()) {
					// The positive EGPD density is fully evaluated per-sample; only the mixture constants remain: w_zero*log(p0) + w_pos*log(q).
					const double p0 = aux_pars_original_[num_aux_pars_ - 1];
					const double log_q = std::log1p(-p0), log_p0 = std::log(p0);
					double w_pos = 0., w_zero = 0.;
					ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& w_pos, double& w_zero) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						if (y_data[i] > 0.) w_pos += w; else w_zero += w;
					}, w_pos, w_zero);
					log_normalizing_constant_ = w_zero * log_p0 + w_pos * log_q;
				}
				else if (likelihood_type_ == "poisson") {
					const double aux_const = SumOverSamplesWeighted([&](data_size_t i) { return LogNormalizingConstantPoissonOneSample(y_data_int[i]); });
					log_normalizing_constant_ = aux_const;
				}
				else if (likelihood_type_ == "gamma") {
					log_normalizing_constant_ = LogNormalizingConstantGamma();
				}
				else if (IsTweedieVaryingDispersion()) {
					log_normalizing_constant_ = 0.;// the normalizer depends on the log(dispersion) block and is added in 'LogLikelihood'
				}
				else if (IsTweedieConstantDispersion()) {
					const double phi = aux_pars_[0];
					const double p = GetTweediePower();
					const double log_phi = std::log(phi);
					const auto transform = GetTweediePowerTransform();
					double sum_a = 0., sum_rho = 0., sum_theta = 0.;
					// If the series cannot be evaluated for an observation (e.g., for a very small dispersion at a trial point of the
					//	optimizer), the log-likelihood is NaN, which the optimizers treat as an unsuccessful trial point.
					//	Observations with a zero weight are not evaluated
					bool evaluation_failure = false;
					data_size_t fail_index = 0;
					// Each thread uses its own persistent special-function cache (thread_local => reused across calls, e.g. when only phi changes).
					ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& sum_a, double& sum_rho, double& sum_theta) {
						const double w = has_weights_ ? weights_[i] : 1.;
						if (w == 0.) return;
						thread_local TweedieSpecialFunctionCache cache;
						const auto res = EvaluateTweedieNormalizerOneObs(y_data[i], i, log_phi, p, transform, TweedieDerivativeOrder::kFirst, &cache);
						if (!res.converged || !std::isfinite(res.log_a) || !std::isfinite(res.d_rho) || !std::isfinite(res.d_theta)) {
#pragma omp critical
							{
								evaluation_failure = true;
								fail_index = i;
							}
						}
						else {
							sum_a += w * res.log_a;
							sum_rho += w * res.d_rho;
							sum_theta += w * res.d_theta;
						}
					}, sum_a, sum_rho, sum_theta);
					if (evaluation_failure) {
						Log::REDebug("The Tweedie density could not be evaluated for y = %g, phi = %g, p = %g ", y_data[fail_index], phi, p);
						sum_a = sum_rho = sum_theta = std::numeric_limits<double>::quiet_NaN();
					}
					tweedie_sum_d_log_a_rho_ = sum_rho;
					tweedie_sum_d_log_a_theta_ = sum_theta;
					// Snapshot the parameters the cached normalizer aggregates correspond to (verified in CalcGradNegLogLikAuxPars).
					tweedie_cached_phi_ = phi;
					tweedie_cached_p_ = p;
					log_normalizing_constant_ = sum_a;
				}
				else if (likelihood_type_ == "negative_binomial") {
					log_normalizing_constant_ = LogNormalizingConstantNegBin(y_data_int);
				}
				else if (likelihood_type_ == "negative_binomial_1") {
					log_normalizing_constant_ = LogNormalizingConstantNegBin1(y_data_int);
				}
				else if (likelihood_type_ == "zero_inflated_poisson") {
					// Total constant = sum_{y>0} w * log(q) - sum_i w * log(y!). The log(q) factor for the positive-count branch;
					// the y=0 mixture log D = log(pi + q*f0) is location-dependent and handled in the per-sample log-likelihood.
					const double log_q = std::log1p(-aux_pars_original_[0]);
					double w_pos = 0.;
					ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& w_pos) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						if (y_data_int[i] > 0) w_pos += w;
					}, w_pos);
					log_normalizing_constant_ = w_pos * log_q + aux_log_normalizing_constant_;
				}
				else if (IsZeroInflatedCountRegression()) {
					// Base-count normalizer over positive observations only (the per-sample log(pi)/log(q) mixture terms depend on zeta and are in the per-sample log-likelihood).
					const string_t base = ZICountRegressionBaseType();
					if (base == "zero_inflated_negative_binomial") {
						const double kappa = aux_pars_[0];
						const double kappa_term = kappa * std::log(kappa) - std::lgamma(kappa);
						double c = 0.;
						ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& c) {
							if (y_data_int[i] > 0) { const double w = has_weights_ ? weights_[i] : 1.0; c += w * (std::lgamma((double)y_data_int[i] + kappa) - std::lgamma((double)y_data_int[i] + 1.) + kappa_term); }
						}, c);
						log_normalizing_constant_ = c;
					}
					else if (base == "zero_inflated_negative_binomial_1") {
						log_normalizing_constant_ = LogNormalizingConstantNegBin1(y_data_int);// y=0 contributes 0
					}
					else {// zero_inflated_poisson
						log_normalizing_constant_ = aux_log_normalizing_constant_;// -sum_i w * log(y!)
					}
				}
				else if (likelihood_type_ == "zero_inflated_negative_binomial") {
					// Positive-count NB2 normalizer over y>0 only (the y=0 mixture log D is location/shape-dependent, handled per-sample).
					// Note: the base NB2 one-sample normalizer at y=0 equals kappa*log(kappa) != 0, so we must restrict to y>0.
					const double kappa = aux_pars_[0];
					const double log_q = std::log1p(-aux_pars_original_[1]);
					const double kappa_term = kappa * std::log(kappa) - std::lgamma(kappa);
					double c = 0.;
					ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& c) {
						if (y_data_int[i] > 0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							c += w * (std::lgamma((double)y_data_int[i] + kappa) - std::lgamma((double)y_data_int[i] + 1.) + kappa_term + log_q);
						}
					}, c);
					log_normalizing_constant_ = c;
				}
				else if (likelihood_type_ == "zero_inflated_negative_binomial_1") {
					// NB1 one-sample normalizer at y=0 equals 0, so the base sum over all data equals the sum over y>0. Add w_pos*log(q).
					const double log_q = std::log1p(-aux_pars_original_[1]);
					double w_pos = 0.;
					ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& w_pos) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						if (y_data_int[i] > 0) w_pos += w;
					}, w_pos);
					log_normalizing_constant_ = w_pos * log_q + LogNormalizingConstantNegBin1(y_data_int);
				}
				else if (likelihood_type_ == "beta") {
					log_normalizing_constant_ = SumOfWeights() * std::lgamma(aux_pars_[0]);
				}
				else if (likelihood_type_ == "t") {
					log_normalizing_constant_ = SumOfWeights() * (-std::log(aux_pars_[0]) +
						std::lgamma((aux_pars_[1] + 1.) / 2.) - 0.5 * std::log(aux_pars_[1]) -
						std::lgamma(aux_pars_[1] / 2.) - 0.5 * std::log(M_PI));
				}
				else if (IsGaussianLikelihood()) {
					log_normalizing_constant_ = -SumOfWeights() * (M_LOGSQRT2PI + 0.5 * std::log(aux_pars_[0]));
				}
				else if (IsGaussianHeteroscedastic()) {
					log_normalizing_constant_ = -SumOfWeights() * M_LOGSQRT2PI;
				}
				else if (likelihood_type_ == "bernoulli_probit" || likelihood_type_ == "bernoulli_logit" || 
					likelihood_type_ == "quasi_bernoulli_probit" || likelihood_type_ == "quasi_bernoulli_logit") {
					log_normalizing_constant_ = 0.;
				}
				else if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "binomial_logit" || likelihood_type_ == "beta_binomial") {
					log_normalizing_constant_ = aux_log_normalizing_constant_;
				}
				else if (likelihood_type_ == "lognormal") {
					log_normalizing_constant_ = aux_log_normalizing_constant_ - SumOfWeights() * (M_LOGSQRT2PI + 0.5 * std::log(aux_pars_[0]));
				}
				else if (likelihood_type_ == "hurdle_lognormal") {
					const double p0 = aux_pars_original_[1];
					const double log_q = std::log1p(-p0), log_p0 = std::log(p0);
					double w_pos = 0., w_zero = 0.;
					ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& w_pos, double& w_zero) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						if (y_data[i] > 0.) w_pos += w; else w_zero += w;
					}, w_pos, w_zero);
					log_normalizing_constant_ = w_zero * log_p0 + w_pos * (log_q - M_LOGSQRT2PI - 0.5 * std::log(aux_pars_[0])) + aux_log_normalizing_constant_;
				}
				else if (likelihood_type_ == "hurdle_gamma") {
					const double q = 1 - aux_pars_original_[1];// = 1 - p0
					const double log_q = std::log(q);
					double w_pos = 0.0, w_zero = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& w_pos, double& w_zero) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						if (y_data[i] > 0.0) w_pos += w;
						else                 w_zero += w;
					}, w_pos, w_zero);
					log_normalizing_constant_ = w_zero * std::log(1.0 - q) + w_pos * (log_q + aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0])) +
						(aux_pars_[0] - 1.0) * aux_log_normalizing_constant_;
				}
				else if (likelihood_type_ == "zero_censored_power_transformed_normal") {
					double w_pos = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& w_pos) {
						if (y_data[i] > 0.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							w_pos += w;
						}
					}, w_pos);
					log_normalizing_constant_ = w_pos * (-std::log(aux_pars_[1]) - std::log(aux_pars_[0]) - M_LOGSQRT2PI);// Per positive y: -log(lambda) -log(sigma) - 0.5*log(2*pi)
					log_normalizing_constant_ += ((1.0 / aux_pars_[1]) - 1.0) * aux_log_normalizing_constant_;// Add the Jacobian term: (1/lambda - 1) * sum_{y>0} w * log(y)
				}
				else if (IsZeroCensPowNormHetero()) {
					// As above, but -log(sigma_i) = -location_par2_i depends on the location parameter and is therefore part
					// of the per-sample log-likelihood instead of this constant
					double w_pos = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& w_pos) {
						if (y_data[i] > 0.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							w_pos += w;
						}
					}, w_pos);
					log_normalizing_constant_ = w_pos * (-std::log(aux_pars_[0]) - M_LOGSQRT2PI);// Per positive y: -log(lambda) - 0.5*log(2*pi)
					log_normalizing_constant_ += ((1.0 / aux_pars_[0]) - 1.0) * aux_log_normalizing_constant_;// Jacobian term: (1/lambda - 1) * sum_{y>0} w * log(y)
				}
				else if (likelihood_type_ == "zoctn") {
					const double sigma = aux_pars_[0];
					const double a = aux_pars_original_[1];
					const double b = aux_pars_[2];
					double csum = 0.0;
					double w_pos = 0.0;
					ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& csum, double& w_pos) {
						const double yi = y_data[i];
						if (yi > 0.0 && yi < 1.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							w_pos += w;;
							const double s_arg = (GPBoost::logit(yi) - a) / b;
							const double x = GPBoost::sigmoid_stable(s_arg);
							const double log_x1mx = std::log(x) + std::log1p(-x);
							csum += w * log_x1mx;
						}
					}, csum, w_pos);
					log_normalizing_constant_ = csum + w_pos * (-std::log(sigma) - std::log(b) - M_LOGSQRT2PI) +
						aux_log_normalizing_constant_;
				}
				else if (likelihood_type_ == "zero_one_censored_transformed_beta") {
					double w_int = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& w_int) {
						const double yi = y_data[i];
						if (yi > 0.0 && yi < 1.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							w_int += w;
						}
					}, w_int);
					log_normalizing_constant_ = -w_int * std::log(1.0 + 2.0 * aux_pars_[1]);
				}
				else if (likelihood_type_ == "zero_one_censored_shifted_gamma") {
					const double k = aux_pars_[0];
					const double xi = aux_pars_[1];
					double s_log_yxi_int = 0.0;
					double w_int = 0.0;
					ParallelSum(num_data_, [&](data_size_t i, double& s_log_yxi_int, double& w_int) {
						const double yi = y_data[i];
						if (yi > 0.0 && yi < 1.0) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							s_log_yxi_int += w * std::log(yi + xi);
							w_int += w;
						}
					}, s_log_yxi_int, w_int);
					log_normalizing_constant_ = (k - 1.0) * s_log_yxi_int - w_int * std::lgamma(k);
				}
				else if (IsZeroCensShiftedGamma()) {
					if (IsZeroCensShiftedGammaVaryingShape()) {
						log_normalizing_constant_ = 0.;// every term of the density depends on the location parameters (through the shape)
					}
					else {
						const double k = aux_pars_[0];
						const double xi = aux_pars_[1];
						double s_log_yxi_pos = 0.0;
						double w_pos = 0.0;
						ParallelSum(num_data_, [&](data_size_t i, double& s_log_yxi_pos, double& w_pos) {
							const double yi = y_data[i];
							if (yi > 0.0) {
								const double w = has_weights_ ? weights_[i] : 1.0;
								s_log_yxi_pos += w * std::log(yi + xi);
								w_pos += w;
							}
						}, s_log_yxi_pos, w_pos);
						log_normalizing_constant_ = (k - 1.0) * s_log_yxi_pos - w_pos * std::lgamma(k);
					}
				}//end zero-censored shifted gamma variants
				else if (likelihood_type_ == "asymmetric_laplace") {
					log_normalizing_constant_ = SumOfWeights() * (std::log(quantile_) + std::log(1. - quantile_) - std::log(aux_pars_[0]));
				}
				else {
					NotSupportedForLikelihood(__func__);
				}
				normalizing_constant_has_been_calculated_ = true;
			}
		}//end CalculateLogNormalizingConstant

		inline double LogNormalizingConstantPoissonOneSample(const int y) const {
			if (y > 1) {
				double log_factorial = 0.;
				for (int k = 2; k <= y; ++k) {
					log_factorial += std::log(k);
				}
				return(-log_factorial);
			}
			else {
				return(0.);
			}
		}

		inline double LogNormalizingConstantGamma() {
			CHECK(aux_normalizing_constant_has_been_calculated_);
			if (TwoNumbersAreEqual<double>(aux_pars_[0], 1.)) {
				return(0.);
			}
			else {
				return((aux_pars_[0] - 1.) * aux_log_normalizing_constant_ +
					SumOfWeights() * (aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0])));
			}
		}

		inline double LogNormalizingConstantGammaOneSample(const double y) const {
			if (TwoNumbersAreEqual<double>(aux_pars_[0], 1.)) {
				return(0.);
			}
			else {
				return((aux_pars_[0] - 1.) * AuxQuantLogNormalizingConstantGammaOneSample(y) +
					aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0]));
			}
		}

		inline double LogNormalizingConstantNegBin(const int* y_data_int) {
			CHECK(aux_normalizing_constant_has_been_calculated_);
			const double aux_const = SumOverSamplesWeighted([&](data_size_t i) { return std::lgamma(y_data_int[i] + aux_pars_[0]); });
			double norm_const = aux_const + aux_log_normalizing_constant_ +
				SumOfWeights() * (aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0]));
			return(norm_const);
		}

		inline double LogNormalizingConstantNegBinOneSample(const int y) const {
			double norm_const = std::lgamma(y + aux_pars_[0]) + AuxQuantLogNormalizingConstantNegBinOneSample(y) +
				aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0]);
			return(norm_const);
		}

		inline double LogNormalizingConstantNegBin1(const int* y_data_int) {
			CHECK(aux_normalizing_constant_has_been_calculated_);
			const double log_1_min_p = std::log(aux_pars_[0] / (1.0 + aux_pars_[0]));// log(1‑p)
			const double aux_const = SumOverSamplesWeighted([&](data_size_t i) { return y_data_int[i] * log_1_min_p; });
			double norm_const = aux_const + aux_log_normalizing_constant_;
			return(norm_const);
		}

		inline double LogNormalizingConstantNegBin1OneSample(const int y) const {
			const double log_1_min_p = std::log(aux_pars_[0] / (1.0 + aux_pars_[0]));// log(1‑p)
			double norm_const = y * log_1_min_p + AuxQuantLogNormalizingConstantNegBin1OneSample(y);
			return(norm_const);
		}

		inline double LogLikTweedie(double y, double eta, bool incl_norm_const) const {
			const double phi = aux_pars_[0];
			const double p = GetTweediePower();
			double ll = EvaluateTweedieDevianceTerm(y, eta, std::log(phi), p, false).value;
			if (incl_norm_const) {
				// The marginal density of y (also for the joint variants, since this is used for new data without the number of events)
				thread_local TweedieSpecialFunctionCache cache;
				const auto res = EvaluateTweedieLogNormalizer(y, std::log(phi), p, 0., TweedieDerivativeOrder::kValue, false, 1000000, &cache);
				if (!res.converged) return std::numeric_limits<double>::quiet_NaN();
				ll += res.log_a;
			}
			return ll;
		}

		inline double FirstDerivLogLikTweedie(double y, double eta) const {
			const double p = GetTweediePower();
			return EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kScore, y, eta, std::log(aux_pars_[0]), p);
		}

		inline double InformationLogLikTweedie(double y, double eta) const {
			const double p = GetTweediePower();
			return EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kInformation, y, eta, std::log(aux_pars_[0]), p);
		}

		/*!
		* \brief Dispatch on 'likelihood_type_' and call 'visit' with a kernel that evaluates the log-likelihood of one sample
		*			(without the sample weight). This is the single place where the mapping from a likelihood to its log-likelihood
		*			formula is defined; it is shared by the calculation over all samples ('LogLikelihood') and by the single-sample
		*			version ('LogLikelihoodOneSample'). Only likelihoods with a single location parameter block whose log-likelihood
		*			is a plain function of (y, eta) are covered here; the remaining ones are handled by the callers
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param incl_norm_const If true, the normalizing constant is included in the log-likelihood of every sample
		* \param visit Callable that is invoked with the selected kernel (a callable that takes a sample index)
		* \return True if the current likelihood is covered here, false otherwise
		*/
		template <class Visitor>
		bool VisitLogLikKernel(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			bool incl_norm_const,
			Visitor visit) const {
			if (likelihood_type_ == "bernoulli_probit") visit([&](data_size_t i) { return LogLikBernoulliProbit(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "bernoulli_logit") visit([&](data_size_t i) { return LogLikBernoulliLogit<int>(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "poisson") visit([&](data_size_t i) { return LogLikPoisson(y_data_int[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "gamma") visit([&](data_size_t i) { return LogLikGamma(y_data[i], location_par[i], incl_norm_const); });
			else if (IsTweedieConstantDispersion()) visit([&](data_size_t i) { return LogLikTweedie(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "negative_binomial") visit([&](data_size_t i) { return LogLikNegBin(y_data_int[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "negative_binomial_1") visit([&](data_size_t i) { return LogLikNegBin1(y_data_int[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "zero_inflated_poisson") visit([&](data_size_t i) { return LogLikZeroInflatedPoisson(y_data_int[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "zero_inflated_negative_binomial" || likelihood_type_ == "zero_inflated_negative_binomial_1") visit([&](data_size_t i) { return LogLikZeroInflatedNegBinFamily(y_data_int[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "beta") visit([&](data_size_t i) { return LogLikBeta(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "t") visit([&](data_size_t i) { return LogLikT(y_data[i], location_par[i], incl_norm_const); });
			else if (IsGaussianLikelihood()) visit([&](data_size_t i) { return LogLikGaussian(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "lognormal") visit([&](data_size_t i) { return LogLikLogNormal(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "hurdle_gamma") visit([&](data_size_t i) { return LogLikGammaZeroInflated(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "hurdle_lognormal") visit([&](data_size_t i) { return LogLikLogNormalZeroInflated(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "zero_censored_power_transformed_normal") visit([&](data_size_t i) { return LogLikZeroCensPowNorm(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "zoctn") visit([&](data_size_t i) { return LogLikZeroOneCensTransfNorm(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "zero_one_censored_transformed_beta") visit([&](data_size_t i) { return LogLikZeroOneCensTransfBeta(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "zero_one_censored_shifted_gamma") visit([&](data_size_t i) { return LogLikZeroOneCensGamma(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "zero_censored_shifted_gamma") visit([&](data_size_t i) { return LogLikZeroCensGamma(y_data[i], location_par[i], incl_norm_const); });
			else if (likelihood_type_ == "asymmetric_laplace") visit([&](data_size_t i) { return LogLikAsymLaplace(y_data[i], location_par[i], incl_norm_const); });
			else return false;
			return true;
		}//end VisitLogLikKernel

		/*!
		* \brief Evaluate the log-likelihood conditional on the latent variable (=location_par)
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		*/
		double LogLikelihood(const double* y_data,
			const int* y_data_int,
			const double* location_par) {
			CalculateLogNormalizingConstant(y_data, y_data_int);
			double ll = 0.;
			if (IsEGPDLikelihood() || IsHurdleEGPD()) {
				const bool hurdle = IsHurdleEGPD();
				ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& ll) {
					const double w = has_weights_ ? weights_[i] : 1.;
					if (w == 0.) return;
					if (hurdle && y_data[i] <= 0.) return;// point mass log(p0) is in the normalizing constant
					const auto result = EvaluateEGPD(y_data[i], location_par[i]);
					ll += result.status == EGPDEvalStatus::kValid ? w * result.log_likelihood : -std::numeric_limits<double>::infinity();
				}, ll);
			}
			else if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "quasi_bernoulli_probit") {
				ll += SumOverSamplesWeighted([&](data_size_t i) { return LogLikBinomialProbit(y_data[i], location_par[i]); });
			}
			else if (likelihood_type_ == "binomial_logit" || likelihood_type_ == "quasi_bernoulli_logit") {
				ll += SumOverSamplesWeighted([&](data_size_t i) { return LogLikBernoulliLogit<double>(y_data[i], location_par[i]); });
			}
			else if (likelihood_type_ == "beta_binomial") {
				CHECK(has_weights_);
				ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& ll) {
					ll += LogLikBetaBinomial(y_data[i], location_par[i], weights_[i]);
				}, ll);
			}
			else if (IsGaussianHeteroscedastic()) {
				ll += SumOverSamplesWeighted([&](data_size_t i) { return LogLikGaussianHeteroscedastic(y_data[i], location_par[i], location_par[i + num_data_], false); });
			}
			else if (IsHurdleRegression()) {
				ll += SumOverSamplesWeighted([&](data_size_t i) { return LogLikHurdleRegression(y_data[i], location_par[i], location_par[i + num_data_]); });
			}
			else if (IsZeroInflatedCountRegression()) {
				ll += SumOverSamplesWeighted([&](data_size_t iz) { return LogLikZICountRegression(y_data_int[iz], location_par[iz], location_par[iz + num_data_]); });
			}
			else if (IsZeroCensPowNormHetero()) {
				ll += SumOverSamplesWeighted([&](data_size_t i) { return LogLikZeroCensPowNormHetero(y_data[i], location_par[i], location_par[i + num_data_], false); });
			}
			else if (IsGammaVaryingShape()) {
				const data_size_t off_s = ShapeBlockOffset();
				if (likelihood_type_ == "hurdle_regression_gamma_varying_shape") {
					// The structural-zero mixture terms log(pi_i) / log(q_i) depend on the zero-model block (block 1)
					ll += SumOverSamplesWeighted([&](data_size_t i) {
						return y_data[i] > 0. ? LogLikGammaVarShape(y_data[i], location_par[i], location_par[i + off_s]) - SoftplusStable(location_par[i + num_data_]) :
							-SoftplusStable(-location_par[i + num_data_]); });
				}
				else {
					ll += SumOverSamplesWeighted([&](data_size_t i) { return LogLikGammaVarShape(y_data[i], location_par[i], location_par[i + off_s]); });
				}
			}
			else if (IsZeroCensShiftedGammaVaryingShape()) {
				ll += SumOverSamplesWeighted([&](data_size_t i) { return LogLikZeroCensGamma_at(y_data[i], location_par[i], ZeroCensGammaVarShapeShape(location_par[i + num_data_]), aux_pars_[0], true); });
			}
			else if (IsTweedieVaryingDispersion()) {
				UpdateTweedieVaryingDispersionNormalizer(y_data, location_par);
				const double p = GetTweediePower();
				ll += SumOverSamplesWeighted([&](data_size_t i) { return EvaluateTweedieDevianceTerm(y_data[i], location_par[i], location_par[i + num_data_], p, false).value; });
				ll += tweedie_vd_sum_log_a_;
			}
			else if (!VisitLogLikKernel(y_data, y_data_int, location_par, false,
				[&](auto kernel) { ll += SumOverSamplesWeighted(kernel); })) {
				NotSupportedForLikelihood(__func__);
			}
			//Log::REInfo("ll = %g, log_normalizing_constant_ = %g", ll, log_normalizing_constant_);//for debugging
			ll += log_normalizing_constant_;
			return(ll);
		}//end LogLikelihood

		/*!
		* \brief Evaluate the log-likelihood conditional on the latent variable (=location_par) for one sample
		*			Note: this is only used for TestNegLogLikelihoodAdaptiveGHQuadrature
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		*/
		inline double LogLikelihoodOneSample(double y_data,
			int y_data_int,
			double location_par) const {
			if (NotImplementedForOneSample()) {
				FatalOneSampleNotImplemented(__func__);
				return(0.);
			}
			if (IsEGPDLikelihood()) {
				return EGPDLogDensityForTestLogLik(y_data, location_par);
			}
			if (IsHurdleEGPD()) {
				if (y_data <= 0.) return std::log(aux_pars_original_[num_aux_pars_ - 1]);// log(p0)
				return EGPDLogDensityForTestLogLik(y_data, location_par) + std::log1p(-aux_pars_original_[num_aux_pars_ - 1]);// + log(q)
			}
			double ll = -1e99;
			if (!VisitLogLikKernel(&y_data, &y_data_int, &location_par, true,
				[&](auto kernel) { ll = kernel(0); })) {
				NotSupportedForLikelihood(__func__);
			}
			return(ll);
		}//end LogLikelihoodOneSample

		inline double LogLikBernoulliProbit(int y, double location_par) const {
			if (y == 0) {
				return GPBoost::normalLogCDF(-location_par);//log(1-Phi(x)) = log(Phi(-x))
			}
			else {
				return GPBoost::normalLogCDF(location_par);
			}
		}

		inline double LogLikBinomialProbit(double y, double location_par) const {
			if (y == 0.0) return GPBoost::normalLogCDF(-location_par);//log(1-Phi(x)) = log(Phi(-x))
			if (y == 1.0) return GPBoost::normalLogCDF(location_par);
			return y * GPBoost::normalLogCDF(location_par) + (1.0 - y) * GPBoost::normalLogCDF(-location_par);
		}

		template <typename T>
		inline double LogLikBernoulliLogit(T y, double location_par) const {
			return static_cast<double>(y) * location_par - GPBoost::softplus(location_par);
			// Alternative version (less numerically stable for large location_par
			//return (y * location_par - std::log(1.0 + std::exp(location_par)));
		}

		inline double LogLikPoisson(int y, double location_par, bool incl_norm_const) const {
			double ll = y * location_par - std::exp(location_par);
			if (incl_norm_const) {
				return (ll + LogNormalizingConstantPoissonOneSample(y));
			}
			else {
				return (ll);
			}
		}

		// ---------------------------------------------------------------------------------------------------------
		// Zero-inflated Poisson (constant structural-zero probability p0 = aux_pars_original_[0], pi = p0, q = 1 - p0)
		//   P(Y=0) = pi + q*exp(-mu),  P(Y=y>0) = q * Poisson(y; mu),  mu = exp(location_par)
		// For a zero count define D = pi + q*f0, w = pi/D (posterior structural-zero prob), v = q*f0/D = 1 - w.
		// ---------------------------------------------------------------------------------------------------------
		/*! \brief For a zero count: returns log D and sets w = pi/D (posterior structural-zero probability). b0 = log f0 = -mu. */
		inline double ZIPoissonZeroLogMixture(double mu, double p0, double& w) const {
			const double log_pi = std::log(p0);
			const double log_q = std::log1p(-p0);
			const double b0 = -mu;// log Poisson(0; mu)
			const double log_D = LogAddExpStable(log_pi, log_q + b0);
			w = std::exp(log_pi - log_D);// pi / D in [0,1]
			if (w > 1.) w = 1.;
			if (w < 0.) w = 0.;
			return log_D;
		}

		inline double LogLikZeroInflatedPoisson(int y, double location_par, bool incl_norm_const) const {
			const double p0 = aux_pars_original_[0];
			if (y == 0) {
				const double mu = std::exp(location_par);
				double w;
				return ZIPoissonZeroLogMixture(mu, p0, w);// = log D (fully location-dependent)
			}
			double ll = y * location_par - std::exp(location_par);// Poisson kernel (location-dependent part)
			if (incl_norm_const) {
				ll += std::log1p(-p0) - std::lgamma((double)y + 1.);// log q - log(y!)
			}
			return ll;
		}

		inline double FirstDerivLogLikZeroInflatedPoisson(int y, double location_par) const {
			const double mu = std::exp(location_par);
			if (y > 0) return (double)y - mu;// s_y
			const double p0 = aux_pars_original_[0];
			double w;
			ZIPoissonZeroLogMixture(mu, p0, w);
			const double v = 1. - w;
			return -v * mu;// l_eta = v * s0, s0 = -mu
		}

		/*! \brief Observed information J_eta = -d^2 l / d eta^2 (can be negative for zero counts) */
		inline double SecondDerivNegLogLikZeroInflatedPoisson(int y, double location_par) const {
			const double mu = std::exp(location_par);
			if (y > 0) return mu;// J_eta = -t_y = mu
			const double p0 = aux_pars_original_[0];
			double w;
			ZIPoissonZeroLogMixture(mu, p0, w);
			const double v = 1. - w;
			// J_eta = -(v*t0 + v*w*s0^2) = v*mu - v*w*mu^2  (t0 = -mu, s0^2 = mu^2)
			return v * mu - v * w * mu * mu;
		}

		/*! \brief d J_eta / d eta = -d^3 l / d eta^3 */
		inline double DerivInformationLocParZeroInflatedPoisson(int y, double location_par) const {
			const double mu = std::exp(location_par);
			if (y > 0) return mu;
			const double p0 = aux_pars_original_[0];
			double w;
			ZIPoissonZeroLogMixture(mu, p0, w);
			const double v = 1. - w;
			// dJ/deta = -(v*u0 + 3*v*w*s0*t0 + v*w*(w-v)*s0^3),  s0=t0=u0=-mu
			//         = v*mu - 3*v*w*mu^2 + v*w*(w-v)*mu^3
			return v * mu - 3. * v * w * mu * mu + v * w * (w - v) * mu * mu * mu;
		}

		// ---------------------------------------------------------------------------------------------------------
		// Zero-inflated negative binomial (NB2 and NB1), constant structural-zero probability.
		//   aux_pars_[0] = base shape (NB2 kappa) / dispersion (NB1 phi) (optimized on log-scale),
		//   aux_pars_[1] = transformed structural-zero odds A = p0/(1-p0)  (optimized on log(A) = logit(p0)).
		// At a zero count the base zero-mass f0 depends on both eta and the base aux parameter, so eta, rho and the
		// shape/dispersion all couple. All base zero-mass quantities are evaluated on the optimizer (log) scale for
		// the auxiliary parameter (g0,h0,k0). See plan Sections 5 and 8.
		// ---------------------------------------------------------------------------------------------------------
		struct ZICountZeroMass {
			double b0 = 0.;// log f0
			double s0 = 0., t0 = 0., u0 = 0.;// d/deta, d^2/deta^2, d^3/deta^3 of b0
			double g0 = 0., h0 = 0., k0 = 0.;// d/da, d^2/(deta da), d^3/(deta^2 da) of b0, a = log(aux_pars_[0])
		};

		/*! \brief NB2 zero-mass quantities at y=0, a = log(kappa) */
		inline void FillZeroMassNegBin(double mu, double kappa, ZICountZeroMass& z) const {
			const double kpm = kappa + mu;
			const double L = std::log1p(mu / kappa);
			z.b0 = -kappa * L;
			z.s0 = -kappa * mu / kpm;
			z.t0 = -kappa * kappa * mu / (kpm * kpm);
			z.u0 = -kappa * kappa * mu * (kappa - mu) / (kpm * kpm * kpm);
			z.g0 = kappa * (-L + mu / kpm);
			z.h0 = -kappa * mu * mu / (kpm * kpm);
			z.k0 = -2. * kappa * kappa * mu * mu / (kpm * kpm * kpm);
		}

		/*! \brief NB1 zero-mass quantities at y=0, a = log(phi). s0=t0=u0=b0 and h0=k0=g0. */
		inline void FillZeroMassNegBin1(double mu, double phi, ZICountZeroMass& z) const {
			const double L = std::log1p(phi);
			const double base = -mu * L / phi;
			z.b0 = base; z.s0 = base; z.t0 = base; z.u0 = base;
			const double g = (mu / phi) * (L - phi / (1. + phi));
			z.g0 = g; z.h0 = g; z.k0 = g;
		}

		/*! \brief For a zero count: log D = log(pi + q*f0); sets w = pi/D (posterior structural-zero prob) and v = 1 - w. */
		inline double ZICountZeroLogMixture(double p0, double b0, double& w, double& v) const {
			const double log_pi = std::log(p0);
			const double log_q = std::log1p(-p0);
			const double log_D = LogAddExpStable(log_pi, log_q + b0);
			w = std::exp(log_pi - log_D);
			if (w > 1.) w = 1.;
			if (w < 0.) w = 0.;
			v = 1. - w;
			return log_D;
		}
		// Generic zero-count derivative building blocks (given zero-mass z and mixture weights w,v):
		inline double ZICountZero_dEta(const ZICountZeroMass& z, double v) const { return v * z.s0; }// l_eta
		inline double ZICountZero_Jeta(const ZICountZeroMass& z, double w, double v) const { return -(v * z.t0 + v * w * z.s0 * z.s0); }// J_eta = -l_etaeta
		inline double ZICountZero_dJetadEta(const ZICountZeroMass& z, double w, double v) const {
			return -(v * z.u0 + 3. * v * w * z.s0 * z.t0 + v * w * (w - v) * z.s0 * z.s0 * z.s0);
		}
		inline double ZICountZero_lEtaRho(const ZICountZeroMass& z, double w, double v) const { return -v * w * z.s0; }
		inline double ZICountZero_dJetadRho(const ZICountZeroMass& z, double w, double v) const { return v * w * (z.t0 + (w - v) * z.s0 * z.s0); }
		inline double ZICountZero_lEtaShape(const ZICountZeroMass& z, double w, double v) const { return v * z.h0 + v * w * z.s0 * z.g0; }
		inline double ZICountZero_dJetadShape(const ZICountZeroMass& z, double w, double v) const {
			return -(v * z.k0 + v * w * z.g0 * z.t0 + v * w * (w - v) * z.g0 * z.s0 * z.s0 + 2. * v * w * z.s0 * z.h0);
		}

		inline void FillZeroMassZICount(double mu, ZICountZeroMass& z) const {
			if (likelihood_type_ == "zero_inflated_negative_binomial") FillZeroMassNegBin(mu, aux_pars_[0], z);
			else FillZeroMassNegBin1(mu, aux_pars_[0], z);// zero_inflated_negative_binomial_1
		}

		// -------- Fisher (expected) information wrt eta for the fisher_laplace approximation of count likelihoods. --------
		// The expected information E[(d log L / d eta)^2] does not depend on the realized y, so (unlike the observed Hessian,
		// which is negative at some zero counts) it is guaranteed nonnegative. This makes W >= 0, which stabilizes mode finding
		// and enables the iterative matrix-inversion methods (Vecchia, crossed grouped REs).
		/*! \brief Base kind of a zero-inflated count likelihood: 0 = Poisson, 1 = NB1, 2 = NB2. */
		inline int ZICountBaseKind() const {
			const string_t b = IsZeroInflatedCountRegression() ? ZICountRegressionBaseType() : likelihood_type_;
			if (b == "zero_inflated_negative_binomial") return 2;
			if (b == "zero_inflated_negative_binomial_1") return 1;
			return 0;
		}
		/*! \brief Constant structural-zero probability pi = p0 (untransformed) for a constant zero-inflated count. */
		inline double ZICountConstantP0() const {
			return aux_pars_original_[(likelihood_type_ == "zero_inflated_poisson") ? 0 : 1];
		}
		/*! \brief Fill the base zero-mass quantities for a given base kind (0 = Poisson, 1 = NB1, 2 = NB2). */
		inline void FillZeroMassZICountKind(double mu, ZICountZeroMass& z, int kind) const {
			if (kind == 2) FillZeroMassNegBin(mu, aux_pars_[0], z);
			else if (kind == 1) FillZeroMassNegBin1(mu, aux_pars_[0], z);
			else { z.b0 = -mu; z.s0 = -mu; z.t0 = -mu; z.u0 = -mu; z.g0 = 0.; z.h0 = 0.; z.k0 = 0.; }// Poisson
		}
		/*! \brief Base-count Fisher information wrt eta (mu = exp(eta)). Exact for Poisson (mu) and NB2 (mu*kappa/(kappa+mu)).
		* NB1 has NO closed-form exact Fisher information wrt eta (it is r^2*Var(digamma(Y+r)) with r = mu/phi, an infinite sum
		* over the NB1 pmf), so the GLM/quasi expected information mu^2/Var(Y) = mu/(1+phi) is used instead -- a QUASI-Fisher
		* information. kind: 0 = Poisson, 1 = NB1, 2 = NB2. */
		inline double ZICountBaseFisherInfoEta(double mu, int kind) const {
			if (kind == 2) return mu * aux_pars_[0] / (aux_pars_[0] + mu);// NB2, exact (kappa = aux_pars_[0])
			if (kind == 1) return mu / (1. + aux_pars_[0]);// NB1, quasi-Fisher (phi = aux_pars_[0])
			return mu;// Poisson, exact
		}
		/*! \brief Fisher (expected) information of a zero-inflated count wrt eta:
		*   E[(d log L / d eta)^2] = D * v^2 * s0^2 + (1 - pi) * (I_base - f0 * s0^2)  >= 0,  D = pi + (1-pi) f0, v = (1-pi) f0 / D.
		* Exact for Poisson/NB2; quasi (via the NB1 base) for NB1. */
		inline double ZICountFisherInfoEta(double mu, double pi, const ZICountZeroMass& z, int kind) const {
			const double q = 1. - pi;
			const double f0 = std::exp(z.b0);
			const double D = pi + q * f0;
			const double v = q * f0 / D;
			const double fisher = D * v * v * z.s0 * z.s0 + q * (ZICountBaseFisherInfoEta(mu, kind) - f0 * z.s0 * z.s0);
			return fisher > 0. ? fisher : 0.;// provably >= 0 for Poisson/NB2; guard tiny negatives from the NB1 quasi-Fisher
		}
		/*! \brief Fisher information wrt eta with the base aux parameter (kappa/phi) and pi given explicitly, for numerical
		* derivatives wrt the auxiliary parameters (dFisher/d log(shape) and dFisher/d rho). */
		inline double ZICountFisherInfoEtaExplicit(double mu, double pi, int kind, double base_aux) const {
			ZICountZeroMass z;
			if (kind == 2) FillZeroMassNegBin(mu, base_aux, z);
			else if (kind == 1) FillZeroMassNegBin1(mu, base_aux, z);
			else { z.b0 = -mu; z.s0 = -mu; }
			const double q = 1. - pi, f0 = std::exp(z.b0), D = pi + q * f0, v = q * f0 / D;
			const double I_base = (kind == 2) ? (mu * base_aux / (base_aux + mu)) : (kind == 1 ? mu / (1. + base_aux) : mu);
			const double fisher = D * v * v * z.s0 * z.s0 + q * (I_base - f0 * z.s0 * z.s0);
			return fisher > 0. ? fisher : 0.;
		}
		/*! \brief Set the information/approximation flags of NB1 and zero-inflated count likelihoods from approximation_type_ and use_fisher_for_mode_finding_.
		* fisher_laplace: nonnegative Fisher information for mode finding AND determinant. laplace: observed Hessian for the determinant
		* (can be negative); if use_fisher_for_mode_finding_ is set (the NB1/ZINB1 default), the positive (quasi-)Fisher is used for
		* mode finding only ('combined'). */
		void SetCountApproximationTypeFlags() {
			if (approximation_type_ == "fisher_laplace") {
				information_ll_can_be_negative_ = false;// Fisher (expected) information is nonnegative
				grad_information_wrt_mode_non_zero_ = true;// Fisher depends on mu
				// The Fisher information's derivative wrt the mode can vanish at isolated eta values (local extrema of the
				// information as a function of eta), see 'DerivInformationForStochTrace'
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
				information_changes_during_mode_finding_ = true;
				information_changes_after_mode_finding_ = false;
				use_fisher_for_mode_finding_ = true;
			} else if (approximation_type_ == "laplace") {
				information_ll_can_be_negative_ = true;// observed Hessian can be negative for NB1 and for zero-inflated counts
				grad_information_wrt_mode_non_zero_ = true;
				grad_information_wrt_mode_can_be_zero_for_some_points_ = true;
				information_changes_during_mode_finding_ = true;
				information_ll_can_be_exact_zero_ = true;
				if (use_fisher_for_mode_finding_) information_changes_after_mode_finding_ = true;// (quasi-)Fisher mode finding + Hessian determinant
			} else {
				Log::REFatal("'approximation_type' = '%s' is not supported for likelihood = '%s' ", approximation_type_.c_str(), likelihood_type_.c_str());
			}
		}

		inline double LogLikZeroInflatedNegBinFamily(int y, double location_par, bool incl_norm_const) const {
			const bool nb2 = (likelihood_type_ == "zero_inflated_negative_binomial");
			const double p0 = aux_pars_original_[1];
			if (y == 0) {
				const double mu = std::exp(location_par);
				ZICountZeroMass z; FillZeroMassZICount(mu, z);
				double w, v;
				return ZICountZeroLogMixture(p0, z.b0, w, v);// = log D (location- and shape-dependent)
			}
			double ll = nb2 ? LogLikNegBin(y, location_par, false) : LogLikNegBin1(y, location_par, false);
			if (incl_norm_const) {
				ll += std::log1p(-p0) + (nb2 ? LogNormalizingConstantNegBinOneSample(y) : LogNormalizingConstantNegBin1OneSample(y));
			}
			return ll;
		}

		inline double FirstDerivLogLikZeroInflatedNegBinFamily(int y, double location_par) const {
			const bool nb2 = (likelihood_type_ == "zero_inflated_negative_binomial");
			if (y > 0) return nb2 ? FirstDerivLogLikNegBin(y, location_par) : FirstDerivLogLikNegBin1(y, location_par);
			const double mu = std::exp(location_par);
			ZICountZeroMass z; FillZeroMassZICount(mu, z);
			double w, v; ZICountZeroLogMixture(aux_pars_original_[1], z.b0, w, v);
			return ZICountZero_dEta(z, v);
		}

		inline double SecondDerivNegLogLikZeroInflatedNegBinFamily(int y, double location_par) const {
			const bool nb2 = (likelihood_type_ == "zero_inflated_negative_binomial");
			if (y > 0) return nb2 ? SecondDerivNegLogLikNegBin(y, location_par) : SecondDerivNegLogLikNegBin1(y, location_par);
			const double mu = std::exp(location_par);
			ZICountZeroMass z; FillZeroMassZICount(mu, z);
			double w, v; ZICountZeroLogMixture(aux_pars_original_[1], z.b0, w, v);
			return ZICountZero_Jeta(z, w, v);
		}

		inline double DerivInformationLocParZeroInflatedNegBinFamily(int y, double location_par) const {
			const bool nb2 = (likelihood_type_ == "zero_inflated_negative_binomial");
			if (y > 0) {
				const double mu = std::exp(location_par);
				if (nb2) {
					const double mu_plus_r = mu + aux_pars_[0];
					return -(y + aux_pars_[0]) * mu * aux_pars_[0] * (mu - aux_pars_[0]) / (mu_plus_r * mu_plus_r * mu_plus_r);
				}
				const double r = mu / aux_pars_[0];
				const double dig_diff = GPBoost::digamma(y + r) - GPBoost::digamma(r);
				const double tri_diff = GPBoost::trigamma(y + r) - GPBoost::trigamma(r);
				const double tet_diff = GPBoost::tetragamma(y + r) - GPBoost::tetragamma(r);
				const double C = dig_diff - std::log1p(aux_pars_[0]);
				return -3.0 * r * r * tri_diff - r * r * r * tet_diff - r * C;
			}
			const double mu = std::exp(location_par);
			ZICountZeroMass z; FillZeroMassZICount(mu, z);
			double w, v; ZICountZeroLogMixture(aux_pars_original_[1], z.b0, w, v);
			return ZICountZero_dJetadEta(z, w, v);
		}

		/*! \brief Base NB2/NB1 negative-log-likelihood gradient wrt log(shape/dispersion) for a single positive count. */
		inline double NegLLGradShapeNegBinFamilyPos(int y, double location_par) const {
			const double mu = std::exp(location_par);
			if (likelihood_type_ == "zero_inflated_negative_binomial") {
				const double mu_plus_r = mu + aux_pars_[0];
				const double y_plus_r = y + aux_pars_[0];
				return aux_pars_[0] * (-GPBoost::digamma(y_plus_r) + std::log(mu_plus_r) + y_plus_r / mu_plus_r)
					+ aux_pars_[0] * (GPBoost::digamma(aux_pars_[0]) - std::log(aux_pars_[0]) - 1.);
			}
			const double r = mu / aux_pars_[0];
			const double C = GPBoost::digamma(y + r) - GPBoost::digamma(r) - std::log1p(aux_pars_[0]);
			return r * C + (mu - y) / (1.0 + aux_pars_[0]);
		}

		// ---------------------------------------------------------------------------------------------------------
		// Hurdle lognormal (constant structural-zero probability p0 = aux_pars_original_[1]).
		//   P(Y=0) = p0,  f(y | y>0) = LogNormal(y; location_par, sigma2).  The zero part fully decouples from eta:
		//   all eta-derivatives vanish at y=0, and l_{eta,rho} = 0 everywhere (same structure as hurdle_gamma).
		// ---------------------------------------------------------------------------------------------------------
		inline double LogLikLogNormalZeroInflated(double y, double location_par, bool incl_norm_const) const {
			if (y > 0.) {
				double ll = LogLikLogNormal(y, location_par, false);
				if (incl_norm_const) ll += std::log1p(-aux_pars_original_[1]) - std::log(y) - M_LOGSQRT2PI - 0.5 * std::log(aux_pars_[0]);
				return ll;
			}
			if (incl_norm_const) return std::log(aux_pars_original_[1]);// log p0
			return 0.;
		}

		inline double FirstDerivLogLikLogNormalZeroInflated(double y, double location_par) const {
			if (y <= 0.) return 0.;
			return FirstDerivLogLikLogNormal(y, location_par);
		}

		inline double SecondDerivNegLogLikLogNormalZeroInflated(double y) const {
			if (y <= 0.) return 0.;
			return 1. / aux_pars_[0];// constant Fisher information for positive observations
		}

		/*! \brief Stable softplus log(1 + exp(x)). */
		static inline double SoftplusStable(double x) { return (x > 0. ? x : 0.) + std::log1p(std::exp(-std::fabs(x))); }

		// ---------------------------------------------------------------------------------------------------------
		// Hurdle regression (fixed-effects structural-zero model) two-block helpers.
		//   Block 0 (eta = location_par): the positive base likelihood, evaluated on y > 0 (random effects live here).
		//   Block 1 (zeta = location_par2): a logistic model for the structural zero, pi = logit^{-1}(zeta), on d = 1{y=0}.
		//   The two blocks decouple: l_{eta,zeta} = 0 and dJ_eta/dzeta = 0.
		// ---------------------------------------------------------------------------------------------------------
		inline double HurdleRegressionBaseLogLikLocDep(double y, double loc_eta) const {
			// location-dependent part of the positive base log-likelihood (the aux-dependent normalizer is in log_normalizing_constant_ for
			// gamma/lognormal; for EGPD, EvaluateEGPD already returns the complete density and log_normalizing_constant_ is 0)
			const string_t base = HurdleRegressionBaseType();
			if (base == "hurdle_gamma") return LogLikGammaZeroInflated(y, loc_eta, false);
			if (base == "hurdle_lognormal") return LogLikLogNormalZeroInflated(y, loc_eta, false);
			const auto r = EvaluateEGPD(y, loc_eta);
			return r.status == EGPDEvalStatus::kValid ? r.log_likelihood : -std::numeric_limits<double>::infinity();
		}
		inline double HurdleRegression_dEta(double y, double loc_eta) const {// l_eta (0 at y=0)
			if (y <= 0.) return 0.;
			const string_t base = HurdleRegressionBaseType();
			if (base == "hurdle_gamma") return FirstDerivLogLikGammaZeroInflated(y, loc_eta);
			if (base == "hurdle_lognormal") return FirstDerivLogLikLogNormalZeroInflated(y, loc_eta);
			const auto r = EvaluateEGPD(y, loc_eta);
			return r.status == EGPDEvalStatus::kValid ? r.d_eta : std::numeric_limits<double>::quiet_NaN();
		}
		inline double HurdleRegression_Jeta(double y, double loc_eta) const {// J_eta = -l_etaeta (0 at y=0)
			if (y <= 0.) return 0.;
			const string_t base = HurdleRegressionBaseType();
			if (base == "hurdle_gamma") return SecondDerivNegLogLikGammaZeroInflated(y, loc_eta);
			if (base == "hurdle_lognormal") return SecondDerivNegLogLikLogNormalZeroInflated(y);
			const auto r = EvaluateEGPD(y, loc_eta);
			return r.status == EGPDEvalStatus::kValid ? -r.d2_eta : std::numeric_limits<double>::quiet_NaN();
		}
		inline double HurdleRegression_dJetadEta(double y, double loc_eta) const {// dJ_eta/deta = -l_etaetaeta (0 at y=0)
			if (y <= 0.) return 0.;
			const string_t base = HurdleRegressionBaseType();
			if (base == "hurdle_gamma") return -aux_pars_[0] * y * std::exp(-loc_eta);
			if (base == "hurdle_lognormal") return 0.;
			const auto r = EvaluateEGPD(y, loc_eta);
			return r.status == EGPDEvalStatus::kValid ? -r.d3_eta : std::numeric_limits<double>::quiet_NaN();
		}
		inline double HurdleRegression_dZeta(double y, double loc_zeta) const { return (y <= 0. ? 1. : 0.) - GPBoost::sigmoid_stable(loc_zeta); }// l_zeta = d - pi
		inline double HurdleRegression_Jzeta(double loc_zeta) const { const double p = GPBoost::sigmoid_stable(loc_zeta); return p * (1. - p); }// -l_zetazeta = pi*q
		inline double LogLikHurdleRegression(double y, double loc_eta, double loc_zeta) const {
			if (y <= 0.) return -SoftplusStable(-loc_zeta);// log(pi)
			return HurdleRegressionBaseLogLikLocDep(y, loc_eta) - SoftplusStable(loc_zeta);// base location-dependent part + log(q)
		}

		// ---------------------------------------------------------------------------------------------------------
		// Zero-inflated COUNT regression (coupled two-block) helpers. Block 0 (eta) = count response predictor (with RE);
		// block 1 (zeta) = structural-zero logit, pi_i = logit^{-1}(zeta_i). At a zero count eta and zeta couple.
		// ---------------------------------------------------------------------------------------------------------
		inline void FillZeroMassCountRegression(double mu, ZICountZeroMass& z) const {
			const string_t base = ZICountRegressionBaseType();
			if (base == "zero_inflated_negative_binomial") FillZeroMassNegBin(mu, aux_pars_[0], z);
			else if (base == "zero_inflated_negative_binomial_1") FillZeroMassNegBin1(mu, aux_pars_[0], z);
			else { z.b0 = -mu; z.s0 = -mu; z.t0 = -mu; z.u0 = -mu; z.g0 = 0.; z.h0 = 0.; z.k0 = 0.; }// Poisson
		}
		inline double CountRegBaseDEta(int y, double loc_eta) const {// base count s_y (y>0)
			const string_t base = ZICountRegressionBaseType();
			if (base == "zero_inflated_negative_binomial") return FirstDerivLogLikNegBin(y, loc_eta);
			if (base == "zero_inflated_negative_binomial_1") return FirstDerivLogLikNegBin1(y, loc_eta);
			return FirstDerivLogLikPoisson(y, loc_eta);
		}
		inline double CountRegBaseJeta(int y, double loc_eta) const {// base count -t_y (y>0)
			const string_t base = ZICountRegressionBaseType();
			if (base == "zero_inflated_negative_binomial") return SecondDerivNegLogLikNegBin(y, loc_eta);
			if (base == "zero_inflated_negative_binomial_1") return SecondDerivNegLogLikNegBin1(y, loc_eta);
			return SecondDerivNegLogLikPoisson(loc_eta);
		}
		inline double CountRegBaseDJetadEta(int y, double loc_eta) const {// base count dJ_eta/deta (y>0)
			const string_t base = ZICountRegressionBaseType();
			const double mu = std::exp(loc_eta);
			if (base == "zero_inflated_negative_binomial") { const double mpr = mu + aux_pars_[0]; return -(y + aux_pars_[0]) * mu * aux_pars_[0] * (mu - aux_pars_[0]) / (mpr * mpr * mpr); }
			if (base == "zero_inflated_negative_binomial_1") { const double r = mu / aux_pars_[0]; const double dd = GPBoost::digamma(y + r) - GPBoost::digamma(r); const double td = GPBoost::trigamma(y + r) - GPBoost::trigamma(r); const double tt = GPBoost::tetragamma(y + r) - GPBoost::tetragamma(r); const double C = dd - std::log1p(aux_pars_[0]); return -3. * r * r * td - r * r * r * tt - r * C; }
			return mu;// Poisson
		}
		inline double CountRegBaseLogLikLocDep(int y, double loc_eta) const {// location-dependent base count log-lik (y>0)
			const string_t base = ZICountRegressionBaseType();
			if (base == "zero_inflated_negative_binomial") return LogLikNegBin(y, loc_eta, false);
			if (base == "zero_inflated_negative_binomial_1") return LogLikNegBin1(y, loc_eta, false);
			return y * loc_eta - std::exp(loc_eta);// Poisson
		}
		/*! \brief All two-block derivative quantities of a zero-inflated count regression likelihood at one observation. */
		struct ZICountRegQuant { double dEta = 0., Jeta = 0., dJetadEta = 0., dZeta = 0., Jzeta = 0., lEtaZeta = 0., dJetadZeta = 0., v = 0.; };
		inline void ZICountRegressionQuantities(int y, double loc_eta, double loc_zeta, ZICountRegQuant& o) const {
			const double pi = GPBoost::sigmoid_stable(loc_zeta);
			const double q = 1. - pi;
			if (y > 0) {
				o.dEta = CountRegBaseDEta(y, loc_eta);
				o.Jeta = CountRegBaseJeta(y, loc_eta);
				o.dJetadEta = CountRegBaseDJetadEta(y, loc_eta);
				o.dZeta = -pi;// tau - pi, tau = 0
				o.Jzeta = pi * q;
				o.lEtaZeta = 0.; o.dJetadZeta = 0.; o.v = 1.;
				return;
			}
			const double mu = std::exp(loc_eta);
			ZICountZeroMass z; FillZeroMassCountRegression(mu, z);
			const double log_pi = std::log(pi), log_q = std::log1p(-pi);
			const double log_D = LogAddExpStable(log_pi, log_q + z.b0);
			double w = std::exp(log_pi - log_D); if (w > 1.) w = 1.; if (w < 0.) w = 0.;
			const double v = 1. - w;
			o.v = v;
			o.dEta = v * z.s0;
			o.Jeta = -(v * z.t0 + v * w * z.s0 * z.s0);
			o.dJetadEta = -(v * z.u0 + 3. * v * w * z.s0 * z.t0 + v * w * (w - v) * z.s0 * z.s0 * z.s0);
			o.dZeta = w - pi;// tau - pi, tau = w
			o.Jzeta = pi * q - w * v;
			o.lEtaZeta = -v * w * z.s0;
			o.dJetadZeta = v * w * (z.t0 + (w - v) * z.s0 * z.s0);
		}
		/*! \brief Derivative of the eta-block information W wrt zeta at one zero-inflated count regression observation, for the
		* zeta-block log-determinant gradient term: the observed dJ_eta/dzeta for the Laplace approximation, or d Fisher_eta / d zeta
		* (numerical central difference; Fisher_eta depends on zeta through pi = sigmoid(zeta)) for the fisher_laplace approximation. */
		inline double RegressionZeroModel_dInfodZeta(double loc_eta, double loc_zeta, const ZICountRegQuant& o) const {
			if (approximation_type_ != "fisher_laplace") return o.dJetadZeta;
			const int kind = ZICountBaseKind();
			const double mu = std::exp(loc_eta), h = 1e-5;
			ZICountZeroMass z; FillZeroMassZICountKind(mu, z, kind);
			return (ZICountFisherInfoEta(mu, GPBoost::sigmoid_stable(loc_zeta + h), z, kind)
				- ZICountFisherInfoEta(mu, GPBoost::sigmoid_stable(loc_zeta - h), z, kind)) / (2. * h);
		}
		inline double LogLikZICountRegression(int y, double loc_eta, double loc_zeta) const {
			if (y <= 0.) {// log(pi + q*f0) = log D
				const double mu = std::exp(loc_eta);
				ZICountZeroMass z; FillZeroMassCountRegression(mu, z);
				return LogAddExpStable(-SoftplusStable(-loc_zeta), -SoftplusStable(loc_zeta) + z.b0);// log(pi) , log(q)+b0
			}
			return CountRegBaseLogLikLocDep(y, loc_eta) - SoftplusStable(loc_zeta);// base location-dependent part + log(q)
		}
		/*! \brief Structural-zero-block score l_zeta = tau - pi for a regression zero model (hurdle or count). */
		inline double RegressionZeroModel_dZeta(const double* y_data, const int* y_data_int, data_size_t iz, double loc_eta, double loc_zeta) const {
			if (IsHurdleRegression()) return HurdleRegression_dZeta(y_data[iz], loc_zeta);
			ZICountRegQuant o; ZICountRegressionQuantities(y_data_int[iz], loc_eta, loc_zeta, o);
			return o.dZeta;
		}
		// NOTE: the former 'RegressionZeroModel_dZetaDense' was removed here: all of its callers now go through
		// 'CalcExtraFEBlocksFixedEffectGrad', which dispatches on the likelihood once instead of calling
		// 'IsHurdleRegression()' (a chain of string comparisons) once per observation

		inline double LogLikGamma(double y, double location_par, bool incl_norm_const) const {
			double ll = -aux_pars_[0] * (location_par + y * std::exp(-location_par));
			if (incl_norm_const) {
				return (ll + LogNormalizingConstantGammaOneSample(y));
			}
			else {
				return (ll);
			}
		}

		inline double LogLikNegBin(int y, double location_par, bool incl_norm_const) const {
			double ll = y * location_par - (y + aux_pars_[0]) * std::log(std::exp(location_par) + aux_pars_[0]);
			if (incl_norm_const) {
				return (ll + LogNormalizingConstantNegBinOneSample(y));
			}
			else {
				return (ll);
			}
		}

		inline double LogLikNegBin1(int y, double location_par, bool incl_norm_const) const {
			const double r = std::exp(location_par) / aux_pars_[0];
			double ll = std::lgamma(y + r) - std::lgamma(r) - r * std::log1p(aux_pars_[0]);
			if (incl_norm_const) {
				return (ll + LogNormalizingConstantNegBin1OneSample(y));
			}
			else {
				return (ll);
			}
		}

		inline double LogLikBeta(double y, double location_par, bool incl_norm_const) const {
			const double mu = GPBoost::sigmoid_stable_clamped(location_par);
			double ll = -std::lgamma(mu * aux_pars_[0]) - std::lgamma((1. - mu) * aux_pars_[0])
				+ (mu * aux_pars_[0] - 1.) * std::log(y) + ((1. - mu) * aux_pars_[0] - 1.) * std::log1p(-y);
			if (incl_norm_const) {
				return (ll + std::lgamma(aux_pars_[0]));
			}
			else {
				return (ll);
			}
		}

		inline double LogLikT(double y, double location_par, bool incl_norm_const) const {
			double ll = -(aux_pars_[1] + 1.) / 2. * std::log(1. + (y - location_par) * (y - location_par) / (aux_pars_[1] * aux_pars_[0] * aux_pars_[0]));
			if (incl_norm_const) {
				return (ll - std::log(aux_pars_[0]) +
					std::lgamma((aux_pars_[1] + 1.) / 2.) - 0.5 * std::log(aux_pars_[1]) -
					0.5 * std::lgamma(aux_pars_[1] / 2.) - 0.5 * std::log(M_PI));
			}
			else {
				return (ll);
			}
		}

		inline double LogLikGaussian(double y, double location_par, bool incl_norm_const) const {
			double resid = y - location_par;
			double ll = -resid * resid / 2. / aux_pars_[0];
			if (incl_norm_const) {
				return (ll - M_LOGSQRT2PI - 0.5 * std::log(aux_pars_[0]));
			}
			else {
				return (ll);
			}
		}

		inline double LogLikGaussianHeteroscedastic(double y, double location_par,
			double location_par2, bool incl_norm_const) const {
			double resid = y - location_par;
			double ll = -resid * resid * std::exp(-location_par2) / 2. - location_par2 / 2.;
			if (incl_norm_const) {
				return (ll - M_LOGSQRT2PI);
			}
			else {
				return (ll);
			}
		}

		inline double LogLikLogNormal(double y, double location_par, bool incl_norm_const) const {
			const double s2 = aux_pars_[0];
			const double z = std::log(y) - (location_par - 0.5 * s2);//meanlog = location_par - 0.5 * s2
			double ll = -0.5 * z * z / s2;
			if (incl_norm_const) {
				ll += -std::log(y) - M_LOGSQRT2PI - 0.5 * std::log(s2);
			}
			return ll;
		}

		inline double LogLikBetaBinomial(double y_ratio, double location_par, double w) {
			if (w <= 0.0) return 0.0; // degenerate: no info
			const double mu = GPBoost::sigmoid_stable_clamped(location_par);
			const double phi_raw = aux_pars_[0];
			const double phi = (phi_raw > 0.0 && std::isfinite(phi_raw)) ? phi_raw : 1e-16;
			const double a = mu * phi;
			const double b = (1.0 - mu) * phi;
			const double k = y_ratio * w;
			double ll = std::lgamma(k + a) + std::lgamma(w - k + b) - std::lgamma(w + phi)
				- (std::lgamma(a) + std::lgamma(b) - std::lgamma(phi));
			return ll;
		}

		inline double LogLikGammaZeroInflated(double y, double location_par, bool incl_norm_const) const {
			double ll = 0.0;
			if (y > 0.0) {
				ll = -aux_pars_[0] * (location_par + y * std::exp(-location_par));
				if (incl_norm_const) {
					//note: 'aux_pars_original_[1]' (= p0) must only be accessed if the normalizing constant is needed.
					//	This function is also called for 'hurdle_regression_gamma' (via 'HurdleRegressionBaseLogLikLocDep',
					//	always with incl_norm_const = false), where the structural zero is modeled by a second fixed-effects
					//	block instead of by p0, i.e. where 'aux_pars_' only contains the shape parameter and index 1 does not exist
					const double q = 1. - aux_pars_original_[1];// = 1 - p0
					ll += std::log(q) + aux_pars_[0] * std::log(aux_pars_[0]) - std::lgamma(aux_pars_[0]) + (aux_pars_[0] - 1.0) * std::log(y);
				}
			}
			else { // y == 0
				if (incl_norm_const) {
					const double p0 = aux_pars_original_[1];
					ll += std::log(p0);
				}
			}
			return ll;
		}

		// ---------------------------------------------------------------------------------------------------------
		// Varying-shape gamma: mu_i = exp(eta_i) (block 0, fixed + random effects) and k_i = exp(zeta_i) (last block,
		//   fixed effects only), i.e. zeta = log(shape). For y > 0 the log-density is
		//     l = k*zeta - k*eta - lgamma(k) + (k - 1) * log(y) - k * y * exp(-eta),
		//   and for y = 0 (hurdle variants) it is 0 here, the point mass being handled by the caller. Derivatives:
		//     l_eta = k * (y * exp(-eta) - 1),                J_eta = -l_etaeta = k * y * exp(-eta),
		//     dJ_eta/deta = -k * y * exp(-eta),               l_zeta = k * (zeta + 1 - eta - digamma(k) + log(y) - y * exp(-eta)),
		//     l_eta_zeta = k * (y * exp(-eta) - 1) = l_eta,   dJ_eta/dzeta = k * y * exp(-eta) = J_eta
		//   (all zeta derivatives are the log-scale "shape" auxiliary parameter derivatives of the constant-shape variant)
		// ---------------------------------------------------------------------------------------------------------
		/*! \brief Log-likelihood of one POSITIVE observation of a varying-shape gamma likelihood (the complete log-density;
		*		there is no location-independent part, so nothing of it goes into 'log_normalizing_constant_') */
		inline double LogLikGammaVarShape(double y, double loc_eta, double loc_zeta) const {
			if (y <= 0.) return 0.;// point mass at zero, handled by the caller
			const double k = std::exp(loc_zeta);
			return k * (loc_zeta - loc_eta - y * std::exp(-loc_eta)) - std::lgamma(k) + (k - 1.) * std::log(y);
		}

		/*! \brief First derivative wrt eta of the varying-shape gamma log-likelihood */
		inline double FirstDerivLogLikGammaVarShape(double y, double loc_eta, double loc_zeta) const {
			if (y <= 0.) return 0.;
			return std::exp(loc_zeta) * (y * std::exp(-loc_eta) - 1.);
		}

		/*! \brief Observed information (= negative second derivative) wrt eta of the varying-shape gamma log-likelihood */
		inline double SecondDerivNegLogLikGammaVarShape(double y, double loc_eta, double loc_zeta) const {
			if (y <= 0.) return 0.;
			return std::exp(loc_zeta) * y * std::exp(-loc_eta);
		}

		/*! \brief Derivative wrt eta of the eta-block information of the varying-shape gamma log-likelihood */
		inline double DerivInformationGammaVarShape(double y, double loc_eta, double loc_zeta) const {
			if (y <= 0.) return 0.;
			return -std::exp(loc_zeta) * y * std::exp(-loc_eta);
		}

		/*!
		* \brief Quantities of the log(shape) location parameter block (zeta) of a varying-shape gamma likelihood at one observation
		* \param[out] dZeta Score l_zeta = d log f / d zeta
		* \param[out] lEtaZeta Cross derivative d^2 log f / (d eta d zeta)
		* \param[out] dJetadZeta Derivative of the eta-block information wrt zeta
		*/
		inline void GammaVarShapeZetaQuantities(double y, double loc_eta, double loc_zeta,
			double& dZeta, double& lEtaZeta, double& dJetadZeta) const {
			if (y <= 0.) {
				dZeta = 0.; lEtaZeta = 0.; dJetadZeta = 0.;
				return;
			}
			const double k = std::exp(loc_zeta);
			const double y_exp_neg_eta = y * std::exp(-loc_eta);
			dZeta = k * (loc_zeta + 1. - loc_eta - GPBoost::digamma(k) + std::log(y) - y_exp_neg_eta);
			lEtaZeta = k * (y_exp_neg_eta - 1.);
			dJetadZeta = k * y_exp_neg_eta;
		}

		/*!
		* \brief zeta-block (= log(shape)) gradient of the negative approximate marginal log-likelihood at one observation of a
		*		varying-shape gamma likelihood: the direct score, the log-determinant term (through dJ_eta/dzeta) and the
		*		implicit term through the mode (through l_{eta,zeta})
		* \param w Sample weight
		* \param diag Data-scale diagonal entry of (Sigma^-1 + W)^-1 at this observation
		* \param inv_d_mll_d_mode Data-scale entry of (Sigma^-1 + W)^-1 * d_mll_d_mode at this observation
		*/
		inline double GammaVarShapeZetaGrad(double y, double loc_eta, double loc_zeta, double w,
			double diag, double inv_d_mll_d_mode) const {
			double dZeta, lEtaZeta, dJetadZeta;
			GammaVarShapeZetaQuantities(y, loc_eta, loc_zeta, dZeta, lEtaZeta, dJetadZeta);
			return -w * dZeta + 0.5 * (w * dJetadZeta) * diag + (w * lEtaZeta) * inv_d_mll_d_mode;
		}

		inline double LogLikZeroCensPowNorm(double y, double location_par, bool incl_norm_const) const {
			const double sigma = aux_pars_[0];
			if (y <= 0.0) {
				const double a0 = -location_par / sigma;
				return GPBoost::normalLogCDF(a0);// log Phi(a0)
			}
			else {
				const double lambda = aux_pars_[1];
				const double u = std::exp((1.0 / lambda) * std::log(y)); // y^(1/lambda)
				const double z = (u - location_par) / sigma;
				double ll = -0.5 * z * z;
				if (incl_norm_const) {
					ll += -std::log(lambda) - std::log(sigma) - M_LOGSQRT2PI + (1.0 / lambda - 1.0) * std::log(y);
				}
				return ll;
			}
		}

		// ---------------------------------------------------------------------------------------------------------
		// Heteroscedastic zero-censored power-transformed normal: Y = max(0,X)^lambda, X ~ N(mu, sigma^2) with
		//   mu = loc_eta (block 0, fixed + random effects) and log(sigma) = loc_zeta (block 1, fixed effects only).
		//   For y = 0:  l = log Phi(a0),                     a0 = -mu / sigma,  r = phi(a0) / Phi(a0)
		//   For y > 0:  l = -log(lambda) - loc_zeta - log(sqrt(2*pi)) + (1/lambda - 1) * log(y) - z^2 / 2,
		//               u = y^(1/lambda),  z = (u - mu) / sigma
		// All eta derivatives coincide with those of the homoscedastic variant with sigma replaced by sigma_i, and all
		// zeta derivatives coincide with the (log-scale) "sigma" auxiliary parameter derivatives of that variant.
		// ---------------------------------------------------------------------------------------------------------
		inline double LogLikZeroCensPowNormHetero(double y, double loc_eta, double loc_zeta, bool incl_norm_const) const {
			const double sigma = std::exp(loc_zeta);
			if (y <= 0.0) {
				return GPBoost::normalLogCDF(-loc_eta / sigma);// log Phi(a0)
			}
			const double lambda = aux_pars_[0];
			const double u = std::exp((1.0 / lambda) * std::log(y));// y^(1/lambda)
			const double z = (u - loc_eta) / sigma;
			double ll = -0.5 * z * z - loc_zeta;
			if (incl_norm_const) {
				ll += -std::log(lambda) - M_LOGSQRT2PI + (1.0 / lambda - 1.0) * std::log(y);
			}
			return ll;
		}

		/*! \brief First derivative of the heteroscedastic zero-censored power-transformed normal log-likelihood wrt eta (= mu) */
		inline double FirstDerivLogLikZeroCensPowNormHetero(double y, double loc_eta, double loc_zeta) const {
			const double sigma = std::exp(loc_zeta);
			if (y <= 0.0) {
				return -(1.0 / sigma) * GPBoost::InvMillsRatioNormalPhi(-loc_eta / sigma);
			}
			const double u = std::exp((1.0 / aux_pars_[0]) * std::log(y));
			return (u - loc_eta) / (sigma * sigma);// = z / sigma
		}

		/*! \brief Observed information (= negative second derivative) of the heteroscedastic zero-censored power-transformed normal log-likelihood wrt eta */
		inline double SecondDerivNegLogLikZeroCensPowNormHetero(double y, double loc_eta, double loc_zeta) const {
			const double sigma = std::exp(loc_zeta);
			if (y <= 0.0) {
				return (1.0 / (sigma * sigma)) * GPBoost::NegSecondDerivNormalLogCDF(-loc_eta / sigma);
			}
			return 1.0 / (sigma * sigma);
		}

		/*! \brief Derivative wrt eta of the eta-block information of the heteroscedastic zero-censored power-transformed normal log-likelihood */
		inline double DerivInformationZeroCensPowNormHetero(double y, double loc_eta, double loc_zeta) const {
			if (y > 0.0) {
				return 0.0;// the information 1 / sigma^2 does not depend on eta for positive observations
			}
			const double sigma = std::exp(loc_zeta);
			return GPBoost::ThirdDerivNormalLogCDF(-loc_eta / sigma) / (sigma * sigma * sigma);
		}

		/*!
		* \brief Quantities of the second, fixed-effects-only location parameter block (zeta = log(sigma)) of the
		*		heteroscedastic zero-censored power-transformed normal likelihood at one observation
		* \param[out] dZeta Score l_zeta = d log f / d zeta
		* \param[out] lEtaZeta Cross derivative d^2 log f / (d eta d zeta)
		* \param[out] dJetadZeta Derivative of the eta-block information wrt zeta
		*/
		inline void ZeroCensPowNormHeteroZetaQuantities(double y, double loc_eta, double loc_zeta,
			double& dZeta, double& lEtaZeta, double& dJetadZeta) const {
			const double sigma = std::exp(loc_zeta);
			if (y <= 0.0) {
				const double a0 = -loc_eta / sigma;
				const double r = GPBoost::InvMillsRatioNormalPhi(a0);
				const double neg_second_deriv = GPBoost::NegSecondDerivNormalLogCDF(a0);// r * (a0 + r)
				dZeta = r * loc_eta / sigma;
				lEtaZeta = r / sigma + neg_second_deriv * loc_eta / (sigma * sigma);
				dJetadZeta = -loc_eta * GPBoost::ThirdDerivNormalLogCDF(a0) / (sigma * sigma * sigma) - 2.0 * neg_second_deriv / (sigma * sigma);
			}
			else {
				const double u = std::exp((1.0 / aux_pars_[0]) * std::log(y));
				const double z = (u - loc_eta) / sigma;
				dZeta = -1.0 + z * z;
				lEtaZeta = -2.0 * z / sigma;
				dJetadZeta = -2.0 / (sigma * sigma);
			}
		}

		/*!
		* \brief zeta-block (= log(sigma)) gradient of the negative approximate marginal log-likelihood at one observation of the
		*		heteroscedastic zero-censored power-transformed normal likelihood: the direct score, the log-determinant term
		*		(through dJ_eta/dzeta) and the implicit term through the mode (through l_{eta,zeta})
		* \param w Sample weight
		* \param diag Data-scale diagonal entry of (Sigma^-1 + W)^-1 at this observation
		* \param inv_d_mll_d_mode Data-scale entry of (Sigma^-1 + W)^-1 * d_mll_d_mode at this observation
		*/
		inline double ZeroCensPowNormHeteroZetaGrad(double y, double loc_eta, double loc_zeta, double w,
			double diag, double inv_d_mll_d_mode) const {
			double dZeta, lEtaZeta, dJetadZeta;
			ZeroCensPowNormHeteroZetaQuantities(y, loc_eta, loc_zeta, dZeta, lEtaZeta, dJetadZeta);
			return -w * dZeta + 0.5 * (w * dJetadZeta) * diag + (w * lEtaZeta) * inv_d_mll_d_mode;
		}

		inline double LogLikZeroOneCensTransfNorm(double y, double location_par, bool incl_norm_const) const {
			const double sigma = aux_pars_[0];
			if (y <= 0.0) {
				const double a0 = -location_par / sigma;
				return GPBoost::normalLogCDF(a0);// log Phi(a0)
			}
			else if (y >= 1.0) {
				const double v = (1.0 - location_par) / sigma;
				return GPBoost::normalLogCDF(-v); // log Phi(-(1-mu)/sigma) = log P(Z>=1)
			}
			else {
				const double a = aux_pars_original_[1];
				const double b = aux_pars_[2];
				const double s_arg = (GPBoost::logit(y) - a) / b;
				const double x = GPBoost::sigmoid_stable(s_arg);
				const double z = (x - location_par) / sigma;
				double ll = -0.5 * z * z;
				if (incl_norm_const) {
					const double log_x1mx = std::log(x) + std::log1p(-x);
					ll += -std::log(sigma) - M_LOGSQRT2PI + log_x1mx - std::log(b) - std::log(y) - std::log1p(-y);
				}
				return ll;
			}
		}

		inline double LogLikZeroOneCensTransfBeta(double y, double location_par, bool incl_norm_const) const {
			const double phi = std::max(aux_pars_[0], 1e-12);
			const double u = std::max(aux_pars_[1], 1e-12);
			return LogLikZeroOneCensTransfBeta_at(y, location_par, phi, u, incl_norm_const);
		}
		inline double LogLikZeroOneCensTransfBeta_at(double y, double location_par, double phi, double u, bool incl_norm_const) const {
			const double eps_mu = 1e-12;
			const double eps_ab = 1e-12;
			const double eps_t = 1e-15;
			const double eps_u = 1e-12;
			const double uu = std::max(u, eps_u);
			const double onep2u = 1.0 + 2.0 * uu;
			const double mu_raw = GPBoost::sigmoid_stable_clamped(location_par);
			const double mu = std::min(std::max(mu_raw, eps_mu), 1.0 - eps_mu);
			const double a = std::max(mu * phi, eps_ab);
			const double b = std::max((1.0 - mu) * phi, eps_ab);
			if (TwoNumbersAreEqual(y, 0.)) {
				const double t0 = std::min(std::max(uu / onep2u, eps_t), 1.0 - eps_t);
				return GPBoost::log_beta_cdf(t0, a, b);
			}
			else if (TwoNumbersAreEqual(y, 1.)) {
				const double t1 = std::min(std::max((1.0 + uu) / onep2u, eps_t), 1.0 - eps_t);
				return GPBoost::log1m_beta_cdf(t1, a, b);
			}
			else {
				double t = (y + uu) / onep2u;
				t = std::min(std::max(t, eps_t), 1.0 - eps_t);
				double ll = GPBoost::log_beta_pdf(t, a, b);
				if (incl_norm_const) ll += -std::log(onep2u);
				return ll;
			}
		}

		inline double LogLikZeroOneCensGamma(const double y, const double location_par, const bool incl_norm_const) const {
			return LogLikZeroOneCensGamma_at(y, location_par, aux_pars_[0], aux_pars_[1], incl_norm_const);
		}
		inline double LogLikZeroOneCensGamma_at(const double y, const double location_par, const double k, const double xi, const bool incl_norm_const) const {
			const double mu = std::exp(location_par);
			const double th = mu / k;
			const double tiny = 1e-300;
			if (y <= 0.0) {
				if (xi <= 0.0) { return 0.0; }
				const double t0 = xi / th;
				const double G0 = GPBoost::RegLowerGamma(k, t0);
				const double P0 = std::max(G0, tiny);
				return std::log(P0);
			}
			else if (y >= 1.0) {
				const double t1 = (1.0 + xi) / th;
				const double G1 = GPBoost::RegLowerGamma(k, t1);
				const double H1 = std::max(1.0 - G1, tiny);
				return std::log(H1);
				//double G = GPBoost::RegLowerGamma(k, t1); // alternative version, potentially more stable
				//if (!std::isfinite(G)) return std::log(tiny);
				//G = std::min(std::max(G, tiny), 1.0 - tiny);
				//return std::log1p(-G);
			}
			else {
				const double z = y + xi;
				double ll = -k * std::log(th) - z / th;
				if (incl_norm_const) {
					ll += (k - 1.0) * std::log(std::max(z, tiny)) - std::lgamma(k);
				}
				return ll;
			}
		}

		// ---------------------------------------------------------------------------------------------------------
		// Zero-censored shifted gamma: Y = max(Z - xi, 0) with Z ~ Gamma(k, theta), theta = mu / k, mu = exp(eta).
		//     P(Y = 0) = G(k, t0), t0 = k * xi / mu, G(k, .) = regularized lower incomplete gamma function
		//     f(y)     = g(y + xi; k, theta) for y > 0
		//   For the varying-shape variant, k = exp(zeta) is the last location parameter block, so its zeta derivatives
		//   are exactly the log(k) derivatives of the constant-shape variant. All functions below therefore take
		//   (k, xi) explicitly, and both variants share them. The log(k) derivatives at the point mass involve the
		//   derivative of the incomplete gamma function with respect to its shape, which has no elementary closed
		//   form, and are obtained by central differences in log(k)
		// ---------------------------------------------------------------------------------------------------------
		/*! \brief Step size of the central differences in log(shape) used at the point mass of a zero-censored shifted gamma */
		static constexpr double H_LOG_SHAPE_ZERO_CENS_GAMMA_ = 1e-4;

		/*!
		* \brief Quantities of the point mass P(Y = 0) = G(k, t), t = k * xi / mu, of a zero-censored shifted gamma likelihood.
		*		They are calculated so that they stay exact when the point mass underflows (t much smaller than k), where the
		*		log point mass diverges to -infinity while u and k - u stay bounded
		* \param t Argument k * xi / mu of the regularized lower incomplete gamma function
		* \param k Shape
		* \param[out] log_mass log G(k, t)
		* \param[out] u t * g(t; k, 1) / G(k, t) = -d log P(Y=0) / d eta. It increases from 0 to k as t decreases from infinity to 0
		* \param[out] k_minus_u k - u, calculated without the cancellation that k - u would suffer for small t
		*/
		inline void ZeroCensGammaZeroMassQuantities(const double t, const double k,
			double& log_mass, double& u, double& k_minus_u) const {
			if (!(t > 0.)) {// mu = infinity: no mass at zero at all
				log_mass = -std::numeric_limits<double>::infinity();
				u = k;
				k_minus_u = 0.;
			}
			else if (!std::isfinite(t)) {// mu = 0: all mass at zero
				log_mass = 0.;
				u = 0.;
				k_minus_u = k;
			}
			else if (t < k + 1.) {
				// G(k,t) = t^k * exp(-t) / Gamma(k+1) * S with S = sum_{n>=0} t^n / ((k+1)*...*(k+n)), so that
				// u = k / S and k - u = k * (S - 1) / S. Only S is summed, so nothing underflows however small t is
				double term = 1., S = 1., S_minus_1 = 0.;
				for (int n = 1; n <= 1000; ++n) {
					term *= t / (k + n);
					S += term;
					S_minus_1 += term;
					if (term < S * 1e-16) break;
				}
				log_mass = k * std::log(t) - t - std::lgamma(k + 1.) + std::log(S);
				u = k / S;
				k_minus_u = k * S_minus_1 / S;
			}
			else {
				// t >= k + 1: the point mass is bounded away from 0, so the direct route is accurate
				log_mass = std::log(GPBoost::RegLowerGamma(k, t));
				u = std::exp(k * std::log(t) - t - std::lgamma(k) - log_mass);
				k_minus_u = k - u;
			}
		}

		/*! \brief Argument t = k * xi / mu of the point mass of a zero-censored shifted gamma likelihood */
		inline double ZeroCensGammaZeroMassArg(const double location_par, const double k, const double xi) const {
			return (k * xi) * std::exp(-location_par);
		}

		/*! \brief Log-likelihood of one observation of a zero-censored shifted gamma likelihood */
		inline double LogLikZeroCensGamma_at(const double y, const double location_par, const double k, const double xi, const bool incl_norm_const) const {
			if (y <= 0.0) {
				if (xi <= 0.0) { return 0.0; }
				double log_mass, u, k_minus_u;
				ZeroCensGammaZeroMassQuantities(ZeroCensGammaZeroMassArg(location_par, k, xi), k, log_mass, u, k_minus_u);
				return log_mass;
			}
			const double z = y + xi;
			double ll = k * (std::log(k) - location_par) - (k * z) * std::exp(-location_par);
			if (incl_norm_const) {
				ll += (k - 1.0) * std::log(z) - std::lgamma(k);
			}
			return ll;
		}

		/*! \brief First derivative with respect to eta of the log-likelihood of a zero-censored shifted gamma likelihood */
		inline double FirstDerivLogLikZeroCensGamma_at(const double y, const double location_par, const double k, const double xi) const {
			if (y <= 0.0) {
				if (xi <= 0.0) return 0.0;
				double log_mass, u, k_minus_u;
				ZeroCensGammaZeroMassQuantities(ZeroCensGammaZeroMassArg(location_par, k, xi), k, log_mass, u, k_minus_u);
				return -u;
			}
			return (k * (y + xi)) * std::exp(-location_par) - k;
		}

		/*! \brief Observed information (= negative second derivative) with respect to eta of a zero-censored shifted gamma log-likelihood */
		inline double SecondDerivNegLogLikZeroCensGamma_at(const double y, const double location_par, const double k, const double xi) const {
			if (y <= 0.0) {
				if (xi <= 0.0) return 0.0;
				const double t = ZeroCensGammaZeroMassArg(location_par, k, xi);
				double log_mass, u, k_minus_u;
				ZeroCensGammaZeroMassQuantities(t, k, log_mass, u, k_minus_u);
				return u * (t - k_minus_u);// = t * (t - k) * Q + t^2 * Q^2 with Q = g(t; k, 1) / G(k, t)
			}
			return (k * (y + xi)) * std::exp(-location_par);
		}

		/*! \brief Derivative with respect to eta of the eta-block information of a zero-censored shifted gamma log-likelihood */
		inline double DerivInformationZeroCensGamma_at(const double y, const double location_par, const double k, const double xi) const {
			if (y <= 0.0) {
				if (xi <= 0.0) return 0.0;
				return -ZeroCensGammaZeroMassDerivInformation(location_par, k, xi);// dt / d eta = -t
			}
			return -(k * (y + xi)) * std::exp(-location_par);
		}

		/*!
		* \brief t * dJ_eta/dt at the point mass of a zero-censored shifted gamma likelihood. This is both the derivative of the
		*		eta-block information with respect to log(xi) and, up to the sign, its derivative with respect to eta
		*/
		inline double ZeroCensGammaZeroMassDerivInformation(const double location_par, const double k, const double xi) const {
			const double t = ZeroCensGammaZeroMassArg(location_par, k, xi);
			double log_mass, u, k_minus_u;
			ZeroCensGammaZeroMassQuantities(t, k, log_mass, u, k_minus_u);
			const double w = u * (k_minus_u - t);// = t * (Q + t * dQ/dt)
			return t * u + w * (t - k_minus_u + u);
		}

		/*!
		* \brief Quantities of the shift parameter xi (on the log scale) at one observation of a zero-censored shifted gamma likelihood
		* \param[out] dLogXi Score d log f / d log(xi)
		* \param[out] lEtaLogXi Cross derivative d^2 log f / (d eta d log(xi))
		* \param[out] dJetadLogXi Derivative of the eta-block information with respect to log(xi)
		*/
		inline void ZeroCensGammaLogXiQuantities(const double y, const double location_par, const double k, const double xi,
			double& dLogXi, double& lEtaLogXi, double& dJetadLogXi) const {
			if (y <= 0.0) {
				dLogXi = 0.; lEtaLogXi = 0.; dJetadLogXi = 0.;
				if (xi <= 0.0) return;
				const double t = ZeroCensGammaZeroMassArg(location_par, k, xi);
				double log_mass, u, k_minus_u;
				ZeroCensGammaZeroMassQuantities(t, k, log_mass, u, k_minus_u);
				dLogXi = u;// d t / d log(xi) = t
				lEtaLogXi = -u * (k_minus_u - t);
				dJetadLogXi = ZeroCensGammaZeroMassDerivInformation(location_par, k, xi);
				return;
			}
			const double z = y + xi;
			const double k_over_mu = k * std::exp(-location_par);
			dLogXi = xi * ((k - 1.0) / z - k_over_mu);
			lEtaLogXi = xi * k_over_mu;
			dJetadLogXi = xi * k_over_mu;
		}

		/*!
		* \brief Quantities of the shape parameter k (on the log scale) at one observation of a zero-censored shifted gamma
		*		likelihood. These are also the derivatives with respect to the log(shape) location parameter block zeta of the
		*		varying-shape variant, since k = exp(zeta) there
		* \param[out] dLogK Score d log f / d log(k)
		* \param[out] lEtaLogK Cross derivative d^2 log f / (d eta d log(k))
		* \param[out] dJetadLogK Derivative of the eta-block information with respect to log(k)
		*/
		inline void ZeroCensGammaLogShapeQuantities(const double y, const double location_par, const double k, const double xi,
			double& dLogK, double& lEtaLogK, double& dJetadLogK) const {
			if (y <= 0.0) {
				dLogK = 0.; lEtaLogK = 0.; dJetadLogK = 0.;
				if (xi <= 0.0) return;
				const double h = H_LOG_SHAPE_ZERO_CENS_GAMMA_;
				const double k_minus = k * std::exp(-h), k_plus = k * std::exp(h);
				const double ll_plus = LogLikZeroCensGamma_at(y, location_par, k_plus, xi, true);
				const double ll_minus = LogLikZeroCensGamma_at(y, location_par, k_minus, xi, true);
				// The log point mass is -infinity for mu = infinity. The objective is then -infinity as well and the trial
				// point is rejected, so leaving the derivatives at 0 avoids poisoning the gradient with a NaN
				if (!std::isfinite(ll_plus) || !std::isfinite(ll_minus)) return;
				dLogK = (ll_plus - ll_minus) / (2.0 * h);
				lEtaLogK = (FirstDerivLogLikZeroCensGamma_at(y, location_par, k_plus, xi) - FirstDerivLogLikZeroCensGamma_at(y, location_par, k_minus, xi)) / (2.0 * h);
				dJetadLogK = (SecondDerivNegLogLikZeroCensGamma_at(y, location_par, k_plus, xi) - SecondDerivNegLogLikZeroCensGamma_at(y, location_par, k_minus, xi)) / (2.0 * h);
				return;
			}
			const double z = y + xi;
			const double z_over_mu = z * std::exp(-location_par);
			dLogK = k * (std::log(k) + 1.0 - location_par - z_over_mu + std::log(z) - GPBoost::digamma(k));
			lEtaLogK = k * (z_over_mu - 1.0);
			dJetadLogK = k * z_over_mu;
		}

		inline double LogLikZeroCensGamma(const double y, const double location_par, const bool incl_norm_const) const {
			return LogLikZeroCensGamma_at(y, location_par, aux_pars_[0], aux_pars_[1], incl_norm_const);
		}
		inline double FirstDerivLogLikZeroCensGamma(const double y, const double location_par) const {
			return FirstDerivLogLikZeroCensGamma_at(y, location_par, aux_pars_[0], aux_pars_[1]);
		}
		inline double SecondDerivNegLogLikZeroCensGamma(const double y, const double location_par) const {
			return SecondDerivNegLogLikZeroCensGamma_at(y, location_par, aux_pars_[0], aux_pars_[1]);
		}

		/*! \brief Shape k = exp(zeta) of the varying-shape zero-censored shifted gamma likelihood */
		inline double ZeroCensGammaVarShapeShape(const double loc_zeta) const {
			return std::exp(loc_zeta);
		}

		/*!
		* \brief zeta-block (= log(shape)) gradient of the negative approximate marginal log-likelihood at one observation of
		*		the varying-shape zero-censored shifted gamma likelihood: the direct score, the log-determinant term (through
		*		dJ_eta/dzeta) and the implicit term through the mode (through l_{eta,zeta})
		* \param w Sample weight
		* \param diag Data-scale diagonal entry of (Sigma^-1 + W)^-1 at this observation
		* \param inv_d_mll_d_mode Data-scale entry of (Sigma^-1 + W)^-1 * d_mll_d_mode at this observation
		*/
		inline double ZeroCensGammaVarShapeZetaGrad(const double y, const double loc_eta, const double loc_zeta, const double w,
			const double diag, const double inv_d_mll_d_mode) const {
			double dZeta, lEtaZeta, dJetadZeta;
			ZeroCensGammaLogShapeQuantities(y, loc_eta, ZeroCensGammaVarShapeShape(loc_zeta), aux_pars_[0], dZeta, lEtaZeta, dJetadZeta);
			return -w * dZeta + 0.5 * (w * dJetadZeta) * diag + (w * lEtaZeta) * inv_d_mll_d_mode;
		}

		inline double LogLikAsymLaplace(double y, double location_par, bool incl_norm_const) const {
			double indicator = (y <= location_par) ? 1.0 : 0.0;
			double ll = (y - location_par) * (indicator - quantile_) / aux_pars_[0];
			if (incl_norm_const) {
				return (ll + std::log(quantile_) + std::log(1. - quantile_) - std::log(aux_pars_[0]));
			}
			else {
				return (ll);
			}
		}

		/*!
		* \brief Calculate the first derivative of the log-likelihood with respect to the location parameter aggregated per random effect (= Z^T * d/d eta log_lik(y|g(eta)), eta = Zb
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		*/
		void CalcFirstDerivLogLik(const double* y_data,
			const int* y_data_int,
			const double* location_par) {
			if (ssn_alm_exact_subgradient_valid_) {
				// After the SSN-ALM refinement the mode is stationary for an interior subgradient of the check loss at the
				// observations that lie exactly on a kink. Recomputing the score with the endpoint convention would break
				// the identity 'Q b = Z^T first_deriv_ll_' on which the gradients of the approximate marginal likelihood
				// and the predictive distributions rely, so the exact subgradient of the refinement is used instead
				SetFirstDerivLogLikFromDataScale(ssn_alm_exact_subgradient_);
				return;
			}
			if (use_random_effects_indices_of_data_) {
				CalcFirstDerivLogLik_PerSample(y_data, y_data_int, location_par, first_deriv_ll_data_scale_);
				ReduceToModeScale(first_deriv_ll_data_scale_, first_deriv_ll_);
			}
			else {//!use_random_effects_indices_of_data_
				CalcFirstDerivLogLik_PerSample(y_data, y_data_int, location_par, first_deriv_ll_);
			}
		}//end CalcFirstDerivLogLik

		/*!
		* \brief Set 'first_deriv_ll_' (and 'first_deriv_ll_data_scale_') from a score that is given on the observation scale
		* \param first_deriv_data_scale Score of length num_data_, already multiplied by the sample weights
		*/
		void SetFirstDerivLogLikFromDataScale(const vec_t& first_deriv_data_scale) {
			if (use_random_effects_indices_of_data_) {
				first_deriv_ll_data_scale_ = first_deriv_data_scale;
				ReduceToModeScale(first_deriv_ll_data_scale_, first_deriv_ll_);
			}
			else {
				first_deriv_ll_ = first_deriv_data_scale;
			}
		}//end SetFirstDerivLogLikFromDataScale

		/*!
		* \brief Dispatch on 'likelihood_type_' and call 'visit' with a kernel that evaluates the first derivative of the
		*			log-likelihood with respect to the location parameter for one sample (without the sample weight).
		*			This is the single place where the mapping from a likelihood to its first-derivative formula is defined;
		*			it is shared by the calculation over all samples ('CalcFirstDerivLogLik_PerSample') and by the single-sample
		*			version ('CalcFirstDerivLogLikOneSample'). Only likelihoods with a single location parameter block whose
		*			derivative is a plain function of (y, eta) are covered here; the remaining ones are handled by the callers
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param visit Callable that is invoked with the selected kernel (a callable that takes a sample index)
		* \return True if the current likelihood is covered here, false otherwise
		*/
		template <class Visitor>
		bool VisitFirstDerivLogLikKernel(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			Visitor visit) const {
			if (likelihood_type_ == "bernoulli_probit") visit([&](data_size_t i) { return FirstDerivLogLikBernoulliProbit(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "bernoulli_logit") visit([&](data_size_t i) { return FirstDerivLogLikBernoulliLogit<int>(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "quasi_bernoulli_probit") visit([&](data_size_t i) { return FirstDerivLogLikBinomialProbit(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "binomial_logit" || likelihood_type_ == "quasi_bernoulli_logit") visit([&](data_size_t i) { return FirstDerivLogLikBernoulliLogit<double>(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "poisson") visit([&](data_size_t i) { return FirstDerivLogLikPoisson(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "gamma") visit([&](data_size_t i) { return FirstDerivLogLikGamma(y_data[i], location_par[i]); });
			else if (IsTweedieConstantDispersion()) visit([&](data_size_t i) { return FirstDerivLogLikTweedie(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "negative_binomial") visit([&](data_size_t i) { return FirstDerivLogLikNegBin(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "negative_binomial_1") visit([&](data_size_t i) { return FirstDerivLogLikNegBin1(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "zero_inflated_poisson") visit([&](data_size_t i) { return FirstDerivLogLikZeroInflatedPoisson(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "zero_inflated_negative_binomial" || likelihood_type_ == "zero_inflated_negative_binomial_1") visit([&](data_size_t i) { return FirstDerivLogLikZeroInflatedNegBinFamily(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "beta") visit([&](data_size_t i) { return FirstDerivLogLikBeta(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "t") visit([&](data_size_t i) { return FirstDerivLogLikT(y_data[i], location_par[i]); });
			else if (IsGaussianLikelihood()) visit([&](data_size_t i) { return FirstDerivLogLikGaussian(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "lognormal") visit([&](data_size_t i) { return FirstDerivLogLikLogNormal(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "hurdle_gamma") visit([&](data_size_t i) { return FirstDerivLogLikGammaZeroInflated(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "hurdle_lognormal") visit([&](data_size_t i) { return FirstDerivLogLikLogNormalZeroInflated(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zero_censored_power_transformed_normal") visit([&](data_size_t i) { return FirstDerivLogLikZeroCensPowNorm(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zoctn") visit([&](data_size_t i) { return FirstDerivLogLikZeroOneCensTransfNorm(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zero_one_censored_transformed_beta") visit([&](data_size_t i) { return FirstDerivLogLikZeroOneCensTransfBeta(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zero_one_censored_shifted_gamma") visit([&](data_size_t i) { return FirstDerivLogLikZeroOneCensGamma(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zero_censored_shifted_gamma") visit([&](data_size_t i) { return FirstDerivLogLikZeroCensGamma(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "asymmetric_laplace") visit([&](data_size_t i) { return FirstDerivLogLikAsymLaplace(y_data[i], location_par[i]); });
			else return false;
			return true;
		}//end VisitFirstDerivLogLikKernel

		/*!
		* \brief Calculate the first derivative of the log-likelihood with respect to the location parameter for every sample
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param[out] first_deriv_ll First derivative of the log-likelihood with respect to the location parameter
		*/
		void CalcFirstDerivLogLik_PerSample(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			vec_t& first_deriv_ll) {
			if (IsEGPDLikelihood() || IsHurdleEGPD()) {
				const bool hurdle = IsHurdleEGPD();
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
				for (data_size_t i = 0; i < num_data_; ++i) {
					const double w = has_weights_ ? weights_[i] : 1.;
					if (w == 0. || (hurdle && y_data[i] <= 0.)) first_deriv_ll[i] = 0.;// zero part decouples from eta
					else {
						const auto result = EvaluateEGPD(y_data[i], location_par[i]);
						first_deriv_ll[i] = result.status == EGPDEvalStatus::kValid ? w * result.d_eta : std::numeric_limits<double>::quiet_NaN();
					}
				}
			}
			else if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
				for (data_size_t i = 0; i < num_data_; ++i) {
					FirstDerivLogLikGaussianHeteroscedastic(y_data[i], location_par[i], location_par[i + num_data_],
						first_deriv_ll[i], first_deriv_ll[i + num_data_]);
					if (has_weights_) {
						first_deriv_ll[i] *= weights_[i];
						first_deriv_ll[i + num_data_] *= weights_[i];
					}
				}
			}
			else if (likelihood_type_ == "gaussian_heteroscedastic") {
				// Only the mean is a mode / random effect here; the log-error variance (location_par[i + num_data_]) is a fixed effect
				ForEachSampleWeighted(first_deriv_ll, [&](data_size_t i) { return FirstDerivLogLikGaussianHeteroscedasticMean(y_data[i], location_par[i], location_par[i + num_data_]); });
			}
			else if (IsZeroCensPowNormHetero()) {
				// Only the mean / eta is a mode / random effect here; log(sigma) (location_par[i + num_data_]) is a fixed effect
				ForEachSampleWeighted(first_deriv_ll, [&](data_size_t i) { return FirstDerivLogLikZeroCensPowNormHetero(y_data[i], location_par[i], location_par[i + num_data_]); });
			}
			else if (IsGammaVaryingShape()) {
				// Only eta is a mode / random effect here; log(shape) (and the structural-zero logit) are fixed effects
				const data_size_t off_s = ShapeBlockOffset();
				ForEachSampleWeighted(first_deriv_ll, [&](data_size_t i) { return FirstDerivLogLikGammaVarShape(y_data[i], location_par[i], location_par[i + off_s]); });
			}
			else if (IsZeroCensShiftedGammaVaryingShape()) {
				// Only eta is a mode / random effect here; log(shape) (location_par[i + num_data_]) is a fixed effect
				ForEachSampleWeighted(first_deriv_ll, [&](data_size_t i) { return FirstDerivLogLikZeroCensGamma_at(y_data[i], location_par[i], ZeroCensGammaVarShapeShape(location_par[i + num_data_]), aux_pars_[0]); });
			}
			else if (IsTweedieVaryingDispersion()) {
				// Only eta is a mode / random effect here; log(phi) (location_par[i + num_data_]) is a fixed effect
				const double p = GetTweediePower();
				ForEachSampleWeighted(first_deriv_ll, [&](data_size_t i) { return EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kScore, y_data[i], location_par[i], location_par[i + num_data_], p); });
			}
			else if (IsHurdleRegression()) {
				// Random effects live on the response predictor eta (block 0); this is the block-0 score used for mode finding.
				ForEachSampleWeighted(first_deriv_ll, [&](data_size_t i) { return HurdleRegression_dEta(y_data[i], location_par[i]); });
			}
			else if (IsZeroInflatedCountRegression()) {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
				for (data_size_t iz = 0; iz < num_data_; ++iz) {
					const double wz = has_weights_ ? weights_[iz] : 1.0;
					ZICountRegQuant o; ZICountRegressionQuantities(y_data_int[iz], location_par[iz], location_par[iz + num_data_], o);
					first_deriv_ll[iz] = wz * o.dEta;
				}
			}
			else if (likelihood_type_ == "beta_binomial") {
				CHECK(has_weights_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
				for (data_size_t i = 0; i < num_data_; ++i) {
					first_deriv_ll[i] = FirstDerivLogLikBetaBinomial(y_data[i], location_par[i], weights_[i]);
				}
			}
			else {
				if (!VisitFirstDerivLogLikKernel(y_data, y_data_int, location_par, [&](auto kernel) { ForEachSampleWeighted(first_deriv_ll, kernel); })) {
					NotSupportedForLikelihood(__func__);
				}
				if (likelihood_type_ == "asymmetric_laplace" && approximation_type_ == "triangular_kernel_curvature") {
					sum_first_deriv_ = 0.;//can be left at 0. since linear differences cancel each other in positive and negative directions in 'GoodnessFit_TKC_approx' and 'NegativeHessian_TKC_Approx_AsymLaplace'
				}
			}
		}//end CalcFirstDerivLogLik_PerSample

		/*!
		* \brief Calculate the first derivative of the log-likelihood with respect to the location parameter
		*			Note: this is only used for 'TestNegLogLikelihoodAdaptiveGHQuadrature()'
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		*/
		inline double CalcFirstDerivLogLikOneSample(double y_data,
			int y_data_int,
			double location_par) const {
			if (NotImplementedForOneSample()) {
				FatalOneSampleNotImplemented(__func__);
				return(0.);
			}
			if (IsEGPDLikelihood() || IsHurdleEGPD()) {
				if (IsHurdleEGPD() && y_data <= 0.) return 0.;
				const auto result = EvaluateEGPD(y_data, location_par);
				return result.status == EGPDEvalStatus::kValid ? result.d_eta : std::numeric_limits<double>::quiet_NaN();
			}
			double first_deriv = 0.;
			if (!VisitFirstDerivLogLikKernel(&y_data, &y_data_int, &location_par,
				[&](auto kernel) { first_deriv = kernel(0); })) {
				NotSupportedForLikelihood(__func__);
			}
			return(first_deriv);
		}//end CalcFirstDerivLogLikOneSample

		inline double FirstDerivLogLikBernoulliProbit(int y, double location_par) const {
			if (y == 0) {
				return -GPBoost::InvMillsRatioNormalOneMinusPhi(location_par);//phi(x) / (1 - Phi(x))
			}
			else {
				return GPBoost::InvMillsRatioNormalPhi(location_par);//phi(x) / Phi(x)
			}
		}

		inline double FirstDerivLogLikBinomialProbit(double y, double location_par) const {
			if (y == 0.0) return -GPBoost::InvMillsRatioNormalOneMinusPhi(location_par);//phi(x) / (1 - Phi(x))
			if (y == 1.0) return GPBoost::InvMillsRatioNormalPhi(location_par);//phi(x) / Phi(x)
			const double pdf_div_cdf = GPBoost::InvMillsRatioNormalPhi(location_par);//phi(x) / Phi(x)
			const double pdf_div_omcdf = GPBoost::InvMillsRatioNormalOneMinusPhi(location_par);//phi(x) / (1 - Phi(x))
			return y * pdf_div_cdf + (1.0 - y) * -pdf_div_omcdf;
		}

		template <typename T>
		inline double FirstDerivLogLikBernoulliLogit(T y, double location_par) const {
			return y - GPBoost::sigmoid_stable(location_par);
		}

		inline double FirstDerivLogLikPoisson(int y, double location_par) const {
			return (y - std::exp(location_par));
		}

		inline double FirstDerivLogLikGamma(double y, double location_par) const {
			return (aux_pars_[0] * (y * std::exp(-location_par) - 1.));
		}

		inline double FirstDerivLogLikNegBin(int y, double location_par) const {
			const double mu = std::exp(location_par);
			return (y - (y + aux_pars_[0]) / (mu + aux_pars_[0]) * mu);
		}

		inline double FirstDerivLogLikNegBin1(int y, double location_par) const {
			const double mu = std::exp(location_par);
			const double r = mu / aux_pars_[0];
			const double C = GPBoost::digamma(y + r) - GPBoost::digamma(r) - std::log1p(aux_pars_[0]);
			return ((mu / aux_pars_[0]) * C);
		}

		inline double FirstDerivLogLikBeta(double y, double location_par) const {
			const double mu = GPBoost::sigmoid_stable_clamped(location_par);
			const double logit_y = std::log(y) - std::log1p(-y);
			const double dig1 = GPBoost::digamma((1.0 - mu) * aux_pars_[0]);
			const double dig2 = GPBoost::digamma(mu * aux_pars_[0]);
			return (aux_pars_[0] * mu * (1.0 - mu) * (dig1 - dig2 + logit_y));
		}

		inline double FirstDerivLogLikT(double y, double location_par) const {
			double res = (y - location_par);
			return (aux_pars_[1] + 1.) * res / (aux_pars_[1] * aux_pars_[0] * aux_pars_[0] + res * res);
		}

		inline double FirstDerivLogLikGaussian(double y, double location_par) const {
			return ((y - location_par) / aux_pars_[0]);
		}

		inline void FirstDerivLogLikGaussianHeteroscedastic(double y, double location_par, double location_par2,
			double& first_deriv_mean, double& first_deriv_log_var) const {
			double sigma2_inv = std::exp(-location_par2);
			double resid = y - location_par;
			first_deriv_mean = resid * sigma2_inv;
			first_deriv_log_var = (first_deriv_mean * resid - 1.) / 2.;
		}

		/*!
		* \brief First derivative of the heteroscedastic Gaussian log-likelihood wrt the mean only (location_par). Used for
		*		'gaussian_heteroscedastic' where the log-error variance (location_par2) is a fixed effect and thus not part of the mode / random effect
		*/
		inline double FirstDerivLogLikGaussianHeteroscedasticMean(double y, double location_par, double location_par2) const {
			return ((y - location_par) * std::exp(-location_par2));
		}

		inline double FirstDerivLogLikLogNormal(double y, double location_par) const {
			const double s2 = aux_pars_[0];
			const double z = std::log(y) - (location_par - 0.5 * s2);
			return z / s2;
		}

		inline double FirstDerivLogLikBetaBinomial(double y_ratio, double location_par, double w) {
			if (w <= 0.0) return 0.0;
			const double mu = GPBoost::sigmoid_stable_clamped(location_par);
			const double phi_raw = aux_pars_[0];
			const double phi = (phi_raw > 0.0 && std::isfinite(phi_raw)) ? phi_raw : 1e-16;
			const double a = mu * phi;
			const double b = (1.0 - mu) * phi;
			const double k = y_ratio * w;
			const double Delta = GPBoost::digamma(k + a) - GPBoost::digamma(a)
				- GPBoost::digamma(w - k + b) + GPBoost::digamma(b);
			const double s = mu * (1.0 - mu);
			return phi * s * Delta;
		}

		inline double FirstDerivLogLikGammaZeroInflated(double y, double location_par) const {
			if (y <= 0.) return 0.;
			return aux_pars_[0] * (y * std::exp(-location_par) - 1.);
		}

		inline double FirstDerivLogLikZeroCensPowNorm(double y, double location_par) const {
			const double sigma = aux_pars_[0];
			if (y <= 0.0) {
				// d/dmu log Phi(-mu/s) = -(1/sigma) * phi(a0)/Phi(a0)
				const double a0 = -location_par / sigma;
				return -(1.0 / sigma) * GPBoost::InvMillsRatioNormalPhi(a0);
			}
			else {
				const double lambda = aux_pars_[1];
				const double u = std::exp((1.0 / lambda) * std::log(y));
				const double z = (u - location_par) / sigma;
				return z / sigma;// d/dmu [-0.5*z^2] = z/sigma
			}
		}

		inline double FirstDerivLogLikZeroOneCensTransfNorm(double y, double location_par) const {
			const double sigma = aux_pars_[0];
			if (y <= 0.0) {
				const double a0 = -location_par / sigma;
				return -(1.0 / sigma) * GPBoost::InvMillsRatioNormalPhi(a0);
			}
			else if (y >= 1.0) {
				const double v = (1.0 - location_par) / sigma;
				return (1.0 / sigma) * GPBoost::InvMillsRatioNormalOneMinusPhi(v);
			}
			else {
				const double a = aux_pars_original_[1];
				const double b = aux_pars_[2];
				const double s_arg = (GPBoost::logit(y) - a) / b;
				const double x = GPBoost::sigmoid_stable(s_arg);
				const double z = (x - location_par) / sigma;
				return z / sigma;
			}
		}

		inline double FirstDerivLogLikZeroOneCensTransfBeta(double y, double location_par) const {
			const double phi = std::max(aux_pars_[0], 1e-12);
			const double u = std::max(aux_pars_[1], 1e-12);
			return FirstDerivLogLikZeroOneCensTransfBeta_at(y, location_par, phi, u);
		}
		inline double FirstDerivLogLikZeroOneCensTransfBeta_at(double y, double location_par,
			double phi, double u) const {
			const double eps_mu = 1e-12;
			const double eps_ab = 1e-12;
			const double eps_t = 1e-15;
			const double eps_u = 1e-12;
			const double tinyP = 1e-300;
			if (TwoNumbersAreEqual(y, 0.0) || TwoNumbersAreEqual(y, 1.0)) {
				const double h = 1e-6 * std::max(1.0, std::abs(location_par));
				const double eta_m = location_par - h, eta_p = location_par + h;
				// Use probabilities (not log-likelihood for robustness): P = BetaCDF(t0;a,b) if y=0, and P = 1 - BetaCDF(t1;a,b) if y=1.
				auto prob_at = [&](double eta_arg) {
					const double mu = GPBoost::sigmoid_stable_clamped(eta_arg);
					const double a = std::max(mu * phi, eps_ab);
					const double b = std::max((1.0 - mu) * phi, eps_ab);
					const double uu = std::max(u, eps_u);
					const double onep2u = 1.0 + 2.0 * uu;
					if (TwoNumbersAreEqual(y, 0.0)) {
						const double t0 = std::min(std::max(uu / onep2u, eps_t), 1.0 - eps_t);
						const double llP = GPBoost::log_beta_cdf(t0, a, b);
						return std::exp(std::max(llP, std::log(tinyP)));
					}
					else { // y == 1.0
						const double t1 = std::min(std::max((1.0 + uu) / onep2u, eps_t), 1.0 - eps_t);
						const double llQ = GPBoost::log1m_beta_cdf(t1, a, b);
						return std::exp(std::max(llQ, std::log(tinyP)));
					}
				};
				const double Pm = prob_at(eta_m);
				const double P0 = std::max(prob_at(location_par), tinyP);
				const double Pp = prob_at(eta_p);
				const double dP_deta = (Pp - Pm) / (2.0 * h);
				const double score = dP_deta / P0;
				return std::isfinite(score) ? score : 0.0;
			}
			else { // Interior: analytic score
				const double mu = std::min(std::max(GPBoost::sigmoid_stable_clamped(location_par), eps_mu), 1.0 - eps_mu);
				const double s = mu * (1.0 - mu);
				const double a = std::max(mu * phi, eps_ab);
				const double b = std::max((1.0 - mu) * phi, eps_ab);
				const double c = 1.0 + 2.0 * std::max(u, eps_u);
				double t = (y + u) / c;
				t = std::min(std::max(t, eps_t), 1.0 - eps_t);
				const double G = std::log(t) - std::log1p(-t) - GPBoost::digamma(a) + GPBoost::digamma(b);
				const double score = phi * s * G;
				return std::isfinite(score) ? score : 0.0;
			}
		}

		inline double FirstDerivLogLikZeroOneCensGamma(const double y, const double location_par) const {
			return FirstDerivLogLikZeroOneCensGamma_at(y, location_par, aux_pars_[0], aux_pars_[1]);
		}
		inline double FirstDerivLogLikZeroOneCensGamma_at(const double y, const double location_par, const double k, const double xi) const {
			const double mu = std::exp(location_par);
			const double th = mu / k;
			if (y <= 0.0) {
				if (xi <= 0.0) return 0.0;
				const double x = xi / th; // = k*xi/mu
				const double G = GPBoost::RegLowerGamma(k, x);
				if (G <= 0.0) return 0.0;
				const double p = std::exp(-x + (k - 1.0) * std::log(x) - std::lgamma(k)); // Gamma(k,1) pdf
				return -x * (p / G);
			}
			else if (y >= 1.0) {
				const double a = 1.0 + xi;
				const double x = a / th; // = k*(1+xi)/mu
				const double G = GPBoost::RegLowerGamma(k, x);
				const double H = 1.0 - G;
				if (H <= 0.0) return 0.0;
				const double p = std::exp(-x + (k - 1.0) * std::log(x) - std::lgamma(k));
				return  x * (p / H);
			}
			else {
				const double z = y + xi;
				return z / th - k; // interior score (k*z/mu - k)
			}
		}
		//alternative version, potentially more stable
		//inline double FirstDerivLogLikZeroOneCensGamma_at(
		//  const double y,
		//  const double location_par,
		//  const double k,
		//  const double xi) const {
		//  const double tiny = 1e-300;
		//  const double maxAbsGrad = 1e12;
		//  if (!(k > 0.0) || !std::isfinite(k)) return 0.0;      
		//  const double eta = std::max(std::min(location_par, 700.0), -700.0);// Safe exp(-eta)
		//  const double inv_mu = std::exp(-eta);
		//  auto clipGrad = [&](double g) {
		//    if (!std::isfinite(g)) return 0.0;
		//    if (g > maxAbsGrad) return  maxAbsGrad;
		//    if (g < -maxAbsGrad) return -maxAbsGrad;
		//    return g;
		//  };
		//  if (y <= 0.0) {
		//    if (xi <= 0.0) return 0.0;
		//    const double x = k * xi * inv_mu; // = k*xi/mu
		//    if (!(x > 0.0) || !std::isfinite(x)) return 0.0;
		//    double G = GPBoost::RegLowerGamma(k, x);
		//    if (!std::isfinite(G)) return 0.0;
		//    G = std::min(std::max(G, tiny), 1.0 - tiny);
		//    const double logG = std::log(G);
		//    const double logp = -x + (k - 1.0) * std::log(x) - std::lgamma(k); // log pdf Gamma(k,1)
		//    const double g = -x * std::exp(logp - logG);
		//    return clipGrad(g);
		//  }
		//  else if (y >= 1.0) {
		//    const double a = 1.0 + xi;
		//    if (!(a > 0.0)) return 0.0;
		//    const double x = k * a * inv_mu; // = k*(1+xi)/mu
		//    if (!(x > 0.0) || !std::isfinite(x)) return 0.0;
		//    double G = GPBoost::RegLowerGamma(k, x);
		//    if (!std::isfinite(G)) return 0.0;
		//    G = std::min(std::max(G, tiny), 1.0 - tiny);
		//    const double tail = std::max(1.0 - G, tiny);
		//    const double logTail = std::log(tail);
		//    const double logp = -x + (k - 1.0) * std::log(x) - std::lgamma(k);
		//    const double g = x * std::exp(logp - logTail);
		//    return clipGrad(g);
		//  }
		//  else {
		//    const double z = y + xi;
		//    if (!(z > 0.0)) return 0.0;       
		//    const double g = -k + (k * z * inv_mu);// g = -k + z/theta = -k + k*z/mu = -k + k*z*exp(-eta)
		//    return clipGrad(g);
		//  }
		//}   

		inline double FirstDerivLogLikAsymLaplace(double y, double location_par) const {
			double indicator = (y <= location_par) ? 1.0 : 0.0;//version without finite precision sub-gradient
			return ((quantile_ - indicator) / aux_pars_[0]);
			//Version with finite precision sub-gradient
			//const double resid = y - location_par;		
			//if (resid < -eps_sub_grad_scale_) {
			//	return (quantile_ - 1.) / aux_pars_[0];
			//}
			//else if (resid > eps_sub_grad_scale_) {
			//	return quantile_ / aux_pars_[0];
			//}
			//else {
			//	return (quantile_ - 0.5) / aux_pars_[0];
			//}
		}

		/*!
		* \brief Calculate the information, i.e., either (i) the Hessian of the negative log-likelihood, (ii) the Fisher information (=expected Hessian), or (iii) sometimes an approximate quasi-Fisher information.
		*			This is usually the second derivative of the negative log-likelihood with respect to the location parameter, i.e., the observed FI.
		*			This is usually a diagonal matrix and only its diagonal part is calculated.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param called_during_mode_finding Indicates whether this function is called during the mode finding algorithm or after the mode is found for the final approximation
		*/
		void CalcInformationLogLik(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			bool called_during_mode_finding) {
			if (use_random_effects_indices_of_data_) {
				CalcInformationLogLik_PerSample(y_data, y_data_int, location_par, called_during_mode_finding, information_ll_data_scale_, off_diag_information_ll_data_scale_);
				ReduceToModeScale(information_ll_data_scale_, information_ll_);
				if (information_has_off_diagonal_) {
					CalcZtVGivenIndices(num_data_, dim_mode_per_set_re_, random_effects_indices_of_data_, off_diag_information_ll_data_scale_.data(), off_diag_information_ll_.data(), true);
				}
			}
			else {// !use_random_effects_indices_of_data_
				CalcInformationLogLik_PerSample(y_data, y_data_int, location_par, called_during_mode_finding, information_ll_, off_diag_information_ll_);
			}
			if (information_has_off_diagonal_) {
				CHECK(num_sets_re_ == 2);
				information_ll_mat_ = sp_mat_t(dim_mode_, dim_mode_);
				std::vector<Triplet_t> triplets(dim_mode_per_set_re_ * 4);
#pragma omp parallel for schedule(static)
				for (int i = 0; i < dim_mode_; ++i) {
					triplets[i] = Triplet_t(i, i, information_ll_[i]);
				}
#pragma omp parallel for schedule(static)
				for (int i = 0; i < dim_mode_per_set_re_; ++i) {
					triplets[dim_mode_ + i] = Triplet_t(i, i + dim_mode_per_set_re_, off_diag_information_ll_[i]);
					triplets[dim_mode_ + dim_mode_per_set_re_ + i] = Triplet_t(i + dim_mode_per_set_re_, i, off_diag_information_ll_[i]);
				}
				information_ll_mat_.setFromTriplets(triplets.begin(), triplets.end());
			}
			if (diag_information_variance_correction_for_prediction_) {
				//Log::REInfo("before correction: information_ll_[0:2] = %g, %g, %g, first_deriv_ll_[0:2] = %g, %g, %g ", 
				//	information_ll_[0], information_ll_[1], information_ll_[2], first_deriv_ll_[0], first_deriv_ll_[1], first_deriv_ll_[2]);//for debugging
				if (var_cor_pred_version_ == "freq_asymptotic") {
					if (likelihood_type_ == "asymmetric_laplace") {
						if (!use_random_effects_indices_of_data_) {
							const double FI = FisherInformationOneSampleAsymLaplace();
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
							for (data_size_t i = 0; i < num_data_; ++i) {
								//information_ll_[i] = information_ll_[i] * information_ll_[i] / first_deriv_ll_[i] / first_deriv_ll_[i];//using an empirical Fisher information based on one sample
								information_ll_[i] = information_ll_[i] * information_ll_[i] / FI;
							}
						}
						else {
							const double FI = FisherInformationOneSampleAsymLaplace();
							vec_t FI_data(num_data_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
							for (data_size_t i = 0; i < num_data_; ++i) {
								//information_ll_data_scale_[i] = information_ll_data_scale_[i] * information_ll_data_scale_[i] / first_deriv_ll_data_scale_[i] / first_deriv_ll_data_scale_[i];//using an empirical Fisher information based on one sample
								information_ll_data_scale_[i] = information_ll_data_scale_[i];
								FI_data[i] = FI;
							}
							vec_t FI_mode(dim_mode_per_set_re_);
							CalcZtVGivenIndices(num_data_, dim_mode_per_set_re_, random_effects_indices_of_data_, information_ll_data_scale_.data(), information_ll_.data(), true);
							CalcZtVGivenIndices(num_data_, dim_mode_per_set_re_, random_effects_indices_of_data_, FI_data.data(), FI_mode.data(), true);
							information_ll_ = (information_ll_.array().square() / FI_mode.array()).matrix();
						}
					}
					else {
						Log::REFatal("var_cor_pred_version_ = 'freq_asymptotic' not implemented for this likelihood ");
					}
				}//end var_cor_pred_version_ == "freq_asymptotic"
				else if (var_cor_pred_version_ == "learning_rate") {
					if (!use_random_effects_indices_of_data_) {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
						for (data_size_t i = 0; i < num_data_; ++i) {
							information_ll_[i] = information_ll_[i] * likelihood_learning_rate_;
						}
					}
					else {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
						for (data_size_t i = 0; i < num_data_; ++i) {
							information_ll_data_scale_[i] = information_ll_data_scale_[i] * likelihood_learning_rate_;
						}
						CalcZtVGivenIndices(num_data_, dim_mode_per_set_re_, random_effects_indices_of_data_, information_ll_data_scale_.data(), information_ll_.data(), true);
					}
				}//end var_cor_pred_version_ == "learning_rate"
				//Log::REInfo("after correction: information_ll_[0:2] = %g, %g, %g ", information_ll_[0], information_ll_[1], information_ll_[2]);//for debugging
			}//end diag_information_variance_correction_for_prediction_
		}//end CalcInformationLogLik

		/*!
		* \brief Dispatch on 'likelihood_type_' and call 'visit' with a kernel that evaluates the OBSERVED information
		*			(the second derivative of the negative log-likelihood with respect to the location parameter) of one sample
		*			(without the sample weight). This is the single place where the mapping from a likelihood to its observed
		*			information formula is defined; it is shared by the calculation over all samples
		*			('CalcInformationLogLik_PerSample') and by the single-sample version ('CalcDiagInformationLogLikOneSample').
		*			Only likelihoods with a single location parameter block whose information is a plain function of (y, eta)
		*			are covered here; the remaining ones are handled by the callers
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param visit Callable that is invoked with the selected kernel (a callable that takes a sample index)
		* \return True if the current likelihood is covered here, false otherwise
		*/
		template <class Visitor>
		bool VisitObservedInformationKernel(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			Visitor visit) const {
			if (likelihood_type_ == "bernoulli_probit") visit([&](data_size_t i) { return SecondDerivNegLogLikBernoulliProbit(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "bernoulli_logit") visit([&](data_size_t i) { return SecondDerivNegLogLikBernoulliLogit(location_par[i]); });
			else if (likelihood_type_ == "poisson") visit([&](data_size_t i) { return SecondDerivNegLogLikPoisson(location_par[i]); });
			else if (likelihood_type_ == "gamma") visit([&](data_size_t i) { return SecondDerivNegLogLikGamma(y_data[i], location_par[i]); });
			else if (IsTweedieConstantDispersion()) visit([&](data_size_t i) { return InformationLogLikTweedie(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "negative_binomial") visit([&](data_size_t i) { return SecondDerivNegLogLikNegBin(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "negative_binomial_1") visit([&](data_size_t i) { return SecondDerivNegLogLikNegBin1(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "zero_inflated_poisson") visit([&](data_size_t i) { return SecondDerivNegLogLikZeroInflatedPoisson(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "zero_inflated_negative_binomial" || likelihood_type_ == "zero_inflated_negative_binomial_1") visit([&](data_size_t i) { return SecondDerivNegLogLikZeroInflatedNegBinFamily(y_data_int[i], location_par[i]); });
			else if (likelihood_type_ == "beta") visit([&](data_size_t i) { return SecondDerivNegLogLikBeta(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "t") visit([&](data_size_t i) { return SecondDerivNegLogLikT(y_data[i], location_par[i]); });
			else if (IsGaussianLikelihood()) visit([FI = SecondDerivNegLogLikGaussian()](data_size_t) { return FI; });
			else if (likelihood_type_ == "lognormal") visit([FI = SecondDerivNegLogLikLogNormal()](data_size_t) { return FI; });
			else if (likelihood_type_ == "hurdle_gamma") visit([&](data_size_t i) { return SecondDerivNegLogLikGammaZeroInflated(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "hurdle_lognormal") visit([&](data_size_t i) { return SecondDerivNegLogLikLogNormalZeroInflated(y_data[i]); });
			else if (likelihood_type_ == "zero_censored_power_transformed_normal") visit([&](data_size_t i) { return SecondDerivNegLogLikZeroCensPowNorm(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zoctn") visit([&](data_size_t i) { return SecondDerivNegLogLikZeroOneCensTransfNorm(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zero_one_censored_transformed_beta") visit([&](data_size_t i) { return SecondDerivNegLogLikZeroOneCensTransfBeta(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zero_one_censored_shifted_gamma") visit([&](data_size_t i) { return SecondDerivNegLogLikZeroOneCensGamma(y_data[i], location_par[i]); });
			else if (likelihood_type_ == "zero_censored_shifted_gamma") visit([&](data_size_t i) { return SecondDerivNegLogLikZeroCensGamma(y_data[i], location_par[i]); });
			else return false;
			return true;
		}//end VisitObservedInformationKernel

		/*!
		* \brief Dispatch on 'likelihood_type_' and call 'visit' with a kernel that evaluates the FISHER (expected) information
		*			with respect to the location parameter of one sample (without the sample weight). Shared by
		*			'CalcInformationLogLik_PerSample' and 'CalcDiagInformationLogLikOneSample'. Only likelihoods with a single
		*			location parameter block are covered here; the remaining ones are handled by the callers
		* \param location_par Location parameter (random plus fixed effects)
		* \param visit Callable that is invoked with the selected kernel (a callable that takes a sample index)
		* \return True if the current likelihood is covered here, false otherwise
		*/
		template <class Visitor>
		bool VisitFisherInformationKernel(const double* location_par,
			Visitor visit) const {
			if (likelihood_type_ == "bernoulli_logit") visit([&](data_size_t i) { return SecondDerivNegLogLikBernoulliLogit(location_par[i]); });
			else if (likelihood_type_ == "poisson") visit([&](data_size_t i) { return SecondDerivNegLogLikPoisson(location_par[i]); });
			else if (likelihood_type_ == "t") visit([FI = FisherInformationT()](data_size_t) { return FI; });
			else if (IsGaussianLikelihood()) visit([FI = SecondDerivNegLogLikGaussian()](data_size_t) { return FI; });
			else if (likelihood_type_ == "lognormal") visit([FI = SecondDerivNegLogLikLogNormal()](data_size_t) { return FI; });
			else if (likelihood_type_ == "asymmetric_laplace") visit([FI = FisherInformationOneSampleAsymLaplace()](data_size_t) { return FI; });
			else return false;
			return true;
		}//end VisitFisherInformationKernel

		/*!
		* Calculate the information per sample., i.e., either (i) the Hessian of the negative log-likelihood, (ii) the Fisher information (=expected Hessian), or (iii) sometimes an approximate quasi-Fisher information.
		*			This is usually the second derivative of the negative log-likelihood with respect to the location parameter, i.e., the observed FI.
		*			This is usually a diagonal matrix and only its diagonal part is calculated.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param called_during_mode_finding Indicates whether this function is called during the mode finding algorithm or after the mode is found for the final approximation
		* \param[out] information_ll Diagonal of information
		* \param[out] off_diag_information_ll Off-diagonal of information (if applicable)
		*/
		void CalcInformationLogLik_PerSample(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			bool called_during_mode_finding,
			vec_t& information_ll,
			vec_t& off_diag_information_ll) {
			string_t approximation_type_local;
			if (use_fisher_for_mode_finding_ && called_during_mode_finding) {
				approximation_type_local = "fisher_laplace";
			}
			else {
				approximation_type_local = approximation_type_;
			}
			if (approximation_type_local == "laplace") {
				if (IsEGPDLikelihood() || IsHurdleEGPD()) {
					const bool hurdle = IsHurdleEGPD();
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.;
						if (w == 0. || (hurdle && y_data[i] <= 0.)) information_ll[i] = 0.;
						else {
							const auto result = EvaluateEGPD(y_data[i], location_par[i]);
							information_ll[i] = result.status == EGPDEvalStatus::kValid ? -w * result.d2_eta : std::numeric_limits<double>::quiet_NaN();
						}
					}
				}
				else if (likelihood_type_ == "binomial_logit" || likelihood_type_ == "quasi_bernoulli_logit") {
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return SecondDerivNegLogLikBernoulliLogit(location_par[i]); });
				}
				else if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "quasi_bernoulli_probit") {
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return SecondDerivNegLogLikBinomialProbit(y_data[i], location_par[i]); });
				}
				else if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						SecondDerivNegLogLikGaussianHeteroscedastic(y_data[i], location_par[i], location_par[i + num_data_],
							information_ll[i], information_ll[i + num_data_], off_diag_information_ll[i]);
						if (has_weights_) {
							information_ll[i] *= weights_[i];
							information_ll[i + num_data_] *= weights_[i];
							off_diag_information_ll[i] *= weights_[i];
						}
					}
				}
				else if (likelihood_type_ == "beta_binomial") {
					CHECK(has_weights_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						information_ll[i] = SecondDerivNegLogLikBetaBinomial(y_data[i], location_par[i], weights_[i]);
					}
				}
				else if (IsHurdleRegression()) {
					// Block-0 (eta) observed information used for the Laplace mode / random effects
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return HurdleRegression_Jeta(y_data[i], location_par[i]); });
				}
				else if (IsZeroInflatedCountRegression()) {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t iz = 0; iz < num_data_; ++iz) {
						const double wz = has_weights_ ? weights_[iz] : 1.0;
						ZICountRegQuant o; ZICountRegressionQuantities(y_data_int[iz], location_par[iz], location_par[iz + num_data_], o);
						information_ll[iz] = wz * o.Jeta;
					}
				}
				else if (IsZeroCensPowNormHetero()) {
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return SecondDerivNegLogLikZeroCensPowNormHetero(y_data[i], location_par[i], location_par[i + num_data_]); });
				}
				else if (IsGammaVaryingShape()) {
					const data_size_t off_s = ShapeBlockOffset();
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return SecondDerivNegLogLikGammaVarShape(y_data[i], location_par[i], location_par[i + off_s]); });
				}
				else if (IsZeroCensShiftedGammaVaryingShape()) {
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return SecondDerivNegLogLikZeroCensGamma_at(y_data[i], location_par[i], ZeroCensGammaVarShapeShape(location_par[i + num_data_]), aux_pars_[0]); });
				}
				else if (IsTweedieVaryingDispersion()) {
					const double p = GetTweediePower();
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kInformation, y_data[i], location_par[i], location_par[i + num_data_], p); });
				}
				else if (!VisitObservedInformationKernel(y_data, y_data_int, location_par,
					[&](auto kernel) { ForEachSampleWeighted(information_ll, kernel); })) {
					NotSupportedForLikelihood(__func__);
				}
			}//end approximation_type_local == "laplace"
			else if (approximation_type_local == "fisher_laplace") {
				if (likelihood_type_ == "binomial_logit") {
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return SecondDerivNegLogLikBernoulliLogit(location_par[i]); });
				}
				else if (likelihood_type_ == "gaussian_heteroscedastic_fixed_and_random") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						FisherInformationGaussianHeteroscedastic(location_par[i + num_data_], information_ll[i], information_ll[i + num_data_]);
						if (has_weights_) {
							information_ll[i] *= weights_[i];
							information_ll[i + num_data_] *= weights_[i];
						}
					}
				}
				else if (likelihood_type_ == "gaussian_heteroscedastic") {
					// Only the mean is a mode / random effect here; the log-error variance (location_par[i + num_data_]) is a fixed effect
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return FisherInformationGaussianHeteroscedasticMean(location_par[i + num_data_]); });
				}
				else if (IsZeroInflatedCount()) {
					// Fisher (expected) information wrt eta of a zero-inflated count (does not depend on y -> nonnegative).
					const int kind = ZICountBaseKind();
					const bool reg = IsZeroInflatedCountRegression();
					const double pi_const = reg ? 0. : ZICountConstantP0();
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double mu = std::exp(location_par[i]);
						const double pi = reg ? GPBoost::sigmoid_stable(location_par[i + num_data_]) : pi_const;
						ZICountZeroMass z; FillZeroMassZICountKind(mu, z, kind);
						information_ll[i] = w * ZICountFisherInfoEta(mu, pi, z, kind);
					}
				}
				else if (likelihood_type_ == "negative_binomial_1") {
					// Base NB1: QUASI-Fisher information mu/(1+phi) (no closed-form exact Fisher wrt eta). Used for mode finding only;
					// the determinant/gradient uses the observed Hessian (approximation_type_ = "laplace").
					ForEachSampleWeighted(information_ll, [&](data_size_t i) { return std::exp(location_par[i]) / (1. + aux_pars_[0]); });
				}
				else if (!VisitFisherInformationKernel(location_par,
					[&](auto kernel) { ForEachSampleWeighted(information_ll, kernel); })) {
					NotSupportedForLikelihoodAndApproximation(__func__, approximation_type_local);
				}
			}//end approximation_type_local == "fisher_laplace"
			else if (approximation_type_local == "triangular_kernel_curvature") {
				if (likelihood_type_ == "asymmetric_laplace") {
					FindDeltaMode_TKC_Approx(y_data, y_data_int, location_par);
					double neg_curvature = NegativeHessian_TKC_Approx_AsymLaplace(delta_location_par_);
					ForEachSampleWeighted(information_ll, [&](data_size_t) { return neg_curvature; });
				}
				else {
					NotSupportedForLikelihoodAndApproximation(__func__, approximation_type_local);
				}
			}//end approximation_type_local == "triangular_kernel_curvature"
			else {
				Log::REFatal("CalcInformationLogLik_PerSample: approximation_type '%s' is not supported ", approximation_type_local.c_str());
			}
		}// end CalcInformationLogLik_PerSample

		/*!
		* \brief Calculate the diagonal of the Fisher information (=usually the second derivative of the negative (!) log-likelihood with respect to the location parameter, i.e., the observed FI)
		*			Note: this is only used for 'TestNegLogLikelihoodAdaptiveGHQuadrature()'
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		*/
		inline double CalcDiagInformationLogLikOneSample(double y_data,
			int y_data_int,
			double location_par) const {
			if (approximation_type_ == "laplace") {
				if (NotImplementedForOneSample()) {
					FatalOneSampleNotImplemented(__func__);
					return(0.);
				}
				if (IsEGPDLikelihood() || IsHurdleEGPD()) {
					if (IsHurdleEGPD() && y_data <= 0.) return 0.;
					const auto result = EvaluateEGPD(y_data, location_par);
					return result.status == EGPDEvalStatus::kValid ? -result.d2_eta : std::numeric_limits<double>::quiet_NaN();
				}
				double information = 1.;
				if (!VisitObservedInformationKernel(&y_data, &y_data_int, &location_par,
					[&](auto kernel) { information = kernel(0); })) {
					NotSupportedForLikelihoodAndApproximation(__func__, approximation_type_);
				}
				return(information);
			}//end approximation_type_ == "laplace"
			else if (approximation_type_ == "fisher_laplace") {
				double information = 1.;
				if (!VisitFisherInformationKernel(&location_par,
					[&](auto kernel) { information = kernel(0); })) {
					NotSupportedForLikelihoodAndApproximation(__func__, approximation_type_);
				}
				return(information);
			}//end approximation_type_ == "fisher_laplace"
			else {
				Log::REFatal("CalcDiagInformationLogLikOneSample: approximation_type '%s' is not supported ", approximation_type_.c_str());
				return(1.);
			}
		}// end CalcDiagInformationLogLikOneSample

		inline double SecondDerivNegLogLikBernoulliProbit(int y, double location_par) const {
			if (y == 0) {
				return GPBoost::NegSecondDerivNormalLogCDF(-location_par);// log(1 - Phi(x)) = log(Phi(-x))
			}
			else {
				return GPBoost::NegSecondDerivNormalLogCDF(location_par);
			}
		}

		inline double SecondDerivNegLogLikBinomialProbit(double y, double location_par) const {
			if (y == 0.0) {
				return GPBoost::NegSecondDerivNormalLogCDF(-location_par);// log(1 - Phi(x)) = log(Phi(-x))
			}
			if (y == 1.0) {
				return GPBoost::NegSecondDerivNormalLogCDF(location_par);
			}
			return y * GPBoost::NegSecondDerivNormalLogCDF(location_par) + (1.0 - y) * GPBoost::NegSecondDerivNormalLogCDF(-location_par);
		}

		inline double SecondDerivNegLogLikBernoulliLogit(double location_par) const {
			const double p = GPBoost::sigmoid_stable(location_par);
			return p * (1.0 - p);
			// Alternatice version (less numerically stable)
			//const double exp_loc_i = std::exp(location_par);
			//return (exp_loc_i / ((1. + exp_loc_i) * (1. + exp_loc_i)));
		}

		inline double SecondDerivNegLogLikPoisson(double location_par) const {
			return std::exp(location_par);
		}

		inline double SecondDerivNegLogLikGamma(double y, double location_par) const {
			return (aux_pars_[0] * y * std::exp(-location_par));
		}

		inline double SecondDerivNegLogLikNegBin(int y, double location_par) const {
			const double mu = std::exp(location_par);
			const double mu_plus_r = mu + aux_pars_[0];
			return ((y + aux_pars_[0]) * mu * aux_pars_[0] / (mu_plus_r * mu_plus_r));
		}

		inline double SecondDerivNegLogLikNegBin1(int y, double location_par) const {
			const double mu = std::exp(location_par);
			const double r = mu / aux_pars_[0];
			const double C = GPBoost::digamma(y + r) - GPBoost::digamma(r) - std::log1p(aux_pars_[0]);
			return (-(mu * mu) / (aux_pars_[0] * aux_pars_[0]) * (GPBoost::trigamma(y + r) - GPBoost::trigamma(r)) - (mu / aux_pars_[0]) * C);
		}

		inline double SecondDerivNegLogLikBeta(double y, double location_par) const {
			const double mu = GPBoost::sigmoid_stable_clamped(location_par);
			const double logit_y = std::log(y) - std::log1p(-y);
			const double dig1 = GPBoost::digamma((1.0 - mu) * aux_pars_[0]);
			const double dig2 = GPBoost::digamma(mu * aux_pars_[0]);
			const double tri1 = GPBoost::trigamma((1.0 - mu) * aux_pars_[0]);
			const double tri2 = GPBoost::trigamma(mu * aux_pars_[0]);
			const double h1 = -aux_pars_[0] * aux_pars_[0] * mu * mu * (1.0 - mu) * (1.0 - mu) * (tri1 + tri2);
			const double h2 = aux_pars_[0] * mu * (1.0 - mu) * (1.0 - 2.0 * mu) * (dig1 - dig2 + logit_y);
			return -(h1 + h2);
		}

		inline double SecondDerivNegLogLikGaussian() const {
			return (1 / aux_pars_[0]);
		}

		inline double SecondDerivNegLogLikT(double y, double location_par) const {
			const double res_sq = (y - location_par) * (y - location_par);
			const double nu_sigma2 = aux_pars_[1] * aux_pars_[0] * aux_pars_[0];
			return (-(aux_pars_[1] + 1.) * (res_sq - nu_sigma2) / ((nu_sigma2 + res_sq) * (nu_sigma2 + res_sq)));
		}

		inline double FisherInformationT() const {
			return ((aux_pars_[1] + 1.) / (aux_pars_[1] + 3.) / (aux_pars_[0] * aux_pars_[0]));
		}

		inline void SecondDerivNegLogLikGaussianHeteroscedastic(double y, double location_par, double location_par2,
			double& second_deriv, double& second_deriv2, double& off_diag_second_deriv) const {
			const double sigma2_inv = std::exp(-location_par2);
			const double resid = y - location_par;
			second_deriv = sigma2_inv;
			second_deriv2 = resid * resid * sigma2_inv / 2.;
			off_diag_second_deriv = resid * sigma2_inv;
		}

		inline void FisherInformationGaussianHeteroscedastic(const double location_par_var, double& second_deriv, double& second_deriv2) const {
			second_deriv = std::exp(-location_par_var);
			second_deriv2 = 1 / 2.;
		}

		/*!
		* \brief Fisher information of the heteroscedastic Gaussian log-likelihood wrt the mean only (location_par). Used for
		*		'gaussian_heteroscedastic' where the log-error variance (location_par_var) is a fixed effect and thus not part of the mode / random effect
		*/
		inline double FisherInformationGaussianHeteroscedasticMean(const double location_par_var) const {
			return (std::exp(-location_par_var));
		}

		inline double SecondDerivNegLogLikLogNormal() const {
			return 1 / aux_pars_[0];
		}

		inline double SecondDerivNegLogLikBetaBinomial(double y_ratio, double location_par, double w) {
			if (w <= 0.0) return 0.0;
			const double mu = GPBoost::sigmoid_stable_clamped(location_par);
			const double phi_raw = aux_pars_[0];
			const double phi = (phi_raw > 0.0 && std::isfinite(phi_raw)) ? phi_raw : 1e-16;
			const double a = mu * phi;
			const double b = (1.0 - mu) * phi;
			const double k = y_ratio * w;
			const double Delta = GPBoost::digamma(k + a) - GPBoost::digamma(a)
				- GPBoost::digamma(w - k + b) + GPBoost::digamma(b);
			const double S1 = GPBoost::trigamma(k + a) - GPBoost::trigamma(a);
			const double S2 = GPBoost::trigamma(w - k + b) - GPBoost::trigamma(b);
			const double s = mu * (1.0 - mu);
			return -phi * (s * (1.0 - 2.0 * mu) * Delta + phi * s * s * (S1 + S2));
		}

		inline double SecondDerivNegLogLikGammaZeroInflated(double y, double location_par) const {
			if (y <= 0.) return 0.;
			return aux_pars_[0] * y * std::exp(-location_par);
		}

		inline double SecondDerivNegLogLikZeroCensPowNorm(double y, double location_par) const {
			const double sigma = aux_pars_[0];
			if (y <= 0.0) {
				// Negative second derivative for zeros = - d^2/dmu^2 log Phi(-mu/sigma) = (1/sigma^2) * r * (a0 + r),  r = phi(a0)/Phi(a0), a0 = -mu/sigma
				return (1.0 / (sigma * sigma)) * GPBoost::NegSecondDerivNormalLogCDF(-location_par / sigma);
			}
			else {
				return 1.0 / (sigma * sigma);
			}
		}

		inline double SecondDerivNegLogLikZeroOneCensTransfNorm(double y, double location_par) const {
			const double sigma = aux_pars_[0];
			if (y <= 0.0) {
				return (1.0 / (sigma * sigma)) * GPBoost::NegSecondDerivNormalLogCDF(-location_par / sigma);
			}
			else if (y >= 1.0) {
				const double v = (1.0 - location_par) / sigma;
				return (1.0 / (sigma * sigma)) * GPBoost::NegSecondDerivNormalLogCDF(-v);// r2 * (r2 - v), r2 = phi(v) / (1 - Phi(v))
			}
			else {
				return 1.0 / (sigma * sigma);
			}
		}

		inline double SecondDerivNegLogLikZeroOneCensTransfBeta(double y, double location_par) const {
			const double phi = std::max(aux_pars_[0], 1e-12);
			const double u = std::max(aux_pars_[1], 1e-12);
			return SecondDerivNegLogLikZeroOneCensTransfBeta_at(y, location_par, phi, u);
		}
		inline double SecondDerivNegLogLikZeroOneCensTransfBeta_at(double y, double location_par,
			double phi, double u) const {
			const double eps_mu = 1e-12;
			const double eps_ab = 1e-12;
			const double eps_t = 1e-15;
			const double eps_u = 1e-12;
			const double tinyP = 1e-300;
			if (TwoNumbersAreEqual(y, 0.0) || TwoNumbersAreEqual(y, 1.0)) {
				//Boundaries: build from P, P', P'' as  H = - ( P''/P - (P'/P)^2 )
				const double h = 1e-5 * std::max(1.0, std::abs(location_par));
				const double eta_m = location_par - h, eta_p = location_par + h;
				auto prob_at = [&](double eta_arg) {
					const double mu = GPBoost::sigmoid_stable_clamped(eta_arg);
					const double a = std::max(mu * phi, eps_ab);
					const double b = std::max((1.0 - mu) * phi, eps_ab);
					const double uu = std::max(u, eps_u);
					const double onep2u = 1.0 + 2.0 * uu;
					if (TwoNumbersAreEqual(y, 0.0)) {
						const double t0 = std::min(std::max(uu / onep2u, eps_t), 1.0 - eps_t);
						const double llP = GPBoost::log_beta_cdf(t0, a, b);
						return std::exp(std::max(llP, std::log(tinyP)));
					}
					else {
						const double t1 = std::min(std::max((1.0 + uu) / onep2u, eps_t), 1.0 - eps_t);
						const double llQ = GPBoost::log1m_beta_cdf(t1, a, b);
						return std::exp(std::max(llQ, std::log(tinyP)));
					}
				};
				const double Pm = prob_at(eta_m);
				const double P0 = std::max(prob_at(location_par), tinyP);
				const double Pp = prob_at(eta_p);
				const double dP = (Pp - Pm) / (2.0 * h);
				const double d2P = (Pp - 2.0 * P0 + Pm) / (h * h);
				const double H = -(d2P / P0 - (dP / P0) * (dP / P0));
				if (!std::isfinite(H) || H < 0.0) return 0.0;
				return H;
			}
			else {// Interior: analytic expression			
				const double mu = std::min(std::max(GPBoost::sigmoid_stable_clamped(location_par), eps_mu), 1.0 - eps_mu);
				const double s = mu * (1.0 - mu);
				const double sp = s * (1.0 - 2.0 * mu);
				const double a = std::max(mu * phi, eps_ab);
				const double b = std::max((1.0 - mu) * phi, eps_ab);
				const double c = 1.0 + 2.0 * std::max(u, eps_u);
				double t = (y + u) / c;
				t = std::min(std::max(t, eps_t), 1.0 - eps_t);
				const double G = std::log(t) - std::log1p(-t) - GPBoost::digamma(a) + GPBoost::digamma(b);
				const double psi1a = GPBoost::trigamma(a);
				const double psi1b = GPBoost::trigamma(b);
				const double G_eta = -phi * s * (psi1a + psi1b);
				const double H = -phi * (sp * G + s * G_eta);
				if (!std::isfinite(H) || H < 0.0) return 0.0;
				return H;
			}
		}

		inline double SecondDerivNegLogLikZeroOneCensGamma(const double y, const double location_par) const {
			return SecondDerivNegLogLikZeroOneCensGamma_at(y, location_par, aux_pars_[0], aux_pars_[1]);
		}
		inline double SecondDerivNegLogLikZeroOneCensGamma_at(const double y, const double location_par, const double k, const double xi) const {
			const double tiny = 1e-300;
			const double maxW = 1e12; // cap huge curvature to avoid Inf 
			if (!(k > 0.0) || !std::isfinite(k)) return 0.0;
			const double eta = std::max(std::min(location_par, 700.0), -700.0);
			const double inv_mu = std::exp(-eta);  // = 1/mu
			auto clipW = [&](double W) {
				if (!std::isfinite(W) || W < 0.0) return 0.0;
				if (W > maxW) return maxW;
				return W;
			};
			if (y <= 0.0) {
				if (xi <= 0.0) return 0.0;
				const double x = k * xi * inv_mu; // = k*xi/mu
				if (!(x > 0.0) || !std::isfinite(x)) return 0.0;
				double G = GPBoost::RegLowerGamma(k, x);
				if (!std::isfinite(G)) return 0.0;
				G = std::min(std::max(G, tiny), 1.0 - tiny);
				const double logG = std::log(G);
				const double logp = -x + (k - 1.0) * std::log(x) - std::lgamma(k); // log pdf Gamma(k,1)
				const double Q = std::exp(logp - logG);
				const double H = x * (x - k) * Q + x * x * Q * Q;
				return clipW(H);
			}
			else if (y >= 1.0) {
				const double a = 1.0 + xi;
				if (!(a > 0.0)) return 0.0;
				const double x = k * a * inv_mu; // = k*(1+xi)/mu
				if (!(x > 0.0) || !std::isfinite(x)) return 0.0;
				double G = GPBoost::RegLowerGamma(k, x);
				if (!std::isfinite(G)) return 0.0;
				G = std::min(std::max(G, tiny), 1.0 - tiny);
				const double tail = std::max(1.0 - G, tiny);// tail = 1 - G, in a numerically safe way
				const double logTail = std::log(tail);
				const double logp = -x + (k - 1.0) * std::log(x) - std::lgamma(k);
				const double Q = std::exp(logp - logTail);
				const double H = x * (k - x) * Q + x * x * Q * Q;
				return clipW(H);
			}
			else {
				const double z = y + xi;
				if (!(z > 0.0)) return 0.0;
				const double H = k * z * inv_mu; // = k*z/mu
				return clipW(H);
			}
		}

		inline double FisherInformationOneSampleAsymLaplace() const {
			return (quantile_ * (1. - quantile_) / (aux_pars_[0] * aux_pars_[0]));
		}

		/*!
		* \brief Approximate negative Hessian in triangular kernel curvature approximation
		* \param double delta_location_par Distance of +- delta_location_par around the mode at which the quadratic approximation should have the same log-likelihood difference as (delta_log_like_up_ + delta_log_like_down_) / 2.
		* \return Negative Hessian / curvature
		*/
		inline double NegativeHessian_TKC_Approx_AsymLaplace(double delta_location_par) const {
			CHECK(likelihood_type_ == "asymmetric_laplace");
			//double neg_curvature_up = 2. * (delta_log_like_up_ + sum_first_deriv_ * delta_location_par) / (num_data_ * delta_location_par * delta_location_par);
			//double neg_curvature_down = 2. * (delta_log_like_down_ - sum_first_deriv_ * delta_location_par) / (num_data_ * delta_location_par * delta_location_par);
			//double neg_curvature = (neg_curvature_down + neg_curvature_up) / 2.;
			double neg_curvature = (delta_log_like_up_ + delta_log_like_down_) / (num_data_ * delta_location_par * delta_location_par);
			if (neg_curvature < 1e-10) {//Note: this is either zero or positive, but due to finite precision arithmetic, it can be slightly below 0. sometimes
				neg_curvature = 1e-10;
			}
			return (neg_curvature);
		}

		/*!
		* \brief Auxiliary function for adding a constant to the location parameter = mode of random effects + fixed effects + delta_location_par
		* \param location_par_ptr Location parameter (random plus fixed effects)
		* \param delta_location_par
		* \param[out] location_par_delta Location parameter
		*/
		void AddConstantToLocationPar(const double* location_par_ptr,
			double delta_location_par,
			vec_t& location_par_delta) {
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_data_; ++i) {
				location_par_delta[i] = location_par_ptr[i] + delta_location_par;
			}
		}//end AddConstantToLocationPar

		/*!
		* \brief Auxiliary function for adding a vector to the location parameter = mode of random effects + fixed effects + delta_location_par
		* \param location_par_ptr Location parameter (random plus fixed effects)
		* \param delta_location_par
		* \param[out] location_par_delta Location parameter
		*/
		void AddToLocationPar(const double* location_par_ptr,
			const vec_t& delta_location_par,
			vec_t& location_par_delta) {
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_data_; ++i) {
				location_par_delta[i] = location_par_ptr[i] + delta_location_par[i];
			}
		}//end AddToLocationPar

		/*!
		* \brief Find delta_location_par_ for the triangual kernel curvature approximation
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par_ptr Location parameter (random plus fixed effects)
		*/
		void FindDeltaMode_TKC_Approx(const double* y_data,
			const int* y_data_int,
			const double* location_par_ptr) {
			CHECK(likelihood_type_ == "asymmetric_laplace");
			CHECK(approximation_type_ == "triangular_kernel_curvature" || approximation_type_ == "constant_curvature_manual");
			double ll_mode = LogLikelihood(y_data, y_data_int, location_par_ptr);
			int it = 0;
			if (const_delta_location_par_) {
				CHECK(approximation_type_ == "constant_curvature_manual");
				vec_t location_par_delta(num_data_);
				AddConstantToLocationPar(location_par_ptr, delta_location_par_, location_par_delta);
				delta_log_like_up_ = ll_mode - LogLikelihood(y_data, y_data_int, location_par_delta.data());
				AddConstantToLocationPar(location_par_ptr, -delta_location_par_, location_par_delta);
				delta_log_like_down_ = ll_mode - LogLikelihood(y_data, y_data_int, location_par_delta.data());
			}//end const_delta_location_par_
			else {//!const_delta_location_par_
				CHECK(approximation_type_ == "triangular_kernel_curvature");
				//find delta_location_par_ which minimizes the unexplained variance of the approximation
				delta_location_par_ = 1e-6;
				double lower_limit = 0., upper_limit = 0.1;
				// find upper limit
				double unexpl_variance_up_lim = GoodnessFit_TKC_approx(upper_limit, ll_mode, y_data, y_data_int, location_par_ptr, false);
				//Log::REDebug(" ");
				//Log::REDebug("finding upper limit: it = %d, upper_limit = %g, unexpl_variance_up_lim = %g", it, upper_limit, unexpl_variance_up_lim);//for debugging
				for (it = 0; it < 100; ++it) {
					upper_limit *= 2;
					double unexpl_variance_approx = GoodnessFit_TKC_approx(upper_limit, ll_mode, y_data, y_data_int, location_par_ptr, false);
					//Log::REDebug("it = %d, upper_limit = %g, unexpl_variance_up_lim = %g", it, upper_limit, unexpl_variance_approx);//for debugging
					if (((unexpl_variance_approx < GOODNESS_FIT_MIN_DECREASE_LOG_LIKE_NOT_MET_) && (unexpl_variance_approx >= unexpl_variance_up_lim * 0.999)) ||
						std::isnan(unexpl_variance_approx) || std::isinf(unexpl_variance_approx)) {
						break;
					}
					else {
						unexpl_variance_up_lim = unexpl_variance_approx;
					}
				}
				//Log::REDebug("found upper limit, it = %d, upper_limit = %g", it, upper_limit);//for debugging
				//double unexpl_variance_approx = GoodnessFit_TKC_approx(2 * upper_limit, ll_mode, y_data, y_data_int, location_par_ptr, false);//for debugging
				//Log::REDebug("finding upper limit: it = %d, 2*upper_limit = %g, unexpl_variance_up_lim = %g", it, 2*upper_limit, unexpl_variance_approx);//for debugging
				//Log::REDebug(" ");
				//find minimum using bisection
				for (it = 0; it < 100; ++it) {
					double mid1 = lower_limit + (upper_limit - lower_limit) / 3.;
					double mid2 = lower_limit + 2. * (upper_limit - lower_limit) / 3.;
					double unex_var_mid1 = GoodnessFit_TKC_approx(mid1, ll_mode, y_data, y_data_int, location_par_ptr, false);
					double unex_var_mid2 = GoodnessFit_TKC_approx(mid2, ll_mode, y_data, y_data_int, location_par_ptr, false);
					if (TwoNumbersAreEqual<double>(unex_var_mid1, 1.) && TwoNumbersAreEqual<double>(unex_var_mid2, 1.)) {
						lower_limit = mid2;
					}
					else {
						if (unex_var_mid1 < unex_var_mid2 || std::isnan(unex_var_mid2) || std::isinf(unex_var_mid2)) {
							upper_limit = mid2;
						}
						else {
							lower_limit = mid1;
						}
					}
					//Log::REDebug("find minimum: it = %d, lower_limit = %g, upper_limit = %g, mid1 = %g, mid2 = %g, unex_var_mid1 = %g, unex_var_mid2 = %g",
					//	it, lower_limit, upper_limit, mid1, mid2, unex_var_mid1, unex_var_mid2);//for debugging
					if (std::abs(upper_limit - lower_limit) <= 1e-3 * std::abs(lower_limit)) {
						//Log::REDebug("find minimum: it = %d, lower_limit = %g, upper_limit = %g, mid1 = %g, mid2 = %g, unex_var_mid1 = %g, unex_var_mid2 = %g",
						//	it, lower_limit, upper_limit, mid1, mid2, unex_var_mid1, unex_var_mid2);//for debugging
						break;
					}
				}// end loop
				delta_location_par_ = (upper_limit + lower_limit) / 2.;
				GoodnessFit_TKC_approx(delta_location_par_, ll_mode, y_data, y_data_int, location_par_ptr, true);
				//Log::REDebug("FindDeltaMode_TKC_Approx: it = %d, delta_location_par_ = %g ", it, delta_location_par_);//for debugging
				//Log::REInfo("FindDeltaMode_TKC_Approx: it = %d, delta_location_par_ = %g, delta_log_like_up_ = %g, delta_log_like_down_ = %g",
				//	it, delta_location_par_, delta_log_like_up_, delta_log_like_down_);//for debugging
			}//end !const_delta_location_par_
		}//end FindDeltaMode_TKC_Approx

		double GoodnessFit_TKC_approx(double delta_location_par,
			double ll_mode,
			const double* y_data,
			const int* y_data_int,
			const double* location_par_ptr,
			bool only_calculate_delta_up_down) {
			CHECK(approximation_type_ == "triangular_kernel_curvature");
			vec_t location_par_delta(num_data_);//location parameter = mode of random effects + fixed effects + delta_location_par
			double unexpl_variance_approx = 1.;
			// Difference in log-likelihood when going up and down by delta_location_par
			AddConstantToLocationPar(location_par_ptr, delta_location_par, location_par_delta);
			delta_log_like_up_ = ll_mode - LogLikelihood(y_data, y_data_int, location_par_delta.data());
			AddConstantToLocationPar(location_par_ptr, -delta_location_par, location_par_delta);
			delta_log_like_down_ = ll_mode - LogLikelihood(y_data, y_data_int, location_par_delta.data());
			if (!only_calculate_delta_up_down) {
				if (delta_log_like_up_ < TKC_MIN_DECREASE_LOG_LIKE_ || delta_log_like_down_ < TKC_MIN_DECREASE_LOG_LIKE_) {
					unexpl_variance_approx = GOODNESS_FIT_MIN_DECREASE_LOG_LIKE_NOT_MET_;
				}
				else {
					// Difference in log-likelihood when going up and down by 0.5 * delta_location_par
					AddConstantToLocationPar(location_par_ptr, delta_location_par / 2., location_par_delta);
					double delta_log_like_up_half = ll_mode - LogLikelihood(y_data, y_data_int, location_par_delta.data());
					AddConstantToLocationPar(location_par_ptr, -delta_location_par / 2., location_par_delta);
					double delta_log_like_down_half = ll_mode - LogLikelihood(y_data, y_data_int, location_par_delta.data());
					// Difference in approximate quadratic log-likelihood when going up and down by +/- 1/0.5 * delta_location_par
					double neg_curvature = NegativeHessian_TKC_Approx_AsymLaplace(delta_location_par);
					double delta_ll_approx_up = Diff_TKC_Approx_LocationParPlusDelta(-neg_curvature, delta_location_par);
					double delta_ll_approx_up_half = Diff_TKC_Approx_LocationParPlusDelta(-neg_curvature, delta_location_par / 2.);
					double delta_ll_approx_down = Diff_TKC_Approx_LocationParPlusDelta(-neg_curvature, -delta_location_par);
					double delta_ll_approx_down_half = Diff_TKC_Approx_LocationParPlusDelta(-neg_curvature, -delta_location_par / 2.);
					// Difference between correct and approximate log-likelihood
					double delta_log_like_mean = (delta_log_like_up_ + delta_log_like_up_half + delta_log_like_down_ + delta_log_like_down_half) / 4.;
					double SS_res = std::pow(delta_log_like_up_ - delta_ll_approx_up, 2) + std::pow(delta_log_like_up_half - delta_ll_approx_up_half, 2) +
						std::pow(delta_log_like_down_ - delta_ll_approx_down, 2) + std::pow(delta_log_like_down_half - delta_ll_approx_down_half, 2);
					double SS_tot = std::pow(delta_log_like_up_ - delta_log_like_mean, 2) + std::pow(delta_log_like_up_half - delta_log_like_mean, 2) +
						std::pow(delta_log_like_down_ - delta_log_like_mean, 2) + std::pow(delta_log_like_down_half - delta_log_like_mean, 2);
					unexpl_variance_approx = SS_res / SS_tot;
				}
			}//end !only_calculate_delta_up_down
			return(unexpl_variance_approx);
		}//end GoodnessFit_TKC_approx

		/*!
		* \brief Calculate ll_approx(location_par) - ll_approx(location_par + delta_location_par) where ll_approx() is a quadratic approximation with constant curvature
		* \param curvature Curvature (- approximate Hessian)
		* \param delta_location_par step size by which the location_par is increased
		* \return ll_approx_diff
		*/
		double Diff_TKC_Approx_LocationParPlusDelta(double curvature,
			double delta_location_par) {
			return(-(sum_first_deriv_ * delta_location_par + num_data_ * delta_location_par * delta_location_par * curvature / 2.));
		}//end Diff_TKC_Approx_LocationParPlusDelta

		/*!
		* \brief Calculate the first derivative of the diagonal of the Fisher information wrt the location parameter aggregated per random effect.
		*			This is usually the negative third derivative of the log-likelihood wrt the location parameter.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param[out] deriv_information_diag_loc_par First derivative of the diagonal of the Fisher information wrt the location parameter
		* \param[out] deriv_information_diag_loc_par_data_scale First derivative of the diagonal of the Fisher information wrt the location parameter on the data-scale (only used if use_random_effects_indices_of_data_)
		*/
		void CalcFirstDerivInformationLocPar(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			vec_t& deriv_information_diag_loc_par,
			vec_t& deriv_information_diag_loc_par_data_scale) {
			CHECK(grad_information_wrt_mode_non_zero_);
			deriv_information_diag_loc_par = vec_t(dim_mode_per_set_re_);
			if (use_random_effects_indices_of_data_) {
				deriv_information_diag_loc_par_data_scale = vec_t(num_data_);
				CalcFirstDerivInformationLocPar_PerSample(y_data, y_data_int, location_par, deriv_information_diag_loc_par_data_scale);
				CalcZtVGivenIndices(num_data_, dim_mode_per_set_re_, random_effects_indices_of_data_, deriv_information_diag_loc_par_data_scale.data(), deriv_information_diag_loc_par.data(), true);
			}
			else {
				CalcFirstDerivInformationLocPar_PerSample(y_data, y_data_int, location_par, deriv_information_diag_loc_par);
			}
		}//end CalcFirstDerivInformationLocPar

		/*!
		* \brief Calculate the first derivative of the diagonal of the Fisher information wrt the location parameter per sample.
		*			This is usually the negative third derivative of the log-likelihood wrt the location parameter.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param[out] deriv_information_diag_loc_par First derivative of the diagonal of the Fisher information wrt the location parameter
		*/
		void CalcFirstDerivInformationLocPar_PerSample(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			vec_t& deriv_information_diag_loc_par) {
			if (approximation_type_ == "laplace") {
				if (likelihood_type_ == "bernoulli_probit") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double x = location_par[i];
						if (y_data_int[i] == 0) {
							deriv_information_diag_loc_par[i] = w * GPBoost::ThirdDerivNormalLogCDF(-x);// log(1 - Phi(x)) = log(Phi(-x))
						}
						else {
							deriv_information_diag_loc_par[i] = -w * GPBoost::ThirdDerivNormalLogCDF(x);
						}
					}
				}
				else if (likelihood_type_ == "bernoulli_logit" || likelihood_type_ == "binomial_logit" || likelihood_type_ == "quasi_bernoulli_logit") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double p = GPBoost::sigmoid_stable(location_par[i]);
						deriv_information_diag_loc_par[i] = w * (-p * (1.0 - p) * (2.0 * p - 1.0));
						// Alternatice version (less numerically stable)
						//const double exp_loc_i = std::exp(location_par[i]);
						//deriv_information_diag_loc_par[i] = w * exp_loc_i * (1. - exp_loc_i) / std::pow(1 + exp_loc_i, 3);

					}
				}
				else if (likelihood_type_ == "binomial_probit" || likelihood_type_ == "quasi_bernoulli_probit") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double x = location_par[i];
						if (y_data[i] == 0.) {
							deriv_information_diag_loc_par[i] = w * GPBoost::ThirdDerivNormalLogCDF(-x);// log(1 - Phi(x)) = log(Phi(-x))
						}
						else if (y_data[i] == 1.) {
							deriv_information_diag_loc_par[i] = -w * GPBoost::ThirdDerivNormalLogCDF(x);
						}
						else {
							deriv_information_diag_loc_par[i] = w * (-y_data[i] * GPBoost::ThirdDerivNormalLogCDF(x) +
								(1.0 - y_data[i]) * GPBoost::ThirdDerivNormalLogCDF(-x));
						}
					}
				}
				else if (likelihood_type_ == "poisson") {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return std::exp(location_par[i]); });
				}
				else if (likelihood_type_ == "zero_inflated_poisson") {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return DerivInformationLocParZeroInflatedPoisson(y_data_int[i], location_par[i]); });
				}
				else if (likelihood_type_ == "zero_inflated_negative_binomial" || likelihood_type_ == "zero_inflated_negative_binomial_1") {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return DerivInformationLocParZeroInflatedNegBinFamily(y_data_int[i], location_par[i]); });
				}
				else if (likelihood_type_ == "gamma") {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return -aux_pars_[0] * y_data[i] * std::exp(-location_par[i]); });
				}
				else if (IsTweedie()) {
					const double p = GetTweediePower();
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kDerivInformationEta, y_data[i], location_par[i], TweedieLogDispersion(location_par, i), p); });
				}
				else if (IsEGPDLikelihood() || IsHurdleEGPD()) {
					const bool hurdle = IsHurdleEGPD();
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.;
						if (w == 0. || (hurdle && y_data[i] <= 0.)) deriv_information_diag_loc_par[i] = 0.;
						else {
							const auto result = EvaluateEGPD(y_data[i], location_par[i]);
							deriv_information_diag_loc_par[i] = result.status == EGPDEvalStatus::kValid ? -w * result.d3_eta : std::numeric_limits<double>::quiet_NaN();
						}
					}
				}
				else if (likelihood_type_ == "negative_binomial") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double mu = std::exp(location_par[i]);
						const double mu_plus_r = mu + aux_pars_[0];
						deriv_information_diag_loc_par[i] = w * -(y_data_int[i] + aux_pars_[0]) * mu * aux_pars_[0] * (mu - aux_pars_[0]) / (mu_plus_r * mu_plus_r * mu_plus_r);
					}
				}
				else if (likelihood_type_ == "negative_binomial_1") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double mu = std::exp(location_par[i]);
						const double r = mu / aux_pars_[0];
						const double dig_diff = GPBoost::digamma(y_data_int[i] + r) - GPBoost::digamma(r);
						const double tri_diff = GPBoost::trigamma(y_data_int[i] + r) - GPBoost::trigamma(r);
						const double tet_diff = GPBoost::tetragamma(y_data_int[i] + r) - GPBoost::tetragamma(r);
						const double C = dig_diff - std::log1p(aux_pars_[0]);
						deriv_information_diag_loc_par[i] = w * (-3.0 * r * r * tri_diff - r * r * r * tet_diff - r * C);
					}
				}
				else if (likelihood_type_ == "beta") {
					const double phi_raw = aux_pars_[0];
					const double phi = (phi_raw > 0.0 && std::isfinite(phi_raw)) ? phi_raw : 1e-16;
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double mu = GPBoost::sigmoid_stable_clamped(location_par[i]);
						const double d = mu * (1.0 - mu);
						const double y = y_data[i];
						const double logit_y = std::log(y) - std::log1p(-y);
						const double dig1 = GPBoost::digamma((1.0 - mu) * phi);
						const double dig2 = GPBoost::digamma(mu * phi);
						const double tri1 = GPBoost::trigamma((1.0 - mu) * phi);
						const double tri2 = GPBoost::trigamma(mu * phi);
						const double tet1 = GPBoost::tetragamma((1.0 - mu) * phi);
						const double tet2 = GPBoost::tetragamma(mu * phi);
						const double C = dig1 - dig2 + logit_y;
						const double S = tri1 + tri2;
						const double Dlt = tet2 - tet1;
						const double term_trigam = 3.0 * phi * phi * d * d * (1.0 - 2.0 * mu) * S;
						const double term_tetragam = phi * phi * phi * d * d * d * Dlt;
						const double gp = d * ((1.0 - 2.0 * mu) * (1.0 - 2.0 * mu) - 2.0 * d);
						const double term_jacob = -phi * gp * C;
						deriv_information_diag_loc_par[i] = w * (term_trigam + term_tetragam + term_jacob);
					}
				}
				else if (likelihood_type_ == "t") {
					double nu_sigma2 = aux_pars_[1] * aux_pars_[0] * aux_pars_[0];
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double res = y_data[i] - location_par[i];
						const double res_sq = res * res;
						const double denom = nu_sigma2 + res_sq;
						deriv_information_diag_loc_par[i] = w * -2. * (aux_pars_[1] + 1.) * (res_sq - 3. * nu_sigma2) * res / (denom * denom * denom);
					}
				}
				else if (IsGaussianLikelihood() || likelihood_type_ == "lognormal" || likelihood_type_ == "hurdle_lognormal") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						deriv_information_diag_loc_par[i] = 0.;
					}
				}
				else if (IsHurdleRegression()) {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return HurdleRegression_dJetadEta(y_data[i], location_par[i]); });
				}
				else if (IsZeroInflatedCountRegression()) {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t iz = 0; iz < num_data_; ++iz) {
						const double wz = has_weights_ ? weights_[iz] : 1.0;
						ZICountRegQuant o; ZICountRegressionQuantities(y_data_int[iz], location_par[iz], location_par[iz + num_data_], o);
						deriv_information_diag_loc_par[iz] = wz * o.dJetadEta;
					}
				}
				else if (likelihood_type_ == "beta_binomial") {
					CHECK(has_weights_);
					const double phi_raw = aux_pars_[0];
					const double phi = (phi_raw > 0.0 && std::isfinite(phi_raw)) ? phi_raw : 1e-16;
#pragma omp parallel for schedule(static)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = weights_[i];
						if (!(w > 0.0) || !std::isfinite(w)) {
							deriv_information_diag_loc_par[i] = 0.0;
						}
						else {
							const double mu = GPBoost::sigmoid_stable_clamped(location_par[i]);
							const double s = mu * (1.0 - mu);
							const double a = mu * phi;
							const double b = (1.0 - mu) * phi;
							const double k = y_data[i] * w;
							const double Delta = GPBoost::digamma(k + a) - GPBoost::digamma(a) - GPBoost::digamma(w - k + b) + GPBoost::digamma(b);
							const double S1 = GPBoost::trigamma(k + a) - GPBoost::trigamma(a);
							const double S2 = GPBoost::trigamma(w - k + b) - GPBoost::trigamma(b);
							const double T1 = GPBoost::tetragamma(k + a) - GPBoost::tetragamma(a);
							const double T2 = GPBoost::tetragamma(w - k + b) - GPBoost::tetragamma(b);
							deriv_information_diag_loc_par[i] = -(phi * s * (1.0 - 6.0 * mu + 6.0 * mu * mu) * Delta
								+ 3.0 * phi * phi * s * s * (1.0 - 2.0 * mu) * (S1 + S2) + phi * phi * phi * s * s * s * (T1 - T2));
						}
					}
				} // end "beta_binomial"
				else if (likelihood_type_ == "hurdle_gamma") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						if (y_data[i] <= 0.0) {
							deriv_information_diag_loc_par[i] = 0.0;
						}
						else {
							deriv_information_diag_loc_par[i] = w * -aux_pars_[0] * y_data[i] * std::exp(-location_par[i]);
						}
					}
				}//end "hurdle_gamma"
				else if (likelihood_type_ == "zero_censored_power_transformed_normal") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double sigma = aux_pars_[0];
						const double mu = location_par[i];
						if (y_data[i] <= 0.0) {
							// info(mu) = (1/sigma^2) * r * (a0 + r),  a0 = -mu/sigma, r = phi(a0)/Phi(a0)
							// d/dmu info(mu) = (r/sigma^3) * ( (a0 + r)*(a0 + 2r) - 1 ) = (d^3/da0^3 log Phi(a0)) / sigma^3
							deriv_information_diag_loc_par[i] = w * GPBoost::ThirdDerivNormalLogCDF(-mu / sigma) / (sigma * sigma * sigma);
						}
						else {
							deriv_information_diag_loc_par[i] = 0.0;
						}
					}
				}//end "zero_censored_power_transformed_normal"
				else if (IsZeroCensPowNormHetero()) {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return DerivInformationZeroCensPowNormHetero(y_data[i], location_par[i], location_par[i + num_data_]); });
				}//end "zero_censored_power_transformed_normal_heteroscedastic"
				else if (IsGammaVaryingShape()) {
					const data_size_t off_s = ShapeBlockOffset();
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return DerivInformationGammaVarShape(y_data[i], location_par[i], location_par[i + off_s]); });
				}//end gamma varying shape variants
				else if (IsZeroCensShiftedGamma()) {
					const bool varying_shape = IsZeroCensShiftedGammaVaryingShape();
					const double k_const = varying_shape ? 0. : aux_pars_[0];
					const double xi = varying_shape ? aux_pars_[0] : aux_pars_[1];
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) {
						const double k = varying_shape ? ZeroCensGammaVarShapeShape(location_par[i + num_data_]) : k_const;
						return DerivInformationZeroCensGamma_at(y_data[i], location_par[i], k, xi); });
				}//end zero-censored shifted gamma variants
				else if (likelihood_type_ == "zoctn") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double s = aux_pars_[0]; // sigma
						const double mu = location_par[i];
						if (y_data[i] <= 0.0) {
							// info(mu) = (1/s^2) * r * (a0 + r),  a0 = -mu/s, r = phi(a0)/Phi(a0)
							// d/dmu info(mu) = (r/s^3) * ( (a0 + r)*(a0 + 2r) - 1 ) = (d^3/da0^3 log Phi(a0)) / s^3
							deriv_information_diag_loc_par[i] = w * GPBoost::ThirdDerivNormalLogCDF(-mu / s) / (s * s * s);
						}
						else if (y_data[i] >= 1.0) {
							// info(mu) = (1/s^2) * r2 * (r2 - v),  v = (1-mu)/s, r2 = phi(v)/(1-Phi(v))
							// d/dmu info(mu) = (r2/s^3) * (1 - v^2 + 3*v*r2 - 2*r2^2) = -(d^3/dx^3 log Phi(x) at x = -v) / s^3
							const double v = (1.0 - mu) / s;
							deriv_information_diag_loc_par[i] = -w * GPBoost::ThirdDerivNormalLogCDF(-v) / (s * s * s);
						}
						else {
							deriv_information_diag_loc_par[i] = 0.0;// 0 < y < 1: info(mu) = 1/s^2 (constant in mu) -> derivative 0
						}
					}
				}//end "zoctn"
				else if (likelihood_type_ == "zero_one_censored_transformed_beta") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double yi = y_data[i];
						const double eta = location_par[i];
						const double h = 1e-4; // numeric derivative
						const double Hm = SecondDerivNegLogLikZeroOneCensTransfBeta(yi, eta - h);
						const double Hp = SecondDerivNegLogLikZeroOneCensTransfBeta(yi, eta + h);
						const double dI = (Hp - Hm) / (2.0 * h);
						deriv_information_diag_loc_par[i] = w * dI;
					}
				}//end "zero_one_censored_transformed_beta"
				else if (likelihood_type_ == "zero_one_censored_shifted_gamma") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double yi = y_data[i];
						const double eta = location_par[i];
						const double k = aux_pars_[0];
						const double xi = aux_pars_[1];
						const double mu = std::exp(eta);                  // dmu/deta = mu
						const double tiny = 1e-300;
						if (yi <= 0.0) {
							if (xi <= 0.0) {
								deriv_information_diag_loc_par[i] = 0.0;
							}
							else {
								const double a = xi;
								const double t = std::max(tiny, (k * a) / std::max(mu, 1e-12));
								const double G = std::max(GPBoost::RegLowerGamma(k, t), tiny);
								// p = Gamma(k,1) pdf at t
								const double p = std::exp(-t + (k - 1.0) * std::log(t) - std::lgamma(k));
								const double Q = p / G;                         // lower-tail ratio
								const double Qprime = Q * ((k - 1.0) / t - 1.0) - (Q * Q); // dQ/dt for Q=p/G
								// dI/dt (lower mass)
								const double dIdt = (2.0 * t - k) * Q + 2.0 * t * Q * Q + Qprime * (t * (t - k) + 2.0 * t * t * Q);
								const double dIdmu = -(a * k / (mu * mu)) * dIdt;  // dt/dmu = -(k*a)/mu^2
								deriv_information_diag_loc_par[i] = w * (mu * dIdmu); // dI/deta = mu * dI/dmu
							}
						}
						else if (yi >= 1.0) {
							const double a = 1.0 + xi;
							const double t = std::max(tiny, (k * a) / std::max(mu, 1e-12));
							const double G = GPBoost::RegLowerGamma(k, t);
							const double H = std::max(1.0 - G, tiny);
							const double p = std::exp(-t + (k - 1.0) * std::log(t) - std::lgamma(k));
							const double Q = p / H;                           // upper-tail ratio
							const double Qprime = Q * ((k - 1.0) / t - 1.0) + (Q * Q); // dQ/dt for Q=p/H
							// dI/dt (upper mass)
							const double dIdt = (k - 2.0 * t) * Q + 2.0 * t * Q * Q + Qprime * (t * (k - t) + 2.0 * t * t * Q);
							const double dIdmu = -(a * k / (mu * mu)) * dIdt;  // dt/dmu = -(k*a)/mu^2
							deriv_information_diag_loc_par[i] = w * (mu * dIdmu); // dI/deta
						}
						else {// interior: I(eta) = k * z / mu  => dI/dmu = -k*z/mu^2  => dI/deta = -k*z/mu							
							const double z = yi + xi;
							deriv_information_diag_loc_par[i] = w * (-(k * z) / std::max(mu, 1e-12));
						}
					}
				} // end "zero_one_censored_shifted_gamma"
				else {
					NotSupportedForLikelihoodAndApproximation(__func__, approximation_type_);
				}
			}//end approximation_type_ == "laplace"
			else if (approximation_type_ == "fisher_laplace") {
				if (likelihood_type_ == "bernoulli_logit" || likelihood_type_ == "binomial_logit") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						const double p = GPBoost::sigmoid_stable(location_par[i]);
						deriv_information_diag_loc_par[i] = w * (-p * (1.0 - p) * (2.0 * p - 1.0));
						// Alternatice version (less numerically stable)
						//const double exp_loc_i = std::exp(location_par[i]);
						//deriv_information_diag_loc_par[i] = w * exp_loc_i * (1. - exp_loc_i) / std::pow(1 + exp_loc_i, 3);

					}
				}
				else if (likelihood_type_ == "poisson") {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return std::exp(location_par[i]); });
				}
				else if (likelihood_type_ == "t") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						deriv_information_diag_loc_par[i] = 0.;
					}
				}
				else if (IsGaussianLikelihood() || likelihood_type_ == "lognormal" || likelihood_type_ == "asymmetric_laplace") {
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						deriv_information_diag_loc_par[i] = 0.;
					}
				}
				else if (IsGaussianHeteroscedastic()) {
					ForEachSampleWeighted(deriv_information_diag_loc_par, [&](data_size_t i) { return -std::exp(-location_par[i + num_data_]); });
				}
					else if (IsZeroInflatedCount()) {
						// d Fisher / d eta by central differences (the Fisher information is a smooth function of eta = log mu).
						const int kind = ZICountBaseKind();
						const bool reg = IsZeroInflatedCountRegression();
						const double pi_const = reg ? 0. : ZICountConstantP0();
						const double h = 1e-5;
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
						for (data_size_t i = 0; i < num_data_; ++i) {
							const double w = has_weights_ ? weights_[i] : 1.0;
							const double eta = location_par[i];
							const double pi = reg ? GPBoost::sigmoid_stable(location_par[i + num_data_]) : pi_const;
							ZICountZeroMass zp, zm;
							const double mup = std::exp(eta + h), mum = std::exp(eta - h);
							FillZeroMassZICountKind(mup, zp, kind); FillZeroMassZICountKind(mum, zm, kind);
							deriv_information_diag_loc_par[i] = w * (ZICountFisherInfoEta(mup, pi, zp, kind) - ZICountFisherInfoEta(mum, pi, zm, kind)) / (2. * h);
						}
					}
				else {
					NotSupportedForLikelihoodAndApproximation(__func__, approximation_type_);
				}
			}// end approximation_type_ == "fisher_laplace"
			else if (approximation_type_ == "triangular_kernel_curvature" || approximation_type_ == "constant_curvature_manual") {
				if (likelihood_type_ == "asymmetric_laplace") {
					double denom = num_data_ * delta_location_par_ * delta_location_par_;
					const double* first_deriv_ptr = use_random_effects_indices_of_data_ ? first_deriv_ll_data_scale_.data() : first_deriv_ll_.data();
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
					for (data_size_t i = 0; i < num_data_; ++i) {
						const double w = has_weights_ ? weights_[i] : 1.0;
						deriv_information_diag_loc_par[i] = w * (2 * first_deriv_ptr[i] / w -
							FirstDerivLogLikAsymLaplace(y_data[i], location_par[i] + delta_location_par_) -
							FirstDerivLogLikAsymLaplace(y_data[i], location_par[i] - delta_location_par_)) / denom;
					}
				}//end asymmetric_laplace
			}//end approximation_type_ == "triangular_kernel_curvature"
			else {
				Log::REFatal("CalcFirstDerivInformationLocPar_PerSample: approximation_type '%s' is not supported ", approximation_type_.c_str());
			}
			first_deriv_information_loc_par_caluclated_ = true;
		}//end CalcFirstDerivInformationLocPar_PerSample

		/*!
		* \brief Calculates the gradient of the negative log-likelihood with respect to the
		*       additional parameters of the likelihood (e.g., shape for gamma). The gradient is usually calculated on the log-scale.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param[out] grad Gradient
		*/
		void CalcGradNegLogLikAuxPars(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			double* grad);

		/*!
		* \brief Calculates (i) the second derivative of the log-likelihood wrt the location parameter and an additional parameter (aux_pars_) of the likelihood
		*			and (ii) the first derivative of the diagonal of the Fisher information of the likelihood wrt an additional parameter (aux_pars_) of the likelihood.
		*			The latter (ii) is ususally negative third derivative of the log-likelihood wrt twice the location parameter and an additional parameter of the likelihood.
		*			The gradient wrt to the additional parameter (aux_pars_) is usually calculated on the log-scale.
		* \param y_data Response variable data if response variable is continuous
		* \param y_data_int Response variable data if response variable is integer-valued
		* \param location_par Location parameter (random plus fixed effects)
		* \param ind_aux_par Index of aux_pars_ wrt which the gradient is calculated (currently no used as there is only one)
		* \param[out] second_deriv_loc_aux_par Second derivative of the log-likelihood wrt the location parameter and an additional parameter of the likelihood
		* \param[out] deriv_information_aux_par First derivative of the diagonal of the Fisher information of the likelihood wrt an additional parameter of the likelihood
		*/
		void CalcSecondDerivLogLikFirstDerivInformationAuxPar(const double* y_data,
			const int* y_data_int,
			const double* location_par,
			int ind_aux_par,
			double* second_deriv_loc_aux_par,
			double* deriv_information_aux_par) const;

		/*!
		* \brief Calculate the mean of the likelihood conditional on the (predicted) latent variable
		*           Used for adaptive Gauss-Hermite quadrature for the prediction of the response variable ('RespMeanAdaptiveGHQuadrature')
		*/
		inline double CondMeanLikelihood(const double value) const;

		/*!
		* \brief Calculate the first derivative of the logarithm of the mean of the likelihood conditional on the (predicted) latent variable
		*           Used for adaptive Gauss-Hermite quadrature for the prediction of the response variable
		*/
		inline double FirstDerivLogCondMeanLikelihood(const double value) const;

		/*!
		* \brief Calculate the second derivative of the logarithm of the mean of the likelihood conditional on the (predicted) latent variable
		*           Used for adaptive Gauss-Hermite quadrature for the prediction of the response variable
		*/
		inline double SecondDerivLogCondMeanLikelihood(const double value) const;

		/*!
		* \brief Calculate the variance of the likelihood conditional on the (predicted) latent variable
		*           Used for adaptive Gauss-Hermite quadrature for the prediction of the response variable
		*/
		inline double CondVarLikelihood(const double value) const;

		/*!
		* \brief Calculate the first derivative of the logarithm of the variance of the likelihood conditional on the (predicted) latent variable
		*           Used for adaptive Gauss-Hermite quadrature for the prediction of the response variable
		*/
		inline double FirstDerivLogCondVarLikelihood(const double value) const;

		/*!
		* \brief Calculate the second derivative of the logarithm of the variance of the likelihood conditional on the (predicted) latent variable
		*           Used for adaptive Gauss-Hermite quadrature for the prediction of the response variable
		*/
		inline double SecondDerivLogCondVarLikelihood(const double value) const;

		// Gauss-Hermite quadrature for computing E[f(Z)] with Z~N(0,1): 
		//		E[f(Z)] = (1/sqrt(pi)) * sum_j w_j * f(sqrt(2) * x_j), F(Z) = (max(0, m + s * Z))^lambda
		//		This is used for the prediction of the response variable
		inline double TruncPowerNormalMomentGH(const double m, const double s, const double lambda) const;

		// Gauss-Hermite quadrature for likelihood == "zoctn"
		//		This is used for the prediction of the response variable
		inline double ZeroOneCensTransNormalMomentGH(const double m, const double s, bool second_moment) const;

		inline double XB_FirstMoment_(double mu, double phi, double u) const;

		inline double XB_SecondMoment_(double mu, double phi, double u) const;

		inline void ZOCG_MomentsGivenEta_(const double eta,
			const double k,
			const double xi,
			double& Ey,
			double& Ey2,
			const bool need_second) const;

		/*!
		* \brief Conditional mean and second moment of one observation of a zero-censored shifted gamma likelihood given the
		*		location parameter eta, i.e. of Y = max(Z - xi, 0) with Z ~ Gamma(k, exp(eta) / k)
		* \param eta Location parameter
		* \param k Shape
		* \param xi Shift
		* \param[out] Ey Conditional mean
		* \param[out] Ey2 Conditional second moment (only calculated if need_second)
		* \param need_second If true, the second moment is calculated as well
		*/
		inline void ZCG_MomentsGivenEta_(const double eta,
			const double k,
			const double xi,
			double& Ey,
			double& Ey2,
			const bool need_second) const;

		/*!
		* \brief Do Cholesky decomposition
		* \param[out] chol_fact Cholesky factor
		* \param psi Matrix for which the Cholesky decomposition should be done
		*/
		template <class T_chol_1>
		void CheckCholeskyFactorization(const T_chol_1& chol_fact, const char* caller) const {
			if (chol_fact.info() != Eigen::Success) {
				Log::REFatal("%s: Cholesky factorization failed because the matrix is not positive definite or contains non-finite values ", caller);
			}
		}

		template <class T_mat_1, typename std::enable_if <std::is_same<sp_mat_t, T_mat_1>::value ||
			std::is_same<sp_mat_rm_t, T_mat_1>::value>::type* = nullptr >
		void CalcChol(T_chol& chol_fact, const T_mat_1& psi, bool& chol_fact_pattern_analyzed) {
			TryCalcChol<T_mat_1>(chol_fact, psi, chol_fact_pattern_analyzed);
			CheckCholeskyFactorization(chol_fact, "CalcChol");
		}
		template <class T_mat_1, typename std::enable_if <std::is_same<den_mat_t, T_mat_1>::value>::type* = nullptr  >
		void CalcChol(T_chol& chol_fact, const T_mat_1& psi, bool& chol_fact_pattern_analyzed) {
			TryCalcChol<T_mat_1>(chol_fact, psi, chol_fact_pattern_analyzed);
			CheckCholeskyFactorization(chol_fact, "CalcChol");
		}

		/*!
		* \brief Cholesky factorization as in 'CalcChol', but a failure is reported by the return value instead of an error
		* \return False if the factorization has failed (the matrix is not positive definite or contains non-finite values)
		*/
		template <class T_mat_1, typename std::enable_if <std::is_same<sp_mat_t, T_mat_1>::value ||
			std::is_same<sp_mat_rm_t, T_mat_1>::value>::type* = nullptr >
		bool TryCalcChol(T_chol& chol_fact, const T_mat_1& psi, bool& chol_fact_pattern_analyzed) {
			if (!chol_fact_pattern_analyzed) {
				GPB_PHASE_TIMER("sparse_chol_analyze");
				chol_fact.analyzePattern(psi);
				chol_fact_pattern_analyzed = true;
			}
			GPB_EXPORT_SPARSE_MATRIX("sparse_chol_likelihood", psi);
			GPB_PHASE_TIMER("sparse_chol_factorize");
			chol_fact.factorize(psi);
			return chol_fact.info() == Eigen::Success;
		}
		template <class T_mat_1, typename std::enable_if <std::is_same<den_mat_t, T_mat_1>::value>::type* = nullptr  >
		bool TryCalcChol(T_chol& chol_fact, const T_mat_1& psi, bool&) {
			chol_fact.compute(psi);
			return chol_fact.info() == Eigen::Success;
		}

		// Initialize location parameter of log-likelihood for calculation of approx. marginal log-likelihood (objective function)
		/*!
		* \brief Auxiliary function for initializinh the location parameter = mode of random effects + fixed effects
		* \param fixed_effects Fixed effects component of location parameter
		* \param[out] location_par Locatioon parameter (used only if use_random_effects_indices_of_data_)
		* \param[out] location_par_ptr Pointer to location parameter
		*/
		void InitializeLocationPar(const double* fixed_effects,
			vec_t& location_par,
			double** location_par_ptr) {
			if (use_random_effects_indices_of_data_ || fixed_effects != nullptr) {
				location_par = vec_t(dim_location_par_);// if !use_random_effects_indices_of_data_ && fixed_effects == nullptr, then location_par is not used and *location_par_ptr = mode_.data()
			}
			UpdateLocationParNewMode(mode_, fixed_effects, location_par, location_par_ptr);
		}// end InitializeLocationPar

		/*!
		* \brief Auxiliary function for updating the location parameter = Z*mode + fixed_effects with a new mode
		* \param mode Mode
		* \param fixed_effects Fixed effects component of location parameter
		* \param[out] location_par Location parameter
		* \param[out] location_par_ptr Pointer to location parameter
		*/
		void UpdateLocationParNewMode(vec_t& mode,
			const double* fixed_effects,
			vec_t& location_par,
			double** location_par_ptr) {
			if (num_sets_fixed_effects_ > num_sets_re_ && fixed_effects == nullptr) {
				Log::REFatal("UpdateLocationParNewMode: No fixed effects (covariates and / or tree-boosting scores) are provided for likelihood = '%s'. "
					"This likelihood requires a fixed effects term (e.g., covariates 'X' and / or the GPBoost tree-boosting algorithm) ",
					likelihood_type_.c_str());
			}
			if (use_random_effects_indices_of_data_) {
				for (int igp = 0; igp < num_sets_re_; ++igp) {
					if (fixed_effects == nullptr) {
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							location_par[i + igp * num_data_] = mode[random_effects_indices_of_data_[i] + igp * dim_mode_per_set_re_];
						}
					}
					else {
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							location_par[i + igp * num_data_] = mode[random_effects_indices_of_data_[i] + igp * dim_mode_per_set_re_] + fixed_effects[i + igp * num_data_];
						}
					}
				}
				// Additional location parameter blocks that are related to fixed effects only (no random effect / GP), e.g., the log-error variance for 'gaussian_heteroscedastic'
				for (int igp = num_sets_re_; igp < num_sets_fixed_effects_; ++igp) {
#pragma omp parallel for schedule(static)
					for (data_size_t i = 0; i < num_data_; ++i) {
						location_par[i + igp * num_data_] = fixed_effects[i + igp * num_data_];
					}
				}
				*location_par_ptr = location_par.data();
			}//end use_random_effects_indices_of_data_
			else if (use_Z_) {
				CHECK(num_sets_re_ == 1);// not yet implemented otherwise
				if (num_sets_fixed_effects_ > num_sets_re_) {
					// location_par needs to hold additional fixed-effects-only blocks, so it cannot be auto-resized
					// to just num_data_ via assignment below (as is done in the simple case)
					location_par = vec_t(num_sets_fixed_effects_ * num_data_);
					location_par.segment(0, num_data_) = (*Zt_).transpose() * mode;
				}
				else {
					location_par = (*Zt_).transpose() * mode;//location parameter = mode of random effects + fixed effects
				}
				if (fixed_effects != nullptr) {
#pragma omp parallel for schedule(static)
					for (data_size_t i = 0; i < num_data_; ++i) {
						location_par[i] += fixed_effects[i];
					}
				}
				// Additional location parameter blocks that are related to fixed effects only (no random effect / GP), e.g., the log-error variance for 'gaussian_heteroscedastic'
				for (int igp = num_sets_re_; igp < num_sets_fixed_effects_; ++igp) {
#pragma omp parallel for schedule(static)
					for (data_size_t i = 0; i < num_data_; ++i) {
						location_par[i + igp * num_data_] = fixed_effects[i + igp * num_data_];
					}
				}
				*location_par_ptr = location_par.data();
			}
			else {// !use_random_effects_indices_of_data_ && !use_Z_
				CHECK(dim_mode_ == num_sets_re_ * num_data_);
				if (fixed_effects == nullptr) {
					CHECK(num_sets_fixed_effects_ == num_sets_re_);// not yet implemented otherwise: without any fixed effects, there cannot be additional fixed-effects-only blocks
					*location_par_ptr = mode.data();
				}
				else {
#pragma omp parallel for schedule(static)
					for (data_size_t i = 0; i < dim_mode_; ++i) {
						location_par[i] = mode[i] + fixed_effects[i];
					}
					// Additional location parameter blocks that are related to fixed effects only (no random effect / GP), e.g., the log-error variance for 'gaussian_heteroscedastic'
					for (int igp = num_sets_re_; igp < num_sets_fixed_effects_; ++igp) {
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							location_par[i + igp * num_data_] = fixed_effects[i + igp * num_data_];
						}
					}
					*location_par_ptr = location_par.data();
				}
			}//end !use_random_effects_indices_of_data_
		}//end UpdateLocationParNewMode

		/*!
		* \brief Partition the data into groups of size group_size_ sorted according to the order of the mode (currently not used)
		*/
		void DetermineGroupsOrderedMode() {
			if (only_one_grouped_RE_) {
				if (!group_indices_data_only_one_grouped_RE_found_) {
					num_groups_partition_data_ = dim_mode_per_set_re_;
					group_indices_data_.resize(num_groups_partition_data_);
					// 1) Number of data points per group
					std::vector<std::atomic<data_size_t>> counts_per_group(num_groups_partition_data_);
					for (data_size_t g = 0; g < num_groups_partition_data_; ++g) counts_per_group[g].store(0, std::memory_order_relaxed);
#pragma omp parallel for
					for (data_size_t i = 0; i < num_data_; ++i) {
						counts_per_group[random_effects_indices_of_data_[i]].fetch_add(1, std::memory_order_relaxed);
					}
					// 2) Allocate exact sizes + prepare write cursors for group_indices_data_
					std::vector<std::atomic<data_size_t>> write_pos(num_groups_partition_data_);
					for (data_size_t g = 0; g < num_groups_partition_data_; ++g) {
						const data_size_t sz = counts_per_group[g].load(std::memory_order_relaxed);
						group_indices_data_[g].resize(sz);
						write_pos[g].store(0, std::memory_order_relaxed);
					}
					// 3) Fill group_indices_data_
#pragma omp parallel for
					for (data_size_t i = 0; i < num_data_; ++i) {
						const data_size_t g = random_effects_indices_of_data_[i];
						const data_size_t pos = write_pos[g].fetch_add(1, std::memory_order_relaxed);
						group_indices_data_[g][pos] = static_cast<data_size_t>(i);
					}
					group_indices_data_only_one_grouped_RE_found_ = true;
				}//end !group_indices_data_only_one_grouped_RE_found_
			}//end only_one_grouped_RE_
			else {//! only_one_grouped_RE_
				if (use_random_effects_indices_of_data_ || use_Z_) {
					vec_t mode_data_scale(num_data_);
					if (use_random_effects_indices_of_data_) {
#pragma omp parallel for schedule(static)
						for (data_size_t i = 0; i < num_data_; ++i) {
							mode_data_scale[i] = mode_[random_effects_indices_of_data_[i]];
						}
					}
					else {
						CHECK(use_Z_);
						if (num_sets_re_ == 1) {
							mode_data_scale = (*Zt_).transpose() * mode_;
						}
						else {
							mode_data_scale = (*Zt_).transpose() * (mode_.segment(0, dim_mode_per_set_re_));
						}
					}
					DetermineGroupsOrderedMode_Inner(mode_data_scale);
				}
				else {
					if (num_sets_re_ == 1) {
						DetermineGroupsOrderedMode_Inner(mode_);
					}
					else {
						DetermineGroupsOrderedMode_Inner(mode_.segment(0, num_data_));
					}
				}
			}//end !only_one_grouped_RE_		
		}//end DetermineGroupsOrderedMode
		void DetermineGroupsOrderedMode_Inner(const vec_t& mode) {
			std::vector<data_size_t> idx(num_data_);
			std::iota(idx.begin(), idx.end(), 0);// [0,1,2,…,n-1]       
			auto cmp = [&mode](auto a, auto b) { return mode[a] < mode[b]; };
			//#ifdef EXEC_POLICY
			//			std::sort(EXEC_POLICY, idx.begin(), idx.end(), cmp);
			//#else
			//			std::sort(idx.begin(), idx.end(), cmp);
			//#endif
						// the above can lead to compiler crashes on some compilers
			std::sort(idx.begin(), idx.end(), cmp);
			// Floor division, but always at least one group as long as there is data: any remaining points
			// (in particular all of them when num_data_ < group_size_) are merged into the last group below
			num_groups_partition_data_ = (num_data_ > 0) ? std::max<data_size_t>(1, num_data_ / group_size_) : 0;
			group_indices_data_.resize(num_groups_partition_data_);
#pragma omp parallel for schedule(static)
			for (data_size_t g = 0; g < num_groups_partition_data_; ++g) {
				const data_size_t first = g * group_size_;
				//the last group takes all remaining points, so it can be larger than group_size_
				const data_size_t last = (g == num_groups_partition_data_ - 1) ? num_data_ : (first + group_size_);
				group_indices_data_[g].assign(idx.begin() + first, idx.begin() + last);
			}
		}//end DetermineGroupsOrderedMode_Inner

		/*!
		* \brief Make sure that the mode can only change by 'MAX_CHANGE_MODE_NEWTON_' in Newton's method (cap_change_mode_newton_)
		* \param mode_new New mode after Newton update
		*/
		void CapChangeModeUpdateNewton(vec_t& mode_new) const {
			if (cap_change_mode_newton_) {
#pragma omp parallel for schedule(static)
				for (data_size_t i = 0; i < dim_mode_; ++i) {
					double abs_change = std::abs(mode_new[i] - mode_[i]);
					if (abs_change > MAX_CHANGE_MODE_NEWTON_) {
						mode_new[i] = mode_[i] + (mode_new[i] - mode_[i]) / abs_change * MAX_CHANGE_MODE_NEWTON_;
					}
				}
			}
		}//end CapChangeModeUpdateNewton

		/*!
		* \brief Checks whether the mode finding algorithm has converged
		* \param it Iteration number
		* \param approx_marginal_ll_new New value of covergence criterion
		* \param[out] approx_marginal_ll Current value of covergence criterion
		* \param[out] terminate_optim If true, the mode finding algorithm is stopped
		* \param[out] has_NA_or_Inf True if approx_marginal_ll_new is NA or Inf
		*/
		void CheckConvergenceModeFinding(int it,
			double approx_marginal_ll_new,
			double& approx_marginal_ll,
			bool& terminate_optim,
			bool& has_NA_or_Inf) {
			if (std::isnan(approx_marginal_ll_new) || std::isinf(approx_marginal_ll_new)) {
				has_NA_or_Inf = true;
				Log::REDebug(NA_OR_INF_WARNING_);
				approx_marginal_ll = approx_marginal_ll_new;
				na_or_inf_during_last_call_to_find_mode_ = true;
				return;
			}
			if (it == 0) {
				if (std::abs(approx_marginal_ll_new - approx_marginal_ll) < delta_conv_mode_finding_ * std::abs(approx_marginal_ll)) { // allow for small decreases in first iteration
					terminate_optim = true;
				}
			}
			else {
				if ((approx_marginal_ll_new - approx_marginal_ll) < delta_conv_mode_finding_ * std::abs(approx_marginal_ll)) {
					terminate_optim = true;
				}
			}
			if (terminate_optim && continue_mode_finding_after_fisher_) {
				if (!mode_finding_fisher_has_been_continued_) {
					terminate_optim = false;
					use_fisher_for_mode_finding_ = false;
					mode_finding_fisher_has_been_continued_ = true;
				}
				else {
					use_fisher_for_mode_finding_ = true;//reset to initial values for next call
					mode_finding_fisher_has_been_continued_ = false;
				}
			}
			if (terminate_optim) {
				if (approx_marginal_ll_new < approx_marginal_ll) {
					Log::REDebug(NO_INCREASE_IN_MLL_WARNING_);
				}
				approx_marginal_ll = approx_marginal_ll_new;
				return;
			}
			else {
				if ((it + 1) == maxit_mode_newton_ && maxit_mode_newton_ > 1) {
					Log::REDebug(NO_CONVERGENCE_WARNING_);
					if (continue_mode_finding_after_fisher_ && mode_finding_fisher_has_been_continued_) {
						use_fisher_for_mode_finding_ = true;//reset to initial values for next call
						mode_finding_fisher_has_been_continued_ = false;
					}
				}
				approx_marginal_ll = approx_marginal_ll_new;
			}
		}//end CheckConvergenceModeFinding

		bool HasNegativeValueInformationLogLik() const {
			if (!information_ll_can_be_negative_) return false;
			return GPBoost::HasNegativeValues<double>(information_ll_.data(), (data_size_t)information_ll_.size());
		}//end HasNegativeValueInformationLogLik

		bool HasNegativeValueInformationLogLikOnDataScale() const {
			if (!information_ll_can_be_negative_) return false;
			if (use_random_effects_indices_of_data_) {
				return GPBoost::HasNegativeValues<double>(information_ll_data_scale_.data(), (data_size_t)information_ll_data_scale_.size());
			}
			return HasNegativeValueInformationLogLik();
		}

		/*!
		* \brief True if the preconditioner of the iterative methods is formulated with W^-1, i.e., if the conjugate gradient
		*		algorithm and the stochastic Lanczos quadrature work with W^-1 + Sigma instead of Sigma^-1 + W. These are the
		*		'pivoted_cholesky', 'fitc', and 'vecchia_response' preconditioners. They require a positive W: W^-1 does not
		*		exist if W has zeros, and if W has k negative entries, W^-1 + Sigma has k negative eigenvalues, also when
		*		Sigma^-1 + W is positive definite. All other preconditioners ('vadu', 'vifdu', 'incomplete_cholesky', 'ssor',
		*		'diagonal', 'none') work with Sigma^-1 + W (or Sigma^-1 + Z^T W Z), which only has to be positive definite,
		*		and they allow negative or zero entries of W
		*/
		bool PreconditionerRequiresPositiveInformation() const {
			return cg_preconditioner_type_ == "pivoted_cholesky" || cg_preconditioner_type_ == "fitc" || cg_preconditioner_type_ == "vecchia_response";
		}

		/*! \brief Error message for negative values of W with a preconditioner that requires a positive W, see 'PreconditionerRequiresPositiveInformation()' */
		string_t MessageNegativeInformationPreconditioner() const {
			return "Negative values found in W (the diagonal Hessian or Fisher information of the negative log-likelihood). The '" +
				cg_preconditioner_type_ + "' preconditioner is based on W^(-1) and requires W to be positive. The other preconditioners "
				"(e.g., 'vadu' and 'vifdu') allow negative values ";
		}

		/*!
		* \brief True if W has values whose inverse is not finite, i.e., zeros or values below about 1e-308. W of a censored observation
		*		underflows if the censoring point lies far in the tail of the distribution of the latent variable, e.g., for the
		*		'zero_censored_power_transformed_normal' likelihood with a small sigma. The preconditioners that are based on W^(-1)
		*		(see 'PreconditionerRequiresPositiveInformation()') cannot be used then
		*/
		bool InformationLogLikHasNonInvertibleValue() const {
			return !(information_ll_.array().inverse().isFinite().all());
		}

		/*! \brief Error message for values of W whose inverse is not finite with a preconditioner that is based on W^(-1), see 'InformationLogLikHasNonInvertibleValue()' */
		string_t MessageNonInvertibleInformationPreconditioner() const {
			return "W (the diagonal Hessian or Fisher information of the negative log-likelihood) has values whose inverse is not finite, e.g., "
				"for censored observations whose censoring point lies far in the tail of the latent distribution. The '" + cg_preconditioner_type_ +
				"' preconditioner is based on W^(-1) and cannot be used then. Try the 'vadu' preconditioner or the Cholesky decomposition ";
		}

		/*!
		* \brief Diagonal matrix W of preconditioners that are calculated from Sigma^-1 + W (or Sigma^-1 + Z^T W Z) and W, i.e.,
		*		of the 'vadu' preconditioner P = B^T (D^-1 + W) B, the 'vifdu' preconditioner, and the zero fill-in incomplete
		*		Cholesky factorizations. This is the information unless it has negative values (observed Hessian). P then has
		*		to be based on a nonnegative W, such that it is positive definite: the preconditioned conjugate gradient
		*		algorithm and the stochastic Lanczos quadrature only require P to be positive definite, and, e.g., log|P| =
		*		log|D^-1 + W| is known exactly. This W is the information that was used for finding the mode (e.g., the Fisher
		*		information of a '_fisher_laplace_combined' likelihood) if it is available and nonnegative, and otherwise the
		*		information with its negative entries set to zero. The latter is less smooth and, for the t likelihood and the
		*		'vadu' preconditioner, resulted in condition numbers of P^-1 (Sigma^-1 + W) that were larger by factors between
		*		6 and 110. All quantities that involve P (solves, random vectors with covariance P, control variates) use this W
		*/
		vec_t InformationForPreconditioner() const {
			if (!HasNegativeValueInformationLogLik()) {
				return information_ll_;
			}
			if (information_ll_mode_finding_.size() == information_ll_.size() && (information_ll_mode_finding_.array() >= 0.).all()) {
				return information_ll_mode_finding_;
			}
			return information_ll_.cwiseMax(0.);
		}

		/*!
		* \brief True if a vector has a non-positive or non-finite entry. For the diagonal of Sigma^-1 + W, this shows that the
		*		matrix is not positive definite, which is a necessary condition that can be checked cheaply when W has negative
		*		values (observed Hessian)
		*/
		static bool HasNonPositiveOrNonFiniteValue(const vec_t& v) {
			return (v.array() <= 0.).any() || !v.allFinite();
		}

		/*!
		* \brief True if a diagonal entry of Sigma^-1 + W = B^T D^-1 B + W of a Vecchia approximation is not positive, i.e., if the
		*		matrix is not positive definite. This is only checked when W has negative values (observed Hessian)
		*/
		bool SigmaIPlusWVecchiaHasNonPositiveDiagonal() const {
			if (!HasNegativeValueInformationLogLik()) {
				return false;
			}
			// 'D_inv_rm_.diagonal()' is copied, since a sparse-dense product would access its coefficients by reference
			const vec_t D_inv_diag = D_inv_rm_.diagonal();
			return HasNonPositiveOrNonFiniteValue(sp_mat_rm_t(B_rm_.cwiseAbs2()).transpose() * D_inv_diag + information_ll_);
		}

		/*!
		* \brief Set negative values of a simulation-based estimate of the diagonal of a positive semidefinite matrix, e.g., of the
		*		part A (Sigma^-1 + W)^-1 A^T of the predictive variances, to zero. If W has negative values (observed Hessian), the
		*		estimate is the difference of two sample variances and can be negative for a small number of simulations
		* \param[in,out] var_est Estimated diagonal
		* \param caller Name of the calling function
		*/
		void SetNegativeVarianceEstimatesToZero(vec_t& var_est,
			const char* caller) const {
			const int num_negative = (int)(var_est.array() < 0.).count();
			if (num_negative > 0) {
				var_est = var_est.cwiseMax(0.);
				Log::REWarning("%s: %d of %d simulation-based estimates of predictive variances were negative and have been set to zero. "
					"These estimates are differences of two sample variances since the Hessian of the negative log-likelihood has "
					"negative values. Consider increasing 'nsim_var_pred' ", caller, num_negative, (int)var_est.size());
			}
		}//end SetNegativeVarianceEstimatesToZero

		/*!
		* \brief Simulation-based estimate C = (Y_1 Y_1^T - Y_2 Y_2^T) / nsim of a positive semidefinite matrix, e.g., of the part
		*		A (Sigma^-1 + W)^-1 A^T of a predictive covariance matrix if W has negative values (observed Hessian), projected
		*		onto the positive semidefinite matrices. The estimate is the difference of two sample covariance matrices and is
		*		usually not positive semidefinite. Its negative eigenvalues are set to zero, which gives the closest positive
		*		semidefinite matrix in the Frobenius norm. C has rank at most 2 nsim. If it has more rows, the eigendecomposition
		*		is calculated in the column space of Y = [Y_1, Y_2]: with Y = Q R and S = diag(I, -I), C = Q (R S R^T) Q^T / nsim,
		*		and only R S R^T has to be decomposed. A warning is given if diagonal entries of C are negative, see
		*		'SetNegativeVarianceEstimatesToZero()'
		* \param sim_pos Simulated vectors Y_1 (in the columns)
		* \param sim_neg Simulated vectors Y_2 (in the columns), with the same dimensions as 'sim_pos'
		* \param[out] cov_est Projected estimate
		* \param caller Name of the calling function
		*/
		void CovarianceEstimateDifferenceProjectedOnPSD(const den_mat_t& sim_pos,
			const den_mat_t& sim_neg,
			den_mat_t& cov_est,
			const char* caller) const {
			CHECK(sim_pos.rows() == sim_neg.rows() && sim_pos.cols() == sim_neg.cols());
			const int dim = (int)sim_pos.rows();
			const int nsim = (int)sim_pos.cols();
			const int num_negative_diag = (int)((sim_pos.rowwise().squaredNorm() - sim_neg.rowwise().squaredNorm()).array() < 0.).count();
			if (dim <= 2 * nsim) {
				cov_est = (sim_pos * sim_pos.transpose() - sim_neg * sim_neg.transpose()) / (double)nsim;
				Eigen::SelfAdjointEigenSolver<den_mat_t> eigen_solver(cov_est);
				if (eigen_solver.info() == Eigen::Success && eigen_solver.eigenvalues().minCoeff() < 0.) {
					cov_est = eigen_solver.eigenvectors() * eigen_solver.eigenvalues().cwiseMax(0.).asDiagonal() * eigen_solver.eigenvectors().transpose();
				}
			}
			else {
				den_mat_t Y(dim, 2 * nsim);
				Y << sim_pos, sim_neg;
				Eigen::HouseholderQR<den_mat_t> qr(Y);
				const den_mat_t R = qr.matrixQR().topRows(2 * nsim).triangularView<Eigen::Upper>();
				den_mat_t R_S = R;
				R_S.rightCols(nsim) *= -1.;
				const den_mat_t R_S_Rt = R_S * R.transpose() / (double)nsim;
				Eigen::SelfAdjointEigenSolver<den_mat_t> eigen_solver(R_S_Rt);
				if (eigen_solver.info() != Eigen::Success) {
					Log::REFatal("%s: The eigendecomposition for the simulation-based estimate of the predictive covariance matrix failed ", caller);
				}
				// Eigenvectors of C with positive eigenvalues, scaled with the square roots of the eigenvalues
				const vec_t eigenvalues_pos = eigen_solver.eigenvalues().cwiseMax(0.);
				const den_mat_t Q = qr.householderQ() * den_mat_t::Identity(dim, 2 * nsim);
				const den_mat_t Q_V_sqrt_lambda = Q * (eigen_solver.eigenvectors() * eigenvalues_pos.cwiseSqrt().asDiagonal());
				cov_est = Q_V_sqrt_lambda * Q_V_sqrt_lambda.transpose();
			}
			if (num_negative_diag > 0) {
				Log::REWarning("%s: %d of %d simulation-based estimates of predictive variances were negative, and the estimated "
					"predictive covariance matrix has been projected onto the positive semidefinite matrices. These estimates are "
					"differences of two sample covariances since the Hessian of the negative log-likelihood has negative values. "
					"Consider increasing 'nsim_var_pred' ", caller, num_negative_diag, dim);
			}
		}//end CovarianceEstimateDifferenceProjectedOnPSD

		/*!
		* \brief Message for a matrix Sigma^-1 + W (or Sigma^-1 + Z^T W Z) that the conjugate gradient algorithm has found not to be
		*		positive definite. This is checked when W has negative values (observed Hessian)
		*/
		static const char* MessageNotPositiveDefiniteCG() {
			return "Sigma^(-1) + W is not positive definite: the conjugate gradient algorithm has found a direction of non-positive "
				"curvature or non-finite values. W (the Hessian of the negative log-likelihood) has negative values, and the mode "
				"is then not necessarily a local maximum of the approximate posterior ";
		}

		/*!
		* \brief Standard normal random vector of length 'dim_mode_' for checking with the conjugate gradient algorithm whether
		*		Sigma^-1 + W is positive definite. It is generated with its own random number generator with a fixed seed, so
		*		that the other random vectors (e.g., of the stochastic Lanczos quadrature) do not change
		*/
		vec_t RandomVectorPositiveDefinitenessCheck() const {
			RNG_t rng(seed_rand_vec_trace_);
			std::normal_distribution<double> ndist(0., 1.);
			vec_t rand_vec(dim_mode_);
			for (int i = 0; i < dim_mode_; ++i) {
				rand_vec[i] = ndist(rng);
			}
			return rand_vec;
		}

		/*!
		* \brief Handle NA or Inf found by the conjugate gradient algorithm when simulating predictive (co-)variances or posterior
		*		samples. If W has negative values (observed Hessian), this shows that Sigma^-1 + W is not positive definite (or
		*		contains non-finite values), and the predictive (co-)variances of the Laplace approximation are not defined. This is
		*		an error then, also since negative variance estimates are otherwise set to zero, see 'SetNegativeVarianceEstimatesToZero()'
		* \param na_or_inf_found True if NA or Inf has been found
		* \param caller Name of the calling function
		*/
		void HandleNAOrInfCGSimulation(bool na_or_inf_found,
			const char* caller) const {
			if (!na_or_inf_found) {
				return;
			}
			if (HasNegativeValueInformationLogLikOnDataScale()) {
				LogFatalWithPotentialFisherLaplaceHint(caller, MessageNotPositiveDefiniteCG());
			}
			Log::REDebug(CG_NA_OR_INF_WARNING_SAMPLE_POSTERIOR_);
		}

		/*!
		* \brief (Sigma^-1 + W)^-1 v for the full-scale Vecchia approximation with the Cholesky decomposition. With K = B^T D^-1 B + W,
		*		U = B^T D^-1 B Sigma_nm, and M = sigma_ip + Sigma_mn B^T D^-1 B Sigma_nm, it holds that Sigma^-1 + W = K - U M^-1 U^T, and
		*		the Woodbury identity gives (Sigma^-1 + W)^-1 v = K^-1 v + K^-1 U (M - U^T K^-1 U)^-1 U^T K^-1 v. This does not require
		*		W to be invertible
		* \param SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov K^-1 U
		* \param v Vector
		*/
		vec_t SigmaIPlusWInvVecFSVACholesky(const den_mat_t& SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov,
			const vec_t& v) {
			vec_t result = chol_fact_SigmaI_plus_ZtWZ_vecchia_.solve(v);
			result += SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov * chol_fact_sigma_woodbury_woodbury_.solve(SigmaI_plus_W_inv_Bt_D_inv_B_cross_cov.transpose() * v);
			return result;
		}

		/*!
		* \brief Message '<caller>: <message>' followed by a recommendation of a Fisher-Laplace approximation if this is
		*		available for the likelihood and an observed-Hessian Laplace approximation is currently used
		*/
		string_t MessageWithPotentialFisherLaplaceHint(const char* caller, const char* message) const {
			// Recommend Fisher-Laplace only as an alternative to a currently selected observed-Hessian Laplace determinant
			bool should_recommend_fisher_laplace = false, should_recommend_fisher_laplace_combined = false;
			if (approximation_type_ == "laplace" && LIKELIHOODS_SUPPORTS_FISHER_MODE_FINDING_.find(likelihood_type_) != LIKELIHOODS_SUPPORTS_FISHER_MODE_FINDING_.end()) {
				if (use_fisher_for_mode_finding_) {
					should_recommend_fisher_laplace = true, should_recommend_fisher_laplace_combined = false;
				}
				else {
					should_recommend_fisher_laplace = false, should_recommend_fisher_laplace_combined = true;
				}
			}
			const bool quasi_fisher = likelihood_type_ == "negative_binomial_1" || likelihood_type_ == "zero_inflated_negative_binomial_1" ||
				likelihood_type_ == "zero_inflated_regression_negative_binomial_1";
			const string_t information_name = quasi_fisher ? "quasi-Fisher" : "Fisher";
			string_t msg = string_t(caller) + ": " + message;
			if (should_recommend_fisher_laplace) {
				msg += "Try likelihood '" + likelihood_type_ + "_fisher_laplace' to use " + information_name +
					" information for both mode finding and log-determinant ";
			}
			else if (should_recommend_fisher_laplace_combined) {
				msg += "Try either (i) likelihood '" + likelihood_type_ + "_fisher_laplace_combined' to use " + information_name +
					" information for mode finding and Hessian for log-determinant or (ii) likelihood '" + likelihood_type_ +
					"_fisher_laplace' to use " + information_name + " information for both mode finding and log-determinant ";
			}
			return msg;
		}

		void LogFatalWithPotentialFisherLaplaceHint(const char* caller, const char* message) const {
			Log::REFatal("%s", MessageWithPotentialFisherLaplaceHint(caller, message).c_str());
		}

		/*!
		* \brief Treat a failed Cholesky factorization of the mode finding like NA or Inf: the approximate marginal log-likelihood
		*		is NaN, and an optimizer can then shorten its step (e.g., the line search of 'lbfgs') instead of stopping with an
		*		error. For a log-concave likelihood, the factorized matrices are positive definite in exact arithmetic, but they
		*		can fail to be so numerically for extreme parameters, e.g., at a trial point of a line search. The message is
		*		reported if the result of the mode finding is needed (e.g., for a gradient or a prediction), see 'LogFatalNAOrInfModeFinding()'
		* \param caller Name of the calling function
		* \param message Description of the factorization that has failed
		* \param[out] approx_marginal_ll Approximate marginal log-likelihood, set to NaN
		* \param[out] has_NA_or_Inf Set to true
		*/
		void SetNAOrInfFailedCholeskyModeFinding(const char* caller,
			const char* message,
			double& approx_marginal_ll,
			bool& has_NA_or_Inf) {
			has_NA_or_Inf = true;
			approx_marginal_ll = std::numeric_limits<double>::quiet_NaN();
			na_or_inf_during_last_call_to_find_mode_ = true;
			mode_has_been_calculated_ = false;
			failed_cholesky_mode_finding_message_ = MessageWithPotentialFisherLaplaceHint(caller, message);
			Log::REDebug("%s", failed_cholesky_mode_finding_message_.c_str());
			Log::REDebug(NA_OR_INF_WARNING_);
		}

		/*! \brief Error for NA or Inf in the last mode finding, including the message of a failed Cholesky factorization if this was the cause */
		void LogFatalNAOrInfModeFinding() const {
			if (failed_cholesky_mode_finding_message_.empty()) {
				Log::REFatal(NA_OR_INF_ERROR_);
			}
			else {
				Log::REFatal("%s(%s)", NA_OR_INF_ERROR_, failed_cholesky_mode_finding_message_.c_str());
			}
		}

		bool HasZeroValueInformationLogLik() const {
			if (!information_ll_can_be_exact_zero_) return false;
			return GPBoost::HasExactZero<double>(information_ll_.data(), (data_size_t)information_ll_.size());
		}//end HasZeroValueInformationLogLik

		/*!
		* \brief Set the gradient wrt to additional likelihood parameters that are not estimated to some default values (usually 0.)
		* \param[out] aux_par_grad Gradient wrt additional likelihood parameters
		*/
		void SetGradAuxParsNotEstimated(double* aux_par_grad) const {
			if (likelihood_type_ == "t" && !estimate_df_t_) {
				aux_par_grad[1] = 0.;
			}
		}//end SetGradAuxParsNotEstimated

		void ChecksBeforeModeFinding() const {
			if (continue_mode_finding_after_fisher_) {
				CHECK(use_fisher_for_mode_finding_ && !mode_finding_fisher_has_been_continued_);
			}
		}//end ChecksBeforeModeFinding

		/*!
		* \brief Initialize the mode at the beginning of the mode finding algorithm.
		*			Either the mode is reset to zero (if it has not been initialized yet, which is numerically more
		*			stable), or the current mode and the NA / Inf status are saved so that they can be rolled back
		*			later. Shared by all 'FindModePostRandEffCalcMLL*' variants
		* \return True if the previous mode was kept (and saved), false if the mode was (re-)initialized to zero
		*/
		bool InitializeModeForModeFinding() {
			ssn_alm_exact_subgradient_valid_ = false;//the stored subgradient belongs to the mode of the previous call
			failed_cholesky_mode_finding_message_.clear();
			information_ll_mode_finding_.resize(0);//belongs to the mode finding of the previous call, see 'InformationForPreconditioner()'
			if (!mode_initialized_) {//Better (numerically more stable) to re-initialize mode to zero in every call
				InitializeModeAvec();
				return false;
			}
			mode_previous_value_ = mode_;
			na_or_inf_during_second_last_call_to_find_mode_ = na_or_inf_during_last_call_to_find_mode_;
			return true;
		}//end InitializeModeForModeFinding

		/*!
		* \brief Move the starting mode of the mode finding algorithm into the support of the likelihood. A GPD or EGPD
		*			likelihood with a negative shape xi has the finite upper endpoint exp(eta) / |xi|, and the log-likelihood
		*			is minus infinity if an observation lies above it. This can happen at the zero mode with which predictions
		*			start, and at the mode of the previous call if the shape has decreased since then. For every such
		*			observation, the random effects with a positive loading are increased until |xi| * y * exp(-eta) <= 1/2.
		*			This moves all observations into the support if no loading is negative (e.g., no random slopes).
		*			Shared by all 'FindModePostRandEffCalcMLL*' variants
		* \param y_data Response variable data
		* \param location_par Location parameter at the starting mode
		* \return True if the mode has been changed
		*/
		bool MoveModeIntoSupport(const double* y_data,
			const double* location_par) {
			if (!HasEGPDBase() || aux_pars_[0] >= 0.5) {// aux_pars_[0] = xi + 0.5
				return false;
			}
			const double log_minus_xi = std::log(0.5 - aux_pars_[0]);
			auto is_outside_support = [&](data_size_t i) {
				return y_data[i] > 0. && !(has_weights_ && weights_[i] == 0.) && log_minus_xi + std::log(y_data[i]) >= location_par[i];
			};
			int num_outside = 0;
#pragma omp parallel for schedule(static) reduction(+:num_outside)
			for (data_size_t i = 0; i < num_data_; ++i) {
				if (is_outside_support(i)) {
					num_outside++;
				}
			}
			if (num_outside == 0) {
				return false;
			}
			vec_t mode_increase = vec_t::Zero(dim_mode_per_set_re_);
			for (data_size_t i = 0; i < num_data_; ++i) {
				if (!is_outside_support(i)) {
					continue;
				}
				const double location_par_increase = log_minus_xi + std::log(2. * y_data[i]) - location_par[i];
				if (use_random_effects_indices_of_data_) {
					const data_size_t j = random_effects_indices_of_data_[i];
					mode_increase[j] = std::max(mode_increase[j], location_par_increase);
				}
				else if (use_Z_) {
					for (sp_mat_t::InnerIterator it(*Zt_, i); it; ++it) {
						if (it.value() > 0.) {
							mode_increase[it.row()] = std::max(mode_increase[it.row()], location_par_increase / it.value());
						}
					}
				}
				else {
					mode_increase[i] = location_par_increase;
				}
			}
			mode_.head(dim_mode_per_set_re_) += mode_increase;
			return true;
		}//end MoveModeIntoSupport

		/*!
		* \brief Acceptance test of the backtracking line search of the mode update: the candidate mode is accepted
		*			if the objective function has increased sufficiently (Armijo condition; 'grad_dot_direction' is 0
		*			if 'armijo_condition_' is false, in which case any increase is accepted), otherwise the learning
		*			rate is halved and the line search continues. Shared by all 'FindModePostRandEffCalcMLL*' variants
		* \param approx_marginal_ll_new Objective function at the candidate mode
		* \param approx_marginal_ll Objective function at the current mode
		* \param grad_dot_direction Inner product of the gradient and the search direction
		* \param[out] lr_mode Learning rate for the mode update, halved when the candidate mode is rejected
		* \return True if the candidate mode is accepted and the line search can be stopped
		*/
		bool AcceptModeUpdate(double approx_marginal_ll_new,
			double approx_marginal_ll,
			double grad_dot_direction,
			double& lr_mode) const {
			if (approx_marginal_ll_new < (approx_marginal_ll + c_armijo_ * lr_mode * grad_dot_direction) ||
				std::isnan(approx_marginal_ll_new) || std::isinf(approx_marginal_ll_new)) {
				lr_mode *= 0.5;
				return false;
			}
			return true;//approx_marginal_ll_new >= approx_marginal_ll
		}//end AcceptModeUpdate

		/*!
		* \brief Record the state after the mode finding algorithm has terminated
		* \param num_it Number of iterations of the mode finding algorithm
		*/
		void FinalizeModeFinding(int num_it) {
			mode_is_zero_ = false;
			num_it_mode_finding_ = num_it;
			// The loops of the mode finding end with the index of the last iteration after convergence and with 'maxit_mode_newton_'
			//	if the maximal number of iterations has been reached
			const int num_newton_it = num_it < maxit_mode_newton_ ? num_it + 1 : num_it;
			// A maximum of one iteration is not a convergence failure (e.g., a likelihood whose mode is found in one step), and an
			//	exact refinement certifies the mode also after the maximal number of iterations
			const bool not_converged = maxit_mode_newton_ > 1 && num_it >= maxit_mode_newton_ &&
				!(UseSSNALMRefinement() && ssn_alm_exact_subgradient_valid_);
			mode_finding_statistics_.Add(num_newton_it, not_converged, false);// see 'GetModeFindingStatistics()'
			// Cholesky factorizations of the direct method for this mode finding: one for every Newton iteration (only one if the
			//	information does not change), and one more at the mode if the information changes after the mode finding
			num_factorizations_cholesky_equivalent_ += (information_changes_during_mode_finding_ ? std::max(num_newton_it, 1) : 1) +
				(information_changes_after_mode_finding_ ? 1 : 0);
		}//end FinalizeModeFinding

		/*!
		* \brief Calculate log|Sigma W + I| using stochastic trace estimation and variance reduction.
		* \param num_data Number of data points
		* \param cg_max_num_it_tridiag Maximal number of iterations for conjugate gradient algorithm when being run as Lanczos algorithm for tridiagonalization
		* \param chol_fact_sigma_woodbury Cholesky factor of 'sigma_ip + sigma_cross_cov_T * sigma_residual^-1 * sigma_cross_cov'
		* \param chol_fact_sigma_ip Cholesky factor of 'sigma_ip'
		* \param cross_cov Cross-covariance matrix between inducing points and all data points
		* \param chol_fact_sigma_woodbury_woodbury Cholesky factor of 'sigma_ip - sigma_cross_cov_T * B_t * D_inv * B * (W + D_inv)^-1 * B * D_inv * B * sigma_cross_cov'
		* \param W_D_inv Vector (W + D^-1)
		* \param[out] has_NA_or_Inf Is set to TRUE if NA or Inf occured in the conjugate gradient algorithm
		* \param[out] log_det_Sigma_W_plus_I Solution for log|Sigma W + I|
		*/
		void CalcLogDetStochFSVA(const data_size_t& num_data,
			const int& cg_max_num_it_tridiag,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			const den_mat_t& chol_ip_cross_cov,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const chol_den_mat_t& chol_fact_sigma_ip_preconditioner,
			const den_mat_t* cross_cov,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_preconditioner_cluster_i,
			const vec_t& W_D_inv_inv,
			const chol_den_mat_t& chol_fact_sigma_woodbury_woodbury,
			const vec_t& W_D_inv,
			bool& has_NA_or_Inf,
			double& log_det_Sigma_W_plus_I);

		/*!
		* \brief Calculate (Sigma^-1 + ZtWZ)^-1 rhs
		* \param for_prediction True if this is called from a prediction routine, in which case the conjugate
		*		 gradient stopping rule configured for predictions is used instead of the one for the estimation
		*/
		void Inv_SigmaI_plus_ZtWZ_Vecchia_iterative(int cg_max_num_it,
			den_mat_t& I_k_plus_Sigma_L_kt_W_Sigma_L_k,
			const sp_mat_t& SigmaI,
			sp_mat_t& SigmaI_plus_W,
			const sp_mat_t& B,
			bool& has_NA_or_Inf,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			data_size_t cluster_i,
			REModelTemplate<T_mat, T_chol>* re_model,
			const vec_t& rhs,
			vec_t& SigmaI_plus_ZtWZ_inv_rhs,
			bool initialize_to_zero,
			bool calculate_preconditioners,
			bool for_prediction = false);
		// Overload when preconditioners are not calculated
		void Inv_SigmaI_plus_ZtWZ_Vecchia_iterative_given_PC(int cg_max_num_it,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			const vec_t& rhs,
			vec_t& SigmaI_plus_ZtWZ_inv_rhs,
			bool initialize_to_zero,
			bool& has_NA_or_Inf,
			bool for_prediction = false);

		/*!
		* \brief Calculate log|Sigma W + I| using stochastic trace estimation and variance reduction.
		* \param num_data Number of data points
		* \param cg_max_num_it_tridiag Maximal number of iterations for conjugate gradient algorithm when being run as Lanczos algorithm for tridiagonalization
		* \param I_k_plus_Sigma_L_kt_W_Sigma_L_k Preconditioner "piv_chol_on_Sigma": I_k + Sigma_L_k^T W Sigma_L_k
		* \param SigmaI Preconditioner "zero_infill_incomplete_cholesky": Column-major matrix containing B^T D^(-1) B
		* \param SigmaI_plus_W Preconditioner "zero_infill_incomplete_cholesky": Column-major matrix containing B^T D^(-1) B + W (W not yet updated)
		* \param B Preconditioner "zero_infill_incomplete_cholesky": Column-major matrix B in Vecchia approximation
		* \param[out] has_NA_or_Inf Is set to TRUE if NA or Inf occured in the conjugate gradient algorithm
		* \param[out] log_det_Sigma_W_plus_I Solution for log|Sigma W + I|
		* \param cluster_i Cluster index for which this is run
		* \param REModelTemplate REModelTemplate object for calling functions from it
		*/
		void CalcLogDetStochVecchia(const data_size_t& num_data,
			const int& cg_max_num_it_tridiag,
			den_mat_t& I_k_plus_Sigma_L_kt_W_Sigma_L_k,
			const sp_mat_t& SigmaI,
			sp_mat_t& SigmaI_plus_W,
			const sp_mat_t& B,
			bool& has_NA_or_Inf,
			double& log_det_Sigma_W_plus_I,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			data_size_t cluster_i,
			REModelTemplate<T_mat, T_chol>* re_model);

		/*!
		* \brief Derivative of the information wrt the mode with which the stochastic estimate of dlog|Sigma W + I|/db_i is calculated.
		*		This estimate is linear in the derivative row by row (the weight of the variance reduction does not change if a row is
		*		scaled), so dividing it by the derivative gives an estimate of the diagonal of (Sigma^-1 + W)^-1. Entries at which the
		*		derivative is zero are replaced by one, so that the diagonal is also obtained there. It is needed there by the extra
		*		fixed-effects blocks whose derivative of the information does not vanish at these points, e.g., the log-dispersion of
		*		the varying-dispersion Tweedie likelihoods for which the derivative wrt the mode is zero where mu = y (p-1)^2 / (2-p)^2.
		*		Quantities derived from the estimate have to be rescaled with 'RescaleToDerivInformation'
		* \param deriv_information_diag_loc_par Derivative of the diagonal of the information wrt the mode
		* \param[out] storage Copy of 'deriv_information_diag_loc_par' with its zero entries replaced by one (only if it has such entries)
		* \return 'storage' if 'deriv_information_diag_loc_par' has zero entries, otherwise 'deriv_information_diag_loc_par'
		*/
		const vec_t& DerivInformationForStochTrace(const vec_t& deriv_information_diag_loc_par,
			vec_t& storage) const {
			if (!grad_information_wrt_mode_can_be_zero_for_some_points_ ||
				!GPBoost::HasZero<double>(deriv_information_diag_loc_par.data(), (data_size_t)deriv_information_diag_loc_par.size())) {
				return deriv_information_diag_loc_par;
			}
			storage = deriv_information_diag_loc_par;
#pragma omp parallel for schedule(static)
			for (int i = 0; i < (int)storage.size(); ++i) {
				if (GPBoost::IsZero<double>(storage[i])) {
					storage[i] = 1.;
				}
			}
			return storage;
		}//end DerivInformationForStochTrace

		/*!
		* \brief Rescale a vector that is proportional, row by row, to the stochastic estimate of dlog|Sigma W + I|/db_i calculated
		*		with the derivative returned by 'DerivInformationForStochTrace' to the actual derivative of the information
		* \param deriv_information_diag_loc_par Derivative of the diagonal of the information wrt the mode
		* \param[out] v Vector that is rescaled
		*/
		void RescaleToDerivInformation(const vec_t& deriv_information_diag_loc_par,
			vec_t& v) const {
			if (grad_information_wrt_mode_can_be_zero_for_some_points_) {
#pragma omp parallel for schedule(static)
				for (int i = 0; i < (int)v.size(); ++i) {
					if (GPBoost::IsZero<double>(deriv_information_diag_loc_par[i])) {
						v[i] *= deriv_information_diag_loc_par[i];
					}
				}
			}
		}//end RescaleToDerivInformation

		/*!
		* \brief Calculate dlog|Sigma W + I|/db_i for all i in 1, ..., n using stochastic trace estimation and variance reduction.
		* \param deriv_information_diag_loc_par Derivative of the diagonal of the Fisher information of the likelihood (= usually negative third derivative of the log-likelihood with respect to the mode)
		* \param num_data Number of data points
		* \param d_log_det_Sigma_W_plus_I_d_mode[out] Solution for dlog|Sigma W + I|/db_i for all i in n
		* \param D_inv_plus_W_inv_diag[out] Preconditioner "Sigma_inv_plus_BtWB": diagonal of (D^(-1) + W)^(-1)
		* \param diag_WI[out] Preconditioner "piv_chol_on_Sigma": diagonal of W^(-1)
		* \param PI_Z[out] Preconditioner "Sigma_inv_plus_BtWB": P^(-1) Z
		* \param WI_PI_Z[out] Preconditioner "piv_chol_on_Sigma": W^(-1) P^(-1) Z
		* \param[out] WI_WI_plus_Sigma_inv_Z Preconditioner "piv_chol_on_Sigma": W^(-1) (W^(-1) + Sigma)^(-1) Z
		*/
		void CalcLogDetStochDerivModeVecchia(const vec_t& deriv_information_diag_loc_par,
			const data_size_t& num_data,
			vec_t& d_log_det_Sigma_W_plus_I_d_mode,
			vec_t& D_inv_plus_W_inv_diag,
			vec_t& diag_WI,
			den_mat_t& PI_Z,
			den_mat_t& WI_PI_Z,
			den_mat_t& WI_WI_plus_Sigma_inv_Z,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
			bool GPU_use) const;

		/*!
		* \brief Calculate dlog|Sigma W + I|/dtheta_j, using stochastic trace estimation and variance reduction.
		*		The stochastic trace is the mean of y_i^T dSigma^-1 x_i over the columns of blocks Y and X, which are
		*		(Sigma^-1 + W)^-1 Z and P^-1 Z for the preconditioners "vadu" and "incomplete_cholesky", and
		*		Sigma (Sigma + W^-1)^-1 Z and Sigma P^-1 Z for the preconditioners of Sigma + W^-1
		* \param num_comps_total Total number of random effect components (= number of GPs)
		* \param j Index of current covariance parameter in vector theta
		* \param SigmaI_deriv Derivative of Sigma^(-1) wrt. theta_j
		* \param D_grad_j Derivatives of matrices D for Vecchia approximation wrt. theta_j
		* \param D_inv_plus_W_inv_diag Preconditioner "Sigma_inv_plus_BtWB": diagonal of (D^(-1) + W)^(-1)
		* \param trace_Y Block Y
		* \param B_trace_Y B Y
		* \param trace_X Block X
		* \param B_trace_X B X
		* \param[out] d_log_det_Sigma_W_plus_I_d_cov_pars Solution for dlog|Sigma W + I|/dtheta_j
		*/
		void CalcLogDetStochDerivCovParVecchia(const int& num_comps_total,
			const int& j,
			const VecchiaPrecisionDerivative& SigmaI_deriv,
			const sp_mat_t& D_grad_j,
			const vec_t& D_inv_plus_W_inv_diag,
			const den_mat_t& trace_Y,
			const den_mat_t& B_trace_Y,
			const den_mat_t& trace_X,
			const den_mat_t& B_trace_X,
			double& d_log_det_Sigma_W_plus_I_d_cov_pars) const;

		/*!
		* \brief Derivative of the precision matrix of the Vecchia approximation of the residual process of a full-scale Vecchia
		*		approximation with respect to a covariance parameter
		* \param num_comps_total Total number of random effect components (= number of GPs)
		* \param ipar Index of the covariance parameter
		* \param B_grad Derivatives of B
		* \param D_grad Derivatives of D
		* \param D_inv_diag Diagonal of D^-1, which must exist as long as the returned object
		*/
		VecchiaPrecisionDerivative PrecisionDerivativeFSVA(int num_comps_total,
			int ipar,
			const std::vector<sp_mat_t>& B_grad,
			const std::vector<sp_mat_t>& D_grad,
			const vec_t& D_inv_diag) const;

		/*!
		* \brief Derivative of the precision matrix Sigma^-1 = P - P C M^-1 C^T P of a full-scale Vecchia approximation with respect to
		*		a covariance parameter times X, where P = B^T D^-1 B is the precision matrix of the Vecchia approximation of the residual
		*		process, C the cross-covariance between the data and the inducing points, and M = Sigma_ip + C^T P C. P is applied as
		*		B^T D^-1 (B X) instead of being formed, since it has several times the non-zeros of B
		* \param SigmaI_deriv Derivative dP of P
		* \param cross_cov C
		* \param cross_cov_grad Derivative dC of C
		* \param Bt_D_inv_B_cross_cov P C
		* \param chol_fact_sigma_woodbury Cholesky factor of M
		* \param sigma_woodbury_grad Derivative dM of M
		* \param X Matrix with one row per data point
		* \param[out] SigmaI_deriv_X dSigma^-1 X
		*/
		void CalcPrecisionDerivativeFSVATimes(const VecchiaPrecisionDerivative& SigmaI_deriv,
			const den_mat_t& cross_cov,
			const den_mat_t& cross_cov_grad,
			const den_mat_t& Bt_D_inv_B_cross_cov,
			const chol_den_mat_t& chol_fact_sigma_woodbury,
			const den_mat_t& sigma_woodbury_grad,
			const Eigen::Ref<const den_mat_t>& X,
			den_mat_t& SigmaI_deriv_X) const;

		/*!
		* \brief Derivative of the low-rank matrix C Sigma_ip^-1 C^T with respect to a covariance parameter times X, where C is the
		*		cross-covariance between the data and the inducing points and Sigma_ip the covariance matrix of the inducing points
		* \param cross_cov_grad Derivative dC of C
		* \param sigma_ip_inv_cross_cov_T Sigma_ip^-1 C^T
		* \param sigma_ip_grad Derivative of Sigma_ip
		* \param sigma_ip_inv_cross_cov_T_X Sigma_ip^-1 C^T X
		* \param X Matrix with one row per data point
		* \param[out] low_rank_deriv_X d(C Sigma_ip^-1 C^T) X
		*/
		void CalcLowRankDerivativeTimes(const den_mat_t& cross_cov_grad,
			const den_mat_t& sigma_ip_inv_cross_cov_T,
			const den_mat_t& sigma_ip_grad,
			const den_mat_t& sigma_ip_inv_cross_cov_T_X,
			const den_mat_t& X,
			den_mat_t& low_rank_deriv_X) const;

		/*!
		* \brief Add the diagonal of Sigma - C Sigma_ip^-1 C^T of the 'fitc' preconditioner to a vector, where C is the cross-covariance
		*		between the data and the inducing points and Sigma_ip the covariance matrix of the inducing points
		* \param re_comp_cross_cov Component of C (its coordinates are those of the data)
		* \param sigma_ip_stable Sigma_ip with jitter
		* \param chol_ip_cross_cov L^-1 C^T, where L is the Cholesky factor of Sigma_ip
		* \param[in,out] fitc_diag Vector to which the diagonal is added
		*/
		void AddFITCResidualDiagonal(const RECompGP<den_mat_t>& re_comp_cross_cov,
			const den_mat_t& sigma_ip_stable,
			const den_mat_t& chol_ip_cross_cov,
			vec_t& fitc_diag) const;

		/*!
		* \brief Calculate dlog|Sigma W + I|/daux, using stochastic trace estimation and variance reduction.
		* \param deriv_information_aux_par Negative third derivative of the log-likelihood with respect to (i) two times the location parameter and (ii) an additional parameter of the likelihood
		* \param D_inv_plus_W_inv_diag Preconditioner "Sigma_inv_plus_BtWB": diagonal of (D^(-1) + W)^(-1)
		* \param diag_WI Preconditioner "piv_chol_on_Sigma": diagonal of W^(-1)
		* \param PI_Z Preconditioner "Sigma_inv_plus_BtWB": P^(-1) Z
		* \param WI_PI_Z Preconditioner "piv_chol_on_Sigma": W^(-1) P^(-1) Z
		* \param WI_WI_plus_Sigma_inv_Z Preconditioner "piv_chol_on_Sigma": W^(-1) (W^(-1) + Sigma)^(-1) Z
		* \param[out] d_detmll_d_aux_par Solution for dlog|Sigma W + I|/daux
		*/
		void CalcLogDetStochDerivAuxParVecchia(const vec_t& deriv_information_aux_par,
			const vec_t& D_inv_plus_W_inv_diag,
			const vec_t& diag_WI,
			const den_mat_t& PI_Z,
			const den_mat_t& WI_PI_Z,
			const den_mat_t& WI_WI_plus_Sigma_inv_Z,
			double& d_detmll_d_aux_par,
			const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i) const;

		// -------------------------------------------------------------------------------------------------------------
		// SSN-ALM helpers. The variables of the augmented Lagrangian (the residual variable 'z', the multiplier
		// 'lambda', and the active set 'A') all live on the observation scale; only the gradient 'Q b + Z^T lambda^+'
		// and the generalized Hessian 'Q + rho Z^T A Z' are formed on the scale of the modes. All of these are O(n)
		// componentwise operations, the linear solve with 'Q + rho Z^T A Z' is provided by the calling
		// 'FindModePostRandEffCalcMLL*' routine
		// -------------------------------------------------------------------------------------------------------------

		/*! \brief True if a refinement of the mode should be applied after the quasi-Newton mode finding */
		bool UseSSNALMRefinement() const {
			return mode_refinement_ != ModeRefinement::kNone && likelihood_type_ == "asymmetric_laplace" &&
				!iid_model_ && maxit_mode_newton_ > 0 && num_sets_re_ == 1;
		}

		/*! \brief True if the refinement is only run when the quasi-Newton mode violates the exact non-smooth KKT conditions */
		bool ModeRefinementIsGated() const {
			return mode_refinement_ == ModeRefinement::kSSNALMIfNeeded ||
				mode_refinement_ == ModeRefinement::kADMMSSNALMIfNeeded ||
				mode_refinement_ == ModeRefinement::kADMMIfNeeded;
		}

		/*! \brief True if the refinement starts with ADMM iterations at a fixed penalty */
		bool ModeRefinementUsesADMM() const {
			return mode_refinement_ == ModeRefinement::kADMMSSNALMIfNeeded ||
				mode_refinement_ == ModeRefinement::kADMMSSNALMAlways ||
				mode_refinement_ == ModeRefinement::kADMMIfNeeded ||
				mode_refinement_ == ModeRefinement::kADMMAlways;
		}

		/*! \brief True if the refinement contains semismooth Newton iterations along an augmented Lagrangian penalty ladder */
		bool ModeRefinementUsesSSNALM() const {
			return mode_refinement_ == ModeRefinement::kSSNALMIfNeeded ||
				mode_refinement_ == ModeRefinement::kSSNALMAlways ||
				mode_refinement_ == ModeRefinement::kADMMSSNALMIfNeeded ||
				mode_refinement_ == ModeRefinement::kADMMSSNALMAlways;
		}

		/*! \brief True if the design matrix Z that relates the latent variables to the observations is the identity */
		bool HasIdentityZ() const {
			return !use_random_effects_indices_of_data_ && !use_Z_;
		}

		/*!
		* \brief Bounds of the dual box B = prod_i [l_i, u_i] of the asymmetric Laplace likelihood, i.e., w_i / sigma times
		*			the subdifferential of the check loss rho_tau at 0: l_i = w_i (tau - 1) / sigma, u_i = w_i tau / sigma.
		*			Observations with a zero (effective) weight get the degenerate box {0}, which is correct since they do
		*			not contribute to the likelihood
		* \param[out] lower Lower bounds l, of length num_data_
		* \param[out] upper Upper bounds u, of length num_data_
		*/
		void CalcAsymLaplaceALMDualBounds(vec_t& lower,
			vec_t& upper) const {
			const double inv_scale = 1. / aux_pars_[0];
			lower.resize(num_data_);
			upper.resize(num_data_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.;
				lower[i] = w * (quantile_ - 1.) * inv_scale;
				upper[i] = w * quantile_ * inv_scale;
			}
		}//end CalcAsymLaplaceALMDualBounds

		/*!
		* \brief Componentwise proximal operator of sum_i w_i / sigma * rho_tau(z_i) with the penalty rho, i.e., the exact
		*			solution of the z-subproblem of the augmented Lagrangian, together with the implied multiplier and the
		*			generalized derivative (the active set).
		*			Note: an observation with w_i = 0 has the identity as its prox and must not enter the active set even
		*			though z_i = 0 whenever v_i = 0, which is why the active set is determined from the thresholds and the
		*			weight and not from a comparison of z_i with 0
		* \param v Argument of the prox, v = r - lambda / rho, of length num_data_
		* \param rho Penalty parameter of the augmented Lagrangian
		* \param[out] z Prox value
		* \param[out] lambda_plus Implied multiplier lambda^+ = rho (z - v)
		* \param[out] active Active set indicator A_i = 1{z_i = 0 and w_i > 0}
		*/
		void CalcAsymLaplaceALMProx(const vec_t& v,
			double rho,
			vec_t& z,
			vec_t& lambda_plus,
			vec_t& active) const {
			const double inv_rho_scale = 1. / (rho * aux_pars_[0]);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
			for (data_size_t i = 0; i < num_data_; ++i) {
				const double w = has_weights_ ? weights_[i] : 1.;
				const double a = w * quantile_ * inv_rho_scale, c = w * (1. - quantile_) * inv_rho_scale;
				if (v[i] > a) {
					z[i] = v[i] - a;
					active[i] = 0.;
				}
				else if (v[i] < -c) {
					z[i] = v[i] + c;
					active[i] = 0.;
				}
				else {
					z[i] = 0.;
					active[i] = (w > 0.) ? 1. : 0.;
				}
				lambda_plus[i] = rho * (z[i] - v[i]);
			}
		}//end CalcAsymLaplaceALMProx

		/*!
		* \brief Apply Z^T to a vector on the observation scale (identity, incidence matrix, or a general sparse Z)
		* \param v_data Vector of length num_data_
		* \param[out] Zt_v Vector of length dim_mode_
		*/
		void ApplyZtToDataVector(const vec_t& v_data,
			vec_t& Zt_v) const {
			if (use_random_effects_indices_of_data_) {
				Zt_v.resize(dim_mode_);
				ReduceToModeScale(v_data, Zt_v);
			}
			else if (use_Z_) {
				Zt_v = (*Zt_) * v_data;
			}
			else {
				Zt_v = v_data;
			}
		}//end ApplyZtToDataVector

		/*!
		* \brief Map the observation-scale active set of the semismooth Newton system to the representation that the
		*			'FindModePostRandEffCalcMLL*' routines use for 'information_ll_', i.e., aggregated with Z^T if Z is an
		*			incidence matrix and left on the data scale if a general sparse Z is used. The linear solve of a branch
		*			can then reuse its existing 'Sigma^-1 + Z^T W Z' algebra with W = rho * A
		* \param active Active set indicator of length num_data_
		* \param rho Penalty parameter of the augmented Lagrangian
		* \param[out] W_ssn Active-set curvature of length dim_deriv_ll_
		*/
		void AggregateActiveSetToInformationScale(const vec_t& active,
			double rho,
			vec_t& W_ssn) const {
			if (use_random_effects_indices_of_data_) {
				const vec_t rho_active = rho * active;
				W_ssn.resize(dim_mode_);
				ReduceToModeScale(rho_active, W_ssn);
			}
			else {
				W_ssn = rho * active;// data scale if use_Z_, identical to the scale of the modes otherwise
			}
		}//end AggregateActiveSetToInformationScale

		/*!
		* \brief Apply Z^T W Z to a vector on the scale of the modes, with W in the convention of 'information_ll_'
		* \param W_ssn Active-set curvature as returned by 'AggregateActiveSetToInformationScale'
		* \param x Vector of length dim_mode_
		* \param[out] out Vector of length dim_mode_
		*/
		void ApplyZtWZToModeVector(const vec_t& W_ssn,
			const vec_t& x,
			vec_t& out) const {
			if (use_Z_) {
				out = (*Zt_) * (W_ssn.cwiseProduct((*Zt_).transpose() * x));
			}
			else {// Z^T W Z is diagonal for Z = I and for an incidence matrix Z, for which W_ssn is already aggregated
				out = W_ssn.cwiseProduct(x);
			}
		}//end ApplyZtWZToModeVector

		/*!
		* \brief Residuals r = y - eta on the observation scale
		* \param y_data Response variable data
		* \param location_par Location parameter eta (random plus fixed effects)
		* \param[out] resid Residuals, of length num_data_
		*/
		void CalcAsymLaplaceResidual(const double* y_data,
			const double* location_par,
			vec_t& resid) const {
			resid.resize(num_data_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
			for (data_size_t i = 0; i < num_data_; ++i) {
				resid[i] = y_data[i] - location_par[i];
			}
		}//end CalcAsymLaplaceResidual

		/*!
		* \brief Normalized KKT residual of the exact non-smooth MAP problem, used as the gate after the quasi-Newton
		*			mode finding. For Z = I this is the exact natural residual ||Qb - Pi_B(Qb + r)|| / (1 + ||Qb||), which
		*			is zero if and only if 'mode_' is an exact MAP. For a general Z, Qb does not determine the
		*			observation-scale dual vector uniquely, and the endpoint subgradient alpha^F_i = u_i if r_i > 0 and
		*			l_i otherwise is used instead. That criterion can over-trigger the refinement when the exact solution
		*			needs an interior subgradient at a kink, but it can never certify a wrong mode
		* \param Qmode Q * mode_, i.e., the gradient of the prior quadratic
		* \param resid Residuals r = y - eta
		* \return Normalized KKT residual
		*/
		double CalcAsymLaplaceKKTResidual(const vec_t& Qmode,
			const vec_t& resid,
			vec_t& alpha) const {
			vec_t lower, upper;
			CalcAsymLaplaceALMDualBounds(lower, upper);
			if (HasIdentityZ()) {
				alpha = (Qmode + resid).cwiseMax(lower).cwiseMin(upper);
			}
			else {
				alpha.resize(num_data_);
#pragma omp parallel for schedule(static) if (num_data_ >= 128)
				for (data_size_t i = 0; i < num_data_; ++i) {
					alpha[i] = (resid[i] > 0.) ? upper[i] : lower[i];
				}
			}
			vec_t Zt_alpha;
			ApplyZtToDataVector(alpha, Zt_alpha);
			return (Qmode - Zt_alpha).norm() / (1. + Qmode.norm());
		}//end CalcAsymLaplaceKKTResidual

		/*!
		* \brief Try to certify that the current mode solves the non-smooth MAP problem exactly and, if that succeeds,
		*			store the certifying subgradient so that 'CalcFirstDerivLogLik' returns it instead of the endpoint
		*			convention. Two candidate duals are tried: the one produced by the augmented Lagrangian (which can
		*			certify an interior subgradient for a general Z) and, as a fallback, the projection / endpoint dual of
		*			'CalcAsymLaplaceKKTResidual'. Nothing is cached if neither is within the tolerance, so an unconverged
		*			refinement never advertises an exact score; the mode itself may still be returned, it is then simply
		*			an improved but not certified mode with the ordinary endpoint score
		* \param Qmode Q * mode_
		* \param resid Residuals r = y - eta at the current mode
		* \param alpha_alm Dual alpha = -lambda^+ of the augmented Lagrangian, empty if none is available
		* \return The KKT residual that describes the current mode
		*/
		double CertifyAsymLaplaceSubgradient(const vec_t& Qmode,
			const vec_t& resid,
			const vec_t& alpha_alm) {
			ssn_alm_exact_subgradient_valid_ = false;
			// The residual is recomputed here from the mode and the dual that are actually returned rather than taken
			//	from the iteration that produced them, so that the certification cannot be invalidated by any later
			//	change of the mode
			double kkt_alm = std::numeric_limits<double>::infinity();
			if ((data_size_t)alpha_alm.size() == num_data_) {
				kkt_alm = CalcAsymLaplaceDualKKTResidual(Qmode, resid, alpha_alm);
			}
			if (kkt_alm <= DELTA_CONV_SSN_ALM_) {
				ssn_alm_exact_subgradient_ = alpha_alm;
				ssn_alm_exact_subgradient_valid_ = true;
				SetFirstDerivLogLikFromDataScale(ssn_alm_exact_subgradient_);
				return kkt_alm;
			}
			vec_t alpha;
			const double kkt = CalcAsymLaplaceKKTResidual(Qmode, resid, alpha);
			if (kkt <= DELTA_KKT_GATE_SSN_ALM_) {
				ssn_alm_exact_subgradient_ = alpha;
				ssn_alm_exact_subgradient_valid_ = true;
				SetFirstDerivLogLikFromDataScale(ssn_alm_exact_subgradient_);
				return kkt;
			}
			return std::min(kkt, kkt_alm);
		}//end CertifyAsymLaplaceSubgradient

		/*!
		* \brief Violation of the exact optimality conditions of the non-smooth MAP problem by a given observation-scale
		*			dual: the normalized stationarity residual 'Qb = Z^T alpha' and the normalized complementarity residual
		*			'alpha in w / sigma * d rho_tau(r)'. Unlike 'CalcAsymLaplaceKKTResidual', which has to guess the dual,
		*			this is exact for a general Z and for a dual that is interior at a kink
		* \param Qmode Q * mode_
		* \param resid Residuals r = y - eta
		* \param alpha Observation-scale dual (alpha = -lambda^+ for a dual produced by the augmented Lagrangian)
		* \return max(eta_stationarity, eta_complementarity)
		*/
		double CalcAsymLaplaceDualKKTResidual(const vec_t& Qmode,
			const vec_t& resid,
			const vec_t& alpha) const {
			vec_t lower, upper;
			CalcAsymLaplaceALMDualBounds(lower, upper);
			vec_t Zt_alpha;
			ApplyZtToDataVector(alpha, Zt_alpha);
			const double eta_s = (Qmode - Zt_alpha).norm() / (1. + Qmode.norm());
			const vec_t p = (alpha + resid).cwiseMax(lower).cwiseMin(upper);
			const double eta_c = (alpha - p).norm() / (1. + alpha.norm());
			return std::max(eta_s, eta_c);
		}//end CalcAsymLaplaceDualKKTResidual

		/*!
		* \brief Stopping criterion of the outer augmented Lagrangian iterations: the optimality violation of the dual
		*			alpha = -lambda^+ plus the primal feasibility of the residual variable z of the subproblem. The primal
		*			term is internal to the augmented Lagrangian and is deliberately not part of the certification of the
		*			mode in 'CertifyAsymLaplaceSubgradient'
		* \param Qmode Q * mode_
		* \param resid Residuals r = y - eta
		* \param z Prox value
		* \param lambda_plus Implied multiplier
		* \return max(eta_stationarity, eta_complementarity, eta_primal)
		*/
		double CalcAsymLaplaceKKTResidualDual(const vec_t& Qmode,
			const vec_t& resid,
			const vec_t& z,
			const vec_t& lambda_plus) const {
			const double eta_p = (z - resid).norm() / (1. + resid.norm());
			return std::max(CalcAsymLaplaceDualKKTResidual(Qmode, resid, -lambda_plus), eta_p);
		}//end CalcAsymLaplaceKKTResidualDual

		/*!
		* \brief Reduced augmented Lagrangian phi(b) = 1/2 b^T Q b + sum_i w_i / sigma * rho_tau(z_i) + rho / 2 ||z - v||^2
		*			with v = r - lambda / rho and z = prox(v). This is the objective of the line search of the inner
		*			semismooth Newton iteration; it must not be replaced by the log-posterior of the original problem.
		*			Terms that are constant in b are omitted
		* \param mode Mode b
		* \param Qmode Q * b
		* \param v Argument of the prox
		* \param z Prox value
		* \param rho Penalty parameter of the augmented Lagrangian
		* \return Value of phi
		*/
		double CalcAsymLaplaceReducedALMObjective(const vec_t& mode,
			const vec_t& Qmode,
			const vec_t& v,
			const vec_t& z,
			double rho) const {
			const double inv_scale = 1. / aux_pars_[0];
			double loss = 0.;
			ParallelSumIf(num_data_ >= 128, num_data_, [&](data_size_t i, double& loss) {
				const double w = has_weights_ ? weights_[i] : 1.;
				const double diff = z[i] - v[i];
				loss += w * inv_scale * ((z[i] > 0.) ? quantile_ * z[i] : (quantile_ - 1.) * z[i]) + 0.5 * rho * diff * diff;
			}, loss);
			return 0.5 * mode.dot(Qmode) + loss;
		}//end CalcAsymLaplaceReducedALMObjective

		/*!
		* \brief Apply kink-wise clipping for the asymmetric Laplace likelihood.
		* \details For asymmetric Laplace, the log-likelihood is non-smooth at kinks where
		*          \f$y_i = \eta_i\f$ with \f$\eta_i = \text{location\_par}_i\f$.
		*          If a proposed update `mode_try` crosses a kink (indicator \f$1(y_i \le \eta_i)\f$ flips),
		*          we project the affected coordinate(s) to the kink and cross it only by a small \f$\varepsilon\f$.
		*          If `use_random_effects_indices_of_data_` is true, one mode component can correspond to multiple
		*          data points; then we project to the *last crossed* kink (in direction of motion) plus/minus \f$\varepsilon\f$
		* \note Only supports `num_sets_re_ == 1` and does not handle `use_Z_`
		* \param y_data Response vector
		* \param fixed_effects Fixed effects (can be nullptr)
		* \param mode_old Current mode
		* \param[out] mode_try Proposed mode, modified in-place if clipping occurs
		* \return True if any coordinate was clipped
		*/
		bool ApplyKinkClippingAsymLaplace(const double* y_data,
			const double* fixed_effects,
			const vec_t& mode_old,
			vec_t& mode_try) const {
			CHECK(kink_cliping_);
			const double eps_orthant = 1e-10;
			if (likelihood_type_ != "asymmetric_laplace") return false;
			if (use_Z_) return false; // not handled here (multiple random effects relate to the same data point)
			CHECK(num_sets_re_ == 1);
			if (!use_random_effects_indices_of_data_) {
				CHECK(dim_location_par_ == dim_mode_);
				CHECK(dim_mode_ == (int)num_data_);
				bool any_clipped = false;
#pragma omp parallel for schedule(static) if(num_data_ >= 128) reduction(||:any_clipped)
				for (data_size_t i = 0; i < num_data_; ++i) {
					const double fe = (fixed_effects != nullptr) ? fixed_effects[i] : 0.0;
					const double eta0 = mode_old[i] + fe;
					const double eta1 = mode_try[i] + fe;
					const bool ind0 = (y_data[i] <= eta0);
					const bool ind1 = (y_data[i] <= eta1);
					if (ind0 != ind1) {
						const double y = y_data[i];
						const double y_up = std::nextafter(y, std::numeric_limits<double>::infinity());
						const double y_dn = std::nextafter(y, -std::numeric_limits<double>::infinity());
						const double ulp = std::max(y_up - y, y - y_dn);
						const double eps = std::max(eps_orthant, ulp);
						const double eta_proj = y + (ind0 ? -eps : +eps);
						mode_try[i] = eta_proj - fe;
						any_clipped = true;
					}
				}
				return any_clipped;
			}
			else {//use_random_effects_indices_of_data_
				const int d = dim_mode_per_set_re_;
				CHECK(d > 0);
				// Build grouping once (CSR: indptr + indices)
				// re_group_indptr_[j]..re_group_indptr_[j+1] gives the data indices i belonging to RE coord j.
				if (!re_grouping_built_) {
					re_group_indptr_.assign((size_t)d + 1, (data_size_t)0);
					// Count
					for (data_size_t i = 0; i < num_data_; ++i) {
						const int j = random_effects_indices_of_data_[i];
						CHECK(j >= 0 && j < d);
						re_group_indptr_[(size_t)j + 1] += 1;
					}
					// Prefix sum
					for (int j = 0; j < d; ++j) {
						re_group_indptr_[(size_t)j + 1] += re_group_indptr_[(size_t)j];
					}
					re_group_indices_.assign((size_t)num_data_, (data_size_t)0);
					std::vector<data_size_t> write_ptr(re_group_indptr_.begin(), re_group_indptr_.end());
					for (data_size_t i = 0; i < num_data_; ++i) {
						const int j = random_effects_indices_of_data_[i];
						const data_size_t pos = write_ptr[(size_t)j]++;
						re_group_indices_[(size_t)pos] = i;
					}
					re_grouping_built_ = true;
				}
				// 1) direction per coordinate
				std::vector<int> dir((size_t)d, 0);
#pragma omp parallel for schedule(static) if(d >= 256)
				for (int j = 0; j < d; ++j) {
					const double m0 = mode_old[j];
					const double m1 = mode_try[j];
					dir[(size_t)j] = (m1 > m0) ? +1 : ((m1 < m0) ? -1 : 0);
				}
				// 2) scan groups per coordinate and project if crossing occurs
				bool any_clipped = false;
#pragma omp parallel for schedule(static) if(d >= 256) reduction(||:any_clipped)
				for (int j = 0; j < d; ++j) {
					const int dj = dir[(size_t)j];
					if (dj == 0) continue;
					const double m0 = mode_old[j];
					const double m1 = mode_try[j];
					const data_size_t start = re_group_indptr_[(size_t)j];
					const data_size_t end = re_group_indptr_[(size_t)j + 1];
					if (start == end) continue; // no data points mapped to this coord
					bool crossed_any = false;
					double t_last = (dj > 0)
						? -std::numeric_limits<double>::infinity()
						: std::numeric_limits<double>::infinity();
					// Scan all data points i that depend on mode[j]
					for (data_size_t p = start; p < end; ++p) {
						const data_size_t i = re_group_indices_[(size_t)p];
						const double fe = (fixed_effects != nullptr) ? fixed_effects[i] : 0.0;
						const double t = y_data[i] - fe; // kink threshold in mode-space
						// Crossing test (consistent with indicator = 1(y <= mode + fe))
						if (dj > 0) { // moving up
							if (m0 < t && m1 >= t) {
								if (!crossed_any || t > t_last) t_last = t;
								crossed_any = true;
							}
						}
						else {      // moving down
							if (m0 >= t && m1 < t) {
								if (!crossed_any || t < t_last) t_last = t;
								crossed_any = true;
							}
						}
					}
					if (!crossed_any) continue;
					// Project to last crossed kink +/- eps
					const double up = std::nextafter(t_last, std::numeric_limits<double>::infinity());
					const double dn = std::nextafter(t_last, -std::numeric_limits<double>::infinity());
					const double ulp = std::max(up - t_last, t_last - dn);
					const double eps = std::max(eps_orthant, ulp);
					mode_try[j] = t_last + (dj > 0 ? eps : -eps);
					any_clipped = true;
				}
				return any_clipped;
			}//end use_random_effects_indices_of_data_
		}//end ApplyKinkClippingAsymLaplace
		// // non-parallel version
		//bool ApplyKinkClippingAsymLaplace(const double* y_data,
		//	const double* fixed_effects,
		//	const vec_t& mode_old,
		//	vec_t& mode_try) const {
		//	CHECK(kink_cliping_);
		//	const double eps_orthant = 1E-10;
		//	if (likelihood_type_ != "asymmetric_laplace") return false;
		//	if (use_Z_) return false; // not handled here (multiple random effects relate to the same data point)
		//	CHECK(num_sets_re_ == 1);
		//	if (!use_random_effects_indices_of_data_) {
		//		CHECK(dim_location_par_ == dim_mode_);
		//		CHECK(dim_mode_ == (int)num_data_);
		//		bool any_clipped = false;
		//		for (data_size_t i = 0; i < num_data_; ++i) {
		//			const double fe = (fixed_effects != nullptr) ? fixed_effects[i] : 0.0;
		//			const double eta0 = mode_old[i] + fe;
		//			const double eta1 = mode_try[i] + fe;
		//			const bool ind0 = (y_data[i] <= eta0);
		//			const bool ind1 = (y_data[i] <= eta1);
		//			if (ind0 != ind1) {
		//				// cross the kink, but only by eps (end on the "new" side)
		//				const double y = y_data[i];
		//				double y_up = std::nextafter(y, std::numeric_limits<double>::infinity());
		//				double y_dn = std::nextafter(y, -std::numeric_limits<double>::infinity());
		//				double ulp = std::max(y_up - y, y - y_dn);
		//				double eps = std::max(eps_orthant, ulp);
		//				double eta_proj = y + (ind0 ? -eps : +eps);
		//				mode_try[i] = eta_proj - fe;
		//				any_clipped = true;
		//			}
		//		}
		//		return any_clipped;
		//	}
		//	else {//use_random_effects_indices_of_data_
		//		bool any_clipped = false;
		//		std::vector<int> dir(dim_mode_per_set_re_, 0);
		//		std::vector<unsigned char> has_crossed(dim_mode_per_set_re_, 0);
		//		std::vector<double> last(dim_mode_per_set_re_, 0.0);
		//		for (int j = 0; j < dim_mode_per_set_re_; ++j) {
		//			const double m0 = mode_old[j];
		//			const double m1 = mode_try[j];
		//			if (m1 > m0) { 
		//				dir[j] = +1; 
		//				last[j] = -std::numeric_limits<double>::infinity(); 
		//			}
		//			else if (m1 < m0) { 
		//				dir[j] = -1; 
		//				last[j] = +std::numeric_limits<double>::infinity(); 
		//			}
		//		}
		//		for (data_size_t i = 0; i < num_data_; ++i) {
		//			const int j = random_effects_indices_of_data_[i];
		//			CHECK(j >= 0 && j < dim_mode_per_set_re_);
		//			const int dj = dir[j];
		//			if (dj == 0) continue;
		//			const double m0 = mode_old[j];
		//			const double m1 = mode_try[j];
		//			const double fe = (fixed_effects != nullptr) ? fixed_effects[i] : 0.0;
		//			const double t = y_data[i] - fe;
		//			if (dj > 0) { // up
		//				if (m0 < t && m1 >= t) {
		//					if (!has_crossed[j] || t > last[j]) last[j] = t;
		//					has_crossed[j] = 1;
		//				}
		//			}
		//			else { // down
		//				if (m0 >= t && m1 < t) {
		//					if (!has_crossed[j] || t < last[j]) last[j] = t;
		//					has_crossed[j] = 1;
		//				}
		//			}
		//		}
		//		for (int j = 0; j < dim_mode_per_set_re_; ++j) {
		//			if (!has_crossed[j]) continue;
		//			const int dj = dir[j];
		//			const double t_last = last[j];
		//			double y_up = std::nextafter(t_last, std::numeric_limits<double>::infinity());
		//			double y_dn = std::nextafter(t_last, -std::numeric_limits<double>::infinity());
		//			double ulp = std::max(y_up - t_last, t_last - y_dn);
		//			double eps = std::max(eps_orthant, ulp);					
		//			double proj = t_last + (dj > 0 ? eps : -eps);// Move across the kink in the direction of travel
		//			mode_try[j] = proj;
		//			any_clipped = true;
		//		}
		//		return any_clipped;
		//	}//end use_random_effects_indices_of_data_
		//}//end ApplyKinkClippingAsymLaplace

		/*! \brief Number of data points */
		data_size_t num_data_;
		/*! \brief Number of sets of random effects / GPs. This is larger than 1, e.g., heteroscedastic models */
		int num_sets_re_ = 1;
		/*! \brief Number of sets of fixed effects (covariates / boosting scores). This is >= num_sets_re_; it is larger than num_sets_re_ for likelihoods
		*		 where some location parameter blocks are related to fixed effects only, without an associated random effect / GP (e.g., 'gaussian_heteroscedastic') */
		int num_sets_fixed_effects_ = 1;
		/*! \brief Dimension (= length) of mode_ */
		data_size_t dim_mode_;
		/*! \brief Dimension (= length) of mode_ per parameter / set of RE / GP */
		data_size_t dim_mode_per_set_re_;
		/*! \brief Dimension (= length) of location par = Z * mode + F(X) */
		data_size_t dim_location_par_;
		/*! \brief Dimension (= length) of first_deriv_ll_ and information_ll_ */
		data_size_t dim_deriv_ll_;
		/*! \brief Dimension (= length) of first_deriv_ll_ and information_ll_ per parameter / set of RE / GP */
		data_size_t dim_deriv_ll_per_set_re_;
		/*! \brief Posterior mode used for Laplace approximation */
		vec_t mode_;
		/*! \brief Saving a previously found value allows for reseting the mode when having a too large step size. */
		vec_t mode_previous_value_;
		/*! \brief Auxiliary variable a = ZSigmaZt^-1 * mode_b used for Laplace approximation */
		vec_t SigmaI_mode_;
		/*! \brief Saving a previously found value allows for reseting the mode when having a too large step size. */
		vec_t SigmaI_mode_previous_value_;
		/*! \brief Indicates whether the vector SigmaI_mode_ / a=ZSigmaZt^-1 is used or not */
		bool has_SigmaI_mode_;
		/*! \brief First derivatives of the log-likelihood. If use_random_effects_indices_of_data_, this corresponds to Z^T * first_deriv_ll, i.e., it length is dim_mode_ */
		vec_t first_deriv_ll_;
		/*! \brief First derivatives of the log-likelihood on the data scale of length num_data_. Auxiliary variable used only if use_random_effects_indices_of_data_ */
		vec_t first_deriv_ll_data_scale_;
		/*! \brief The diagonal of the (observed or expected) Fisher information for the log-likelihood (diagonal of matrix "W"). Usually, this consists of the second derivatives of the negative log-likelihood (= the observed FI). If use_random_effects_indices_of_data_, this corresponds to Z^T * information_ll, i.e., it length is dim_mode_ */
		vec_t information_ll_;
		/*! \brief The diagonal of the (observed or expected) Fisher information for the log-likelihood (diagonal of matrix "W") on the data scale of length num_data_. Usually, this consists of the second derivatives of the negative log-likelihood. This is an auxiliary variable used only if use_random_effects_indices_of_data_ */
		vec_t information_ll_data_scale_;
		/*! \brief The off-diagonal elements (if there are any) of the (observed or expected) Fisher information for the log-likelihood (diagonal of matrix "W"). Usually, this consists of the second derivatives of the negative log-likelihood (= the observed FI). If use_random_effects_indices_of_data_, this corresponds to Z^T * information_ll, i.e., it length is dim_mode_ */
		vec_t off_diag_information_ll_;
		/*! \brief The off-diagonal elements (if there are any) of the (observed or expected) Fisher information for the log-likelihood (diagonal of matrix "W") on the data scale of length num_data_. Usually, this consists of the second derivatives of the negative log-likelihood. This is an auxiliary variable used only if use_random_effects_indices_of_data_ */
		vec_t off_diag_information_ll_data_scale_;
		/*! \brief (used only if information_has_off_diagonal_) The Fisher information for the log-likelihood (diagonal of matrix "W"). Usually, this consists of the second derivatives of the negative log-likelihood (= the observed FI) */
		sp_mat_t information_ll_mat_;
		/*! \brief (used only if 'ModeJacobianDiffersFromInformation()') The observed Hessian of the negative log-likelihood wrt the mode, on the mode scale */
		sp_mat_t observed_hessian_ll_mat_;
		/*! \brief (used only if 'ModeJacobianDiffersFromInformation()') The diagonal of the observed Hessian of the negative log-likelihood on the data scale, of length num_data_ * num_sets_re_ */
		vec_t observed_hessian_ll_data_scale_;
		/*! \brief (used only if 'ModeJacobianDiffersFromInformation()') The off-diagonal of the observed Hessian of the negative log-likelihood on the data scale, of length num_data_ */
		vec_t observed_hessian_off_diag_ll_data_scale_;
		/*! \brief Diagonal of matrix Sigma^-1 + Zt * W * Z in Laplace approximation (used only in version 'GroupedRE' when there is only one random effect and ZtWZ is diagonal. Otherwise 'diag_SigmaI_plus_ZtWZ_' is used for grouped REs) */
		vec_t diag_SigmaI_plus_ZtWZ_;
		/*! \brief Cholesky factors of matrix Sigma^-1 + Zt * W * Z in Laplace approximation (used only in version'GroupedRE' if there is more than one random effect). */
		chol_cholmod_sp_mat_t chol_fact_SigmaI_plus_ZtWZ_grouped_;
		/*! \brief Cholesky factors of matrix Sigma^-1 + Zt * W * Z in Laplace approximation (used only in version 'Vecchia') */
		chol_cholmod_sp_mat_t chol_fact_SigmaI_plus_ZtWZ_vecchia_;
		/*!
		* \brief Cholesky factors of matrix B = I + Wsqrt *  Z * Sigma * Zt * Wsqrt in Laplace approximation (for version 'Stable')
		*       or of matrix B = Id + ZtWZsqrt * Sigma * ZtWZsqrt (for version 'OnlyOneGPCalculationsOnREScale')
		*/
		T_chol chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_;
		/*! \brief Cholesky factor of dense matrix used in Newton's method for finding mode (used in version 'FITC') */
		chol_den_mat_t chol_fact_dense_Newton_;
		/*! \brief If true, the pattern for the Cholesky factor (chol_fact_Id_plus_Wsqrt_Sigma_Wsqrt_, chol_fact_SigmaI_plus_ZtWZ_grouped_, or chol_fact_SigmaI_plus_ZtWZ_vecchia_) has been analyzed */
		bool chol_fact_pattern_analyzed_ = false;
		/*! \brief Cholesky factor of Sigma^-1 + observed Hessian, the Jacobian of the score whose root is the mode (used only if 'ModeJacobianDiffersFromInformation()') */
		chol_cholmod_sp_mat_t chol_fact_mode_jacobian_vecchia_;
		/*! \brief If true, the pattern for 'chol_fact_mode_jacobian_vecchia_' has been analyzed */
		bool chol_fact_mode_jacobian_pattern_analyzed_ = false;
		/*! \brief Relative residual below which an iterative solve with the mode Jacobian is accepted, see
		*		'ModeJacobianDiffersFromInformation'. This detects a breakdown of the conjugate gradient algorithm, which
		*		requires a positive definite matrix, and is deliberately not stricter than the convergence criterion of
		*		the algorithm itself */
		const double MODE_JACOBIAN_CG_RESIDUAL_TOL_ = 0.1;
		/*! \brief Default of 'delta_conv_mode_finding_' for 'gaussian_heteroscedastic_fixed_and_random', see 'SetPropertiesLikelihood()' */
		const double DELTA_CONV_MODE_FINDING_HETEROSCEDASTIC_ = 1e-10;
		/*! \brief If true, the mode has been initialized to 0 */
		bool mode_initialized_ = false;
		/*! \brief If true, the mode has been determined */
		bool mode_has_been_calculated_ = false;
		/*! \brief If true, the mode is currently zero (after initialization) */
		bool mode_is_zero_ = false;
		/*! \brief If true, NA or Inf has occurred during the last call to find mode */
		bool na_or_inf_during_last_call_to_find_mode_ = false;
		/*! \brief If true, NA or Inf has occurred during the second last call to find mode when mode_previous_value_ was calculated */
		bool na_or_inf_during_second_last_call_to_find_mode_ = false;
		/*! \brief Message of a Cholesky factorization that has failed in the last call to find the mode (empty if none has failed), see 'SetNAOrInfFailedCholeskyModeFinding()' */
		string_t failed_cholesky_mode_finding_message_;
		/*! \brief Normalizing constant of the log-likelihood (not all likelihoods have one) */
		double log_normalizing_constant_;
		/*! \brief If true, the function 'CalculateLogNormalizingConstant' has been called */
		bool normalizing_constant_has_been_calculated_ = false;
		/*! \brief Auxiliary quantities that do not depend on aux_pars_ for normalizing constant for likelihoods (not all likelihoods have one, for gamma this is sum( log(y) ) ) */
		double aux_log_normalizing_constant_;
		/*! \brief If true, the function 'CalculateAuxQuantLogNormalizingConstant' has been called */
		bool aux_normalizing_constant_has_been_calculated_ = false;
		/*! \brief If true, an incidendce matrix Z is used for duplicate locations and calculations are done on the random effects scale with the unique locations (used, e.g., for Vecchia) */
		bool use_random_effects_indices_of_data_ = false;
		/*! \brief Indices that indicate to which random effect every data point is related */
		const data_size_t* random_effects_indices_of_data_;
		/*! \brief True if Zt_ is used */
		bool use_Z_ = false;
		/*! \brief Zt Transpose Z^ T of random effects design matrix that relates latent random effects to observations / likelihoods(used only for multiple level grouped random effects) */
		const sp_mat_t* Zt_;
		/*! \brief True if there are only a single level grouped random effects */
		bool only_one_grouped_RE_ = false;
		/*! \brief True if there are weights */
		bool has_weights_ = false;
		/*! \brief Sample weights */
		const double* weights_;
		/*! \brief A learning rate for the likelihood for generalized Bayesian inference */
		double likelihood_learning_rate_ = 1.;
		/*! \brief Auxiliary weights for likelihood_learning_rate_ */
		vec_t weights_learning_rate_;
		/*! \brief If true, SigmaI_mode is always calculated  (currently not used) */
		bool save_SigmaI_mode_ = false;
		/*! \brief Indices of data points in grouped when the data is partitioned into groups of size group_size_ sorted according to the order of the mode  (currently not used) */
		std::vector<std::vector<data_size_t>> group_indices_data_;
		/*! \brief Group size if data is partitioned into groups (currently not used) */
		data_size_t group_size_ = 1000;
		/*! \brief Number of groups (currently not used) */
		data_size_t num_groups_partition_data_ = 0;
		/*! \brief True if group_indices_data_ has been determined for only_one_grouped_RE  */
		bool group_indices_data_only_one_grouped_RE_found_ = false;
		/*! \brief For saving fixed_effects pointer */
		const double* fixed_effects_ = nullptr;
		/*! \brief If true, this is an iid model without a random effects / GP component */
		bool iid_model_ = false;

		// -------------------------------------------------------------------------------------------------------------
		// SSN-ALM: exact non-smooth refinement of the posterior mode for the 'asymmetric_laplace' likelihood.
		// The (Fisher) quasi-Newton mode finding uses a smooth fixed-point iteration with the endpoint convention for the
		// score at the kinks of the check loss and can therefore stall at points that do not satisfy the exact
		// (sub-differential) MAP optimality conditions. If enabled, the mode is certified with an exact KKT check after
		// the quasi-Newton loop and, if the check fails, refined with a semismooth Newton method applied to the
		// subproblems of an augmented Lagrangian method, optionally warm started by an alternating direction method of
		// multipliers at a fixed penalty (see 'RefineModeAsymLaplaceSSNALM'). This makes the approximate marginal
		// likelihood a well-defined function of the parameters, i.e., independent of the path taken by the optimizer and
		// of the number of threads, at the price of additional linear solves during mode finding. This matters for
		// standard errors and for likelihood-based model comparison, but it does not necessarily improve predictive
		// accuracy; increasing 'max_num_restarts_lbfgs' can be a cheaper way of avoiding poor optima.
		// Note: the active-set curvature 'rho * Z^T A Z' of the semismooth Newton system, and the corresponding 'rho * Z^T Z'
		//		of the ADMM system, exist only to solve the augmented Lagrangian subproblem. They are not used as the
		//		curvature of the Laplace approximation.
		// -------------------------------------------------------------------------------------------------------------
		/*! \brief Options for refining the posterior mode after the quasi-Newton mode finding (currently 'asymmetric_laplace' only).
		The 'kADMM*' variants prepend an alternating direction method of multipliers to the semismooth Newton iterations, and
		'kADMMIfNeeded' / 'kADMMAlways' run that method alone (a baseline for measuring what the warm start contributes) */
		enum class ModeRefinement {
			kNone, kSSNALMIfNeeded, kSSNALMAlways, kADMMSSNALMIfNeeded, kADMMSSNALMAlways, kADMMIfNeeded, kADMMAlways
		};
		/*! \brief Selected mode refinement, set by 'ParseLikelihoodAliasModeRefinement' from the likelihood name */
		ModeRefinement mode_refinement_ = ModeRefinement::kNone;
		/*! \brief Multiplier of the augmented Lagrangian on the observation scale (length num_data_, not dim_mode_) */
		vec_t ssn_alm_lambda_;
		/*! \brief Tolerance of the normalized KKT residual below which the quasi-Newton mode is certified and returned */
		static constexpr double DELTA_KKT_GATE_SSN_ALM_ = 1e-6;
		/*! \brief Tolerance of the normalized KKT residuals for terminating the outer augmented Lagrangian iterations */
		static constexpr double DELTA_CONV_SSN_ALM_ = 1e-6;
		/*! \brief Maximal number of outer (multiplier update) iterations of the augmented Lagrangian method */
		static constexpr int MAXIT_SSN_ALM_OUTER_ = 10;
		/*! \brief Maximal number of inner semismooth Newton iterations per augmented Lagrangian subproblem */
		static constexpr int MAXIT_SSN_ALM_INNER_ = 20;
		/*! \brief Growth factor of the penalty parameter 'rho' after every outer iteration. The cost of the refinement
		is one factorization of the generalized Hessian per semismooth Newton step, and the total number of those steps
		turns out to be almost independent of this factor: a larger factor reaches the tolerance in fewer outer
		iterations, but each subproblem then jumps further and needs proportionally more Newton steps. Measured on a
		Vecchia Gaussian process, growth 2 -> 4 changed the number of factorizations from 15 to 13 at n = 2000 and from
		17 to 19 at n = 20000, that is the work is conserved. It is therefore left at the smaller, better conditioned
		value */
		static constexpr double SSN_ALM_RHO_GROWTH_ = 2.;
		/*! \brief Maximal penalty parameter, as a multiple of its initial value */
		static constexpr double SSN_ALM_RHO_MAX_MULT_ = 1e4;
		/*! \brief Maximal number of ADMM iterations when the method is used to warm start the semismooth Newton iterations.
		The penalty is held fixed there, so the generalized Hessian 'Q + rho Z^T Z' is the same in every one of these
		iterations and every branch factorizes it exactly once, whereas a semismooth Newton step costs one factorization.
		Measured on a Vecchia Gaussian process with n = 20000, a factorization takes as long as roughly 150 ADMM iterations,
		which is why the budget can be this generous */
		static constexpr int MAXIT_ADMM_WARM_START_ = 200;
		/*! \brief Maximal number of ADMM iterations when the method is used alone, without a semismooth Newton phase */
		static constexpr int MAXIT_ADMM_ALONE_ = 500;
		/*! \brief Relative residual tolerance for iterative linear solves in the ADMM phase when ADMM has to converge on
		its own, without a semismooth Newton phase after it. The convergence theory of inexact ADMM requires the errors of
		the subproblems to be summable, and a fixed relative error of one percent per solve violates that: at 1e-2 the
		iteration stagnates with a normalized KKT residual of 2e-2 after 200 iterations, whereas this value reproduces an
		exact sparse Cholesky solve of the same system to five significant digits */
		static constexpr double CG_REL_TOL_ADMM_ALONE_ = 1e-6;
		/*! \brief Relative residual tolerance for iterative linear solves in the ADMM phase when it only warm starts a
		semismooth Newton phase, which certifies the mode afterwards and therefore does not need an accurate ADMM iterate,
		only a useful mode and a useful penalty to hand over. Measured on the four iterative configurations of this branch
		(Vecchia n = 2000 and 20000, crossed random effects n = 50000 and 200000), this value reaches the same mode as
		'CG_REL_TOL_ADMM_ALONE_' to four or five significant digits at a third to a half of its cost, while 1e-2 is cheaper
		still but hands over an iterate poor enough that the combination ends up worse than the semismooth Newton phase
		alone at n = 20000 */
		static constexpr double CG_REL_TOL_ADMM_WARM_START_ = 1e-3;
		/*! \brief The ADMM iterations are stopped early when the KKT residual has not been reduced by at least this factor
		in each of the last 'NUM_STALL_ITER_ADMM_' iterations. There is deliberately no absolute handoff tolerance: the
		quasi-Newton mode that ADMM starts from is already good, so its KKT residual at the first iteration is problem
		dependent and much smaller than any fixed threshold that would be meaningful on another data set */
		static constexpr double STALL_FACTOR_ADMM_ = 0.999;
		/*! \brief Number of consecutive iterations without progress after which the ADMM iterations are stopped */
		static constexpr int NUM_STALL_ITER_ADMM_ = 5;
		/*! \brief Number of outer augmented Lagrangian iterations of the last call (diagnostics) */
		int num_it_mode_finding_ssn_alm_outer_ = 0;
		/*! \brief Total number of accepted semismooth Newton steps of the last call (diagnostics) */
		int num_it_mode_finding_ssn_ = 0;
		/*! \brief Number of ADMM iterations of the last call (diagnostics) */
		int num_it_mode_finding_admm_ = 0;
		/*! \brief Total number of conjugate gradient iterations of the last call, over all linear solves of the mode
		refinement (diagnostics). This is the quantity that decides between preconditioners: wall clock time at a large
		number of observations hides both convergence failures and a wrong convergence criterion */
		mutable int num_cg_it_mode_refinement_ = 0;
		/*! \brief True only while the ADMM phase is executing, used for its phase-specific iterative-solve tolerance */
		mutable bool ssn_alm_in_admm_phase_ = false;
		/*! \brief True if the multiplier of the last call was warm started from the previous call (diagnostics) */
		bool ssn_alm_lambda_was_warm_started_ = false;
		/*! \brief True if the KKT gate failed and the refinement was run in the last call (diagnostics) */
		bool ssn_alm_was_needed_ = false;
		/*! \brief Normalized KKT residual of the quasi-Newton mode of the last call (diagnostics, -1 if not calculated) */
		double ssn_alm_initial_kkt_resid_ = -1.;
		/*! \brief Normalized KKT residual of the returned mode of the last call (diagnostics, -1 if not calculated) */
		double ssn_alm_final_kkt_resid_ = -1.;
		/*! \brief Exact KKT subgradient alpha = -lambda^+ of the refined mode on the observation scale (see 'CalcFirstDerivLogLik') */
		vec_t ssn_alm_exact_subgradient_;
		/*! \brief True if 'ssn_alm_exact_subgradient_' corresponds to the current mode and must be used as the score */
		bool ssn_alm_exact_subgradient_valid_ = false;

		/*! \brief Type of likelihood  */
		string_t likelihood_type_ = "gaussian";
		/*! \brief Cached quantities derived from 'likelihood_type_' (see CacheLikelihoodTypeDerivedQuantities) */
		string_t regression_base_type_ = "gaussian";
		string_t egpd_base_type_ = "gaussian";
		EGPDVariant egpd_variant_ = EGPDVariant::kGPD;
		static constexpr double TWEEDIE_POWER_LOWER_ = 1.001;
		static constexpr double TWEEDIE_POWER_UPPER_ = 1.999;
		/*! \brief An estimated power closer than this to a bound of (TWEEDIE_POWER_LOWER_, TWEEDIE_POWER_UPPER_) gives a warning */
		static constexpr double TWEEDIE_POWER_BOUNDARY_TOL_ = 1e-3;
		double tweedie_sum_d_log_a_rho_ = 0.;
		double tweedie_sum_d_log_a_theta_ = 0.;
		// Snapshot of (phi, p) that the cached normalizer aggregates above correspond to; used to verify cache freshness in CalcGradNegLogLikAuxPars.
		double tweedie_cached_phi_ = std::numeric_limits<double>::quiet_NaN();
		double tweedie_cached_p_ = std::numeric_limits<double>::quiet_NaN();
		mutable bool tweedie_boundary_warning_issued_ = false;
		/*! \brief Cached properties of the Tweedie likelihoods (see CacheLikelihoodTypeDerivedQuantities) */
		bool is_tweedie_ = false;
		bool is_tweedie_joint_ = false;
		bool is_tweedie_varying_dispersion_ = false;
		bool is_tweedie_fixed_p_ = false;
		/*! \brief Per-observation derivatives of the log-normalizers of a varying-dispersion Tweedie likelihood wrt rho_i = log(phi_i)
		*		(without weights), the weighted sums of the log-normalizers and of their derivatives wrt the transformed power, and
		*		the (rho, y, p) they correspond to (see 'UpdateTweedieVaryingDispersionNormalizer') */
		mutable vec_t tweedie_vd_d_rho_;
		mutable double tweedie_vd_sum_log_a_ = 0.;
		mutable double tweedie_vd_sum_d_theta_ = 0.;
		mutable vec_t tweedie_vd_cache_rho_;
		mutable const double* tweedie_vd_cache_y_ = nullptr;
		mutable double tweedie_vd_cache_p_ = std::numeric_limits<double>::quiet_NaN();
		mutable bool tweedie_vd_cache_valid_ = false;
		/*! \brief Number of columns of 'additional_likelihood_data_' */
		int num_additional_likelihood_data_ = 0;
		/*! \brief Observation-level data required in addition to the response variable (column-major, num_data_ x num_additional_likelihood_data_), e.g. the number of events for the joint Tweedie likelihoods */
		const double* additional_likelihood_data_ = nullptr;
		/*! \brief Cache of the EGPD unit-scale moments and the aux-parameter snapshot they correspond to (see GetEGPDMoments) */
		EGPDMoments egpd_moments_cache_;
		std::array<double, kMaxEGPDAuxPars> egpd_moments_cache_aux_{};
		bool egpd_moments_cache_initialized_ = false;
		/*! \brief List of supported likelihoods */
		const std::set<string_t> SUPPORTED_LIKELIHOODS_{ "gaussian", "gaussian_latent", "bernoulli_probit", "bernoulli_logit", "binomial_probit", "binomial_logit", "quasi_bernoulli_probit", "quasi_bernoulli_logit",
			"poisson", "gamma", "tweedie", "tweedie_fixed_p", "tweedie_joint", "tweedie_joint_fixed_p", "tweedie_varying_dispersion", "tweedie_varying_dispersion_fixed_p", "tweedie_joint_varying_dispersion", "tweedie_joint_varying_dispersion_fixed_p", "negative_binomial", "negative_binomial_1", "beta", "t", "gaussian_heteroscedastic", "gaussian_heteroscedastic_fixed_and_random", "lognormal", "beta_binomial",
			"hurdle_gamma", "hurdle_lognormal", "zero_censored_power_transformed_normal", "zero_censored_power_transformed_normal_heteroscedastic",
			"zoctn", "zero_one_censored_transformed_beta", "zero_one_censored_shifted_gamma",
			"zero_censored_shifted_gamma", "zero_censored_shifted_gamma_varying_shape",
			"asymmetric_laplace", "gpd", "egpd_power", "egpd_power_mixture", "egpd_beta", "egpd_power_beta",
			"zero_inflated_poisson", "zero_inflated_negative_binomial", "zero_inflated_negative_binomial_1",
			"hurdle_gpd", "hurdle_egpd_power", "hurdle_egpd_power_mixture", "hurdle_egpd_beta", "hurdle_egpd_power_beta",
			"hurdle_regression_gamma", "hurdle_regression_lognormal", "hurdle_regression_gpd", "hurdle_regression_egpd_power",
			"hurdle_regression_egpd_power_mixture", "hurdle_regression_egpd_beta", "hurdle_regression_egpd_power_beta",
			"zero_inflated_regression_poisson", "zero_inflated_regression_negative_binomial", "zero_inflated_regression_negative_binomial_1",
			"gamma_varying_shape", "hurdle_gamma_varying_shape", "hurdle_regression_gamma_varying_shape" };
		/*! \brief List of likelihoods that work only for a standard Laplace approximation */
		const std::set<string_t> LIKELIHOODS_ONLY_LAPLACE_{ "binomial_probit", "binomial_logit", "binomial_logit", "quasi_bernoulli_probit", "quasi_bernoulli_logit", "gamma", "negative_binomial",
			"beta", "beta_binomial", "tweedie", "tweedie_fixed_p", "tweedie_joint", "tweedie_joint_fixed_p", "tweedie_varying_dispersion", "tweedie_varying_dispersion_fixed_p", "tweedie_joint_varying_dispersion", "tweedie_joint_varying_dispersion_fixed_p", "hurdle_gamma", "hurdle_lognormal", "zero_censored_power_transformed_normal",
			"zero_censored_power_transformed_normal_heteroscedastic", "zoctn", "zero_one_censored_transformed_beta", "zero_one_censored_shifted_gamma",
			"zero_censored_shifted_gamma", "zero_censored_shifted_gamma_varying_shape",
			"gpd", "egpd_power", "egpd_power_mixture", "egpd_beta", "egpd_power_beta",
			"hurdle_gpd", "hurdle_egpd_power", "hurdle_egpd_power_mixture", "hurdle_egpd_beta", "hurdle_egpd_power_beta",
			"hurdle_regression_gamma", "hurdle_regression_lognormal", "hurdle_regression_gpd", "hurdle_regression_egpd_power",
			"hurdle_regression_egpd_power_mixture", "hurdle_regression_egpd_beta", "hurdle_regression_egpd_power_beta",
			"gamma_varying_shape", "hurdle_gamma_varying_shape", "hurdle_regression_gamma_varying_shape" };
		/*! \brief Likelihoods for which the (quasi-)Fisher information may be used for mode finding (use_fisher_for_mode_finding_ = true) */
		const std::set<string_t> LIKELIHOODS_SUPPORTS_FISHER_MODE_FINDING_{ "t", "asymmetric_laplace", "negative_binomial_1",
			"zero_inflated_poisson", "zero_inflated_negative_binomial", "zero_inflated_negative_binomial_1",
			"zero_inflated_regression_poisson", "zero_inflated_regression_negative_binomial", "zero_inflated_regression_negative_binomial_1" };
		/*! \brief True if response variable has int type */
		bool has_int_label_;
		/*! \brief Number of additional parameters for likelihoods */
		int num_aux_pars_ = 0;
		/*! \brief Number of additional parameters for likelihoods that are estimated */
		int num_aux_pars_estim_ = 0;
		/*! \brief Additional parameters for likelihoods. For "gamma", aux_pars_[0] = shape parameter, for gaussian, aux_pars_[0] = 1 / sqrt(variance) */
		std::vector<double> aux_pars_;
		/*! \brief Additional parameters on original scale to avoid recaculating them everytime (aux_pars_ can be on a transformed scale in order that they are in (0,infty) */
		std::vector<double> aux_pars_original_;
		/*! \brief Names of additional parameters for likelihoods */
		std::vector<string_t> names_aux_pars_;
		/*! \brief True, if the function 'SetAuxPars' has been called */
		bool aux_pars_have_been_set_ = false;
		/*! \brief Type of approximation for non-Gaussian likelihoods */
		string_t approximation_type_ = "laplace";
		/*! \brief Type of approximation for non-Gaussian likelihoods defined by user */
		string_t user_defined_approximation_type_ = "none";
		/*! \brief List of supported approximations */
		const std::set<string_t> SUPPORTED_APPROX_TYPE_{ "laplace", "fisher_laplace", "triangular_kernel_curvature" };
		/*! \brief If true, 'information_ll_' could contain negative values */
		bool information_ll_can_be_negative_ = false;
		/*! \brief If true, 'information_ll_' could contain exact zeros */
		bool information_ll_can_be_exact_zero_ = false;
		/*! \brief True if a sample weight is zero, 'information_ll_' then contains exact zeros */
		bool has_zero_weights_ = false;
		/*! \brief If true, the (observed or expected) Fisher information ('information_ll_') changes in the mode finding algorithm (usually Newton's method) for the Laplace approximation */
		bool information_changes_during_mode_finding_ = true;
		/*! \brief If true, the (observed or expected) Fisher information ('information_ll_') changes after the mode finding algorithm (e.g., if Fisher-Laplace is used for mode finding but Laplace for the final likelihood calculation) */
		bool information_changes_after_mode_finding_ = true;
		/*! \brief If true, the derivative of the information wrt the mode is non-zero (it is zero, e.g., for a "gaussian" likelihood) */
		bool grad_information_wrt_mode_non_zero_ = true;
		/*! \brief True, if the derivative of the information wrt the mode can be zero for some points even though it is non-zero generally */
		bool grad_information_wrt_mode_can_be_zero_for_some_points_ = false;
		/*! \brief True, if the information has off-diagonal elements */
		bool information_has_off_diagonal_ = false;
		/*! \brief If true, the first covariance parameter is a multiplicative factor of the entire covariance matrix of a
		*		random effect component, which allows for shortcuts when calculating gradients. This is false, e.g., for the
		*		AR(1) multifidelity covariances, whose first variance parameter scales the low-fidelity component only */
		bool first_cov_par_scales_cov_mat_ = true;
		/*! \brief If true, the (expected) Fisher information is used for the mode finding */
		bool use_fisher_for_mode_finding_ = false;
		/*! \brief If true, the mode finding is continued with an (approximae) Hessian after convergence has been achieved with the Fisher information */
		bool continue_mode_finding_after_fisher_ = false;
		/*! \brief True, if the mode finding has been continued with an (approximae) Hessian after convergence has been achieved with the Fisher information */
		bool mode_finding_fisher_has_been_continued_ = false;
		/*! \brief True, if the user explicitly set the mode finding approach in 'ParseLikelihoodAliasModeFindingMethod' */
		bool user_defined_mode_finding_approach_ = false;
		/*! \brief If true, the relationship "D log_lik(b) - Sigma^-1 b = 0" at the mode is used for calculating predictive means */
		bool can_use_first_deriv_log_like_for_pred_mean_ = true;
		/*! \brief If true, the degrees of freedom (df) are also estimated for the "t" likelihood */
		bool estimate_df_t_ = true;
		/*! \brief Upper limit for initial degrees of freedom of the "t" likelihood from a model without random effects (see 'LimitInitialAuxParsFromModelWithoutRandomEffects') */
		static constexpr double MAX_INITIAL_DF_T_ = 10.;
		/*! \brief Upper limit for the initial power of the Tweedie likelihoods from a model without random effects (see 'LimitInitialAuxParsFromModelWithoutRandomEffects') */
		static constexpr double MAX_INITIAL_POWER_TWEEDIE_ = 1.9;
		/*! \brief If true, a Gaussian likelihood is estimated using this file */
		bool use_likelihoods_file_for_gaussian_ = false;
		/*! \brief If true, the function 'CalcFirstDerivInformationLocPar_PerSample' has been called before */
		bool first_deriv_information_loc_par_caluclated_ = false;
		/*! \brief If true, this likelihood requires latent predictive variances for predicting response means */
		bool need_pred_latent_var_for_response_mean_ = true;
		/*! \brief If true, a curvature / variance correction is applied in 'CalcInformationLogLik' when calculating the approximate information for prediction */
		bool diag_information_variance_correction_for_prediction_ = false;
		/*! \brief If true, 'diag_information_variance_correction_for_prediction_' is enabled for prediction, otherwise not */
		bool use_variance_correction_for_prediction_ = false;
		/*! \brief Type of predictive variance correction */
		string_t var_cor_pred_version_ = "freq_asymptotic";

		// PARAMETERS FOR QUANTILE REGRESSION
		/*! \brief Quantile for asymmetric Laplace distribution */
		double quantile_;
		/*! \brief Tolerance level for calculating sub-gradients (currently not used) */
		const double EPSILON_SUB_GRAD_ = 1e-8;
		double eps_sub_grad_scale_ = EPSILON_SUB_GRAD_;
		/*! \brief If true, kink-clipping is applied during mode finding forthe asymmetric_laplace likelihood */
		bool kink_cliping_ = false;
		mutable bool re_grouping_built_ = false;
		mutable std::vector<data_size_t> re_group_indptr_;
		mutable std::vector<data_size_t> re_group_indices_;

		// PARAMETERS FOR THE TKC APPROXIMATION
		/*! \brief Parameter that determines the curvature in the TKC approximation such that the log-likelihood and the quadratic approximation match well in a neighborhood of "size" delta_location_par_ around the location_par F(X) + Zb (= |ll(location_par) - ll(location_par + delta_location_par_)|). */
		double delta_location_par_ = 1e-6;
		/*! \brief If true, the delta_location_par_ is constant */
		bool const_delta_location_par_ = false;
		/*! \brief Minimal decrease in log-likelihood for automatic finding of delta_location_par_ in TKC approximation */
		double TKC_MIN_DECREASE_LOG_LIKE_ = 0.1;
		/*! \brief Value returned by 'GoodnessFit_TKC_approx' if minimal decrease in log-likelihood for automatic finding of delta_location_par_ in TKC approximation is not met */
		double GOODNESS_FIT_MIN_DECREASE_LOG_LIKE_NOT_MET_ = 1e98;
		/*! \brief delta_log_like_up_ = ll(location_par) - ll(location_par + delta_location_par_) (including sign) */
		double delta_log_like_up_;
		/*! \brief delta_log_like_down_ = ll(location_par) - ll(location_par - delta_location_par_) */
		double delta_log_like_down_;
		/*! \brief Sum of first derivatives of the log-likelihood (used only in special cases) */
		double sum_first_deriv_;

		// MODE FINDING PROPERTIES
		/*! \brief Maximal number of iteration done for finding posterior mode with Newton's method */
		int maxit_mode_newton_ = 1000;
		/*! \brief Number of iteration done for finding posterior mode in Laplace approximation */
		int num_it_mode_finding_ = 0;
		/*! \brief Used for checking convergence in mode finding algorithm (terminate if relative change in Laplace approx. is below this value) */
		double delta_conv_mode_finding_ = 1e-8;
		/*! \brief Maximal number of steps for which learning rate shrinkage is done in the ewton method for mode finding in Laplace approximation */
		int max_number_lr_shrinkage_steps_newton_ = 20;
		/*! \brief Maximal number of steps for which learning rate shrinkage is done in the quasi-Newton method for mode finding in Laplace approximation */
		int MAX_NUMBER_LR_SHRINKAGE_STEPS_QUASI_NEWTON_ = 20;
		/*! \brief If true, the mode can only change by 'MAX_CHANGE_MODE_NEWTON_' in Newton's method */
		bool cap_change_mode_newton_ = false;
		/*! \brief Maximally allowed change for mode in Newton's method for those likelihoods where a cap is enforced */
		double MAX_CHANGE_MODE_NEWTON_ = std::log(100.);
		/*! \brief If true, Armijo's condition is used to check whether there is sufficient increase during the mode finding */
		bool armijo_condition_ = true;
		/*! \brief Constant c for Armijo's condition. Needs to be in (0,1) */
		double c_armijo_ = 1e-4;

		// MATRIX INVERSION PROPERTIES
		/*! \brief Matrix inversion method */
		string_t matrix_inversion_method_;
		/*! \brief Maximal number of iterations for conjugate gradient algorithm */
		int cg_max_num_it_;
		/*! \brief Maximal number of iterations for conjugate gradient algorithm when being run as Lanczos algorithm for tridiagonalization */
		int cg_max_num_it_tridiag_;
		/*! \brief Tolerance level for L2 norm of residuals for checking convergence in conjugate gradient algorithm when being used for parameter estimation */
		double cg_delta_conv_;
		/*! \brief Tolerance level for L2 norm of residuals for checking convergence in conjugate gradient algorithm when being used for prediction */
		double cg_delta_conv_pred_;
		/*! \brief Default tolerance for the linear solves that provide the implicit derivatives in the gradient of
		the Laplace approximation. These need a tighter tolerance than the mode finding, since their error enters
		the gradient directly. See 'CgDeltaConvImplicitDeriv' */
		const double CG_DELTA_CONV_IMPLICIT_DERIV_DEFAULT_ = 1e-3;
		/*! \brief Tolerance for the implicit-derivative solves: the default above, or 'cg_delta_conv_' when the
		user asked for something tighter. Deliberately independent of the prediction settings */
		double CgDeltaConvImplicitDeriv() const {
			return std::min(CG_DELTA_CONV_IMPLICIT_DERIV_DEFAULT_, cg_delta_conv_);
		}
		/*! \brief Stopping rule and tolerances of the conjugate gradient algorithm when being used for parameter estimation */
		CGConvergenceParams cg_convergence_params_;
		/*! \brief Stopping rule and tolerances of the conjugate gradient algorithm when being used for prediction */
		CGConvergenceParams cg_convergence_params_pred_;
		/*! \brief Number of random vectors (e.g., Rademacher) for stochastic approximation of the trace of a matrix */
		int num_rand_vec_trace_;
		/*! \brief If true, random vectors (e.g., Rademacher) for stochastic approximation of the trace of a matrix are sampled only once at the beginning of Newton's method for finding the mode in the Laplace approximation and are then reused in later trace approximations, otherwise they are sampled every time a trace is calculated */
		bool reuse_rand_vec_trace_;
		/*! \brief Seed number to generate random vectors (e.g., Rademacher) */
		int seed_rand_vec_trace_;
		/*! \brief Type of preconditioner used for conjugate gradient algorithms */
		string_t cg_preconditioner_type_;
		/*! \brief Rank of the FITC and pivoted Cholesky preconditioners in conjugate gradient algorithms */
		int fitc_piv_chol_preconditioner_rank_;
		/*! \brief Rank of the matrix for approximating predictive covariance matrices obtained using the Lanczos algorithm */
		int rank_pred_approx_matrix_lanczos_;
		/*! \brief Number of samples when simulation is used for calculating predictive variances */
		int nsim_var_pred_;
		/*! \brief If true, cg_max_num_it and cg_max_num_it_tridiag are reduced by 2/3 (multiplied by 1/3) for the mode finding of the Laplace approximation in the first gradient step when finding a learning rate that reduces the ll */
		bool reduce_cg_max_num_it_first_optim_step_ = true;
		/*! \brief Number of CG steps when the CG method was last run */
		int num_cg_steps_last_ = 0;
		/*! \brief Number of CG steps when the CG method was last run for SLQ */
		int num_cg_steps_tridiag_last_ = 0;
		/*! \brief Statistics of the runs of the conjugate gradient algorithm with one right-hand side, see 'RecordCGRun()' */
		CGStatistics cg_statistics_;
		/*! \brief Statistics of the runs of the conjugate gradient algorithm with several right-hand sides, see 'RecordCGRun()' */
		CGStatistics cg_statistics_tridiag_;
		/*! \brief Number of nonzeros of the Cholesky factor of Sigma^-1 + W, see 'FlopsFactorizationVecchia()' */
		double nnz_factor_vecchia_ = 0.;
		/*! \brief True if 'flops_factorization_vecchia_' has been determined, see 'FlopsFactorizationVecchia()' */
		bool flops_factorization_vecchia_determined_ = false;
		/*! \brief Hash of the sparsity pattern of B for which 'flops_factorization_vecchia_' has been determined */
		uint64_t pattern_hash_flops_factorization_vecchia_ = 0;
		/*! \brief Floating-point operations of a Cholesky factorization of Sigma^-1 + W (0 if not determined), see 'FlopsFactorizationVecchia()' */
		double flops_factorization_vecchia_ = 0.;
		/*! \brief Statistics of the mode findings, see 'GetModeFindingStatistics()' */
		CGStatistics mode_finding_statistics_;
		/*! \brief Statistics of the runs of the conjugate gradient algorithm for the Newton steps of the mode finding, see 'GetCGStatisticsNewton()' */
		CGStatistics cg_statistics_newton_;
		/*! \brief True while the conjugate gradient algorithm solves the system of a Newton step of the mode finding, see 'RecordCGRun()' */
		bool cg_runs_for_newton_step_ = false;
		/*! \brief See 'NumFactorizationsCholeskyEquivalent()' */
		double num_factorizations_cholesky_equivalent_ = 0.;

		//ITERATIVE MATRIX INVERSION + VECCIA APPROXIMATION
		//A) ROW-MAJOR MATRICES OF VECCIA APPROXIMATION
		/*! \brief Row-major matrix of the Veccia-matrix B*/
		sp_mat_rm_t B_rm_;
		/*! \brief Row-major matrix of the Veccia-matrix D_inv*/
		sp_mat_rm_t D_inv_rm_;
		/*! \brief Row-major matrix of B^T D^(-1)*/
		sp_mat_rm_t B_t_D_inv_rm_;
		/*!
		* \brief Incremented whenever B_rm_, B_t_D_inv_rm_, or D_inv_B_rm_ change, so that their copies on the GPU are updated. For the
		*		VIF approximation, also the copy of the low-rank factor of the mode finding (chol_ip_cross_cov) is updated with it
		*/
		int64_t vecchia_factors_version_ = 0;
		/*! \brief Incremented whenever D_inv_plus_W_B_rm_ changes */
		int64_t vadu_preconditioner_version_ = 0;
		/*! \brief Incremented whenever diagonal_approx_inv_preconditioner_ and chol_fact_woodbury_preconditioner_ of the "fitc" preconditioner change */
		int64_t fitc_preconditioner_version_ = 0;
		/*! \brief If true, the GPU is used where it is supported, see 'SetUseGPU()' */
		bool use_gpu_ = false;
#ifdef USE_CUDA_GP
		/*! \brief Copies of the operators of the conjugate gradient algorithms on the GPU (B_rm_, B_t_D_inv_rm_, and D_inv_plus_W_B_rm_, or SigmaI_plus_ZtWZ_rm_ and its preconditioner) and their work space there */
		CGDevice cg_device_;
#endif
#ifdef USE_CUDSS
		/*! \brief Cholesky factor of Sigma^-1 + W of the Vecchia-Laplace approximation on the GPU, see 'FactorizeSigmaIPlusWVecchia()' */
		SparseCholeskyDevice chol_fact_SigmaI_plus_ZtWZ_vecchia_gpu_;
		/*! \brief Row pointers of the lower triangle of Sigma^-1 + W in CSR format for the factorization on the GPU */
		std::vector<int> chol_vecchia_gpu_lower_row_ptr_;
		/*! \brief If true, the last factorization of Sigma^-1 + W exists only on the GPU, and SigmaI_plus_W_vecchia_ is its matrix after the mode finding */
		bool chol_fact_vecchia_on_gpu_only_ = false;
		/*! \brief Sigma^-1 + W of the last factorization on the GPU, for its factorization on the CPU when a calculation after the mode finding needs it */
		sp_mat_t SigmaI_plus_W_vecchia_;
		/*! \brief If true, the GPU has failed, and Sigma^-1 + W is factorized on the CPU */
		bool chol_vecchia_gpu_failed_ = false;
#endif

		//ITERATIVE MATRIX INVERSION + RANDOM EFFECTS
		/*! \brief Row-major version of Inverse covariance matrix of latent random effect. */
		sp_mat_rm_t SigmaI_plus_ZtWZ_rm_;
		/*! \brief Incremented whenever SigmaI_plus_ZtWZ_rm_ and its preconditioner change, so that their copies on the GPU are updated */
		int64_t re_system_version_ = 0;
		/*! Matrix to store (Sigma^(-1) + Z^T W Z)^(-1) (z_1, ..., z_t) calculated in CGTridiagRandomEffects() for later use in the stochastic trace approximation when calculating the gradient*/
		den_mat_t SigmaI_plus_ZtWZ_inv_RV_;
		/*! \brief For SSOR preconditioner - lower.triangular(Sigma^-1 + Z^T W Z) times diag(Sigma^-1 + Z^T W Z)^(-0.5)*/
		sp_mat_rm_t P_SSOR_L_D_sqrt_inv_rm_;
		/*! \brief For SSOR preconditioner - diag(Sigma^-1 + Z^T W Z)^(-1)*/
		vec_t P_SSOR_D_inv_;
		/*! \brief For ZIC preconditioner - sparse cholesky factor L of matrix L L^T approx (Sigma^-1 + Z^T W Z)*/
		sp_mat_rm_t L_SigmaI_plus_ZtWZ_rm_;
		/*! \brief For diagonal preconditioner - diag(Sigma^-1 + Z^T W Z)^(-1)*/
		vec_t SigmaI_plus_ZtWZ_inv_diag_;
		/*! \brief If true, 'CalcSigmaIPlusZtWZ()' sums the stored contributions instead of calculating a sparse matrix product */
		bool use_ZtWZ_contrib_ = false;
		/*! \brief Sparsity pattern of Sigma^-1 + Z^T W Z, see 'CalcSigmaIPlusZtWZ()' */
		sp_mat_t SigmaI_plus_ZtWZ_pattern_;
		/*! \brief Entry p of 'SigmaI_plus_ZtWZ_pattern_' is the sum of the contributions ZtWZ_contrib_start_[p], ..., ZtWZ_contrib_start_[p + 1] - 1 */
		std::vector<int> ZtWZ_contrib_start_;
		/*! \brief Observation i of a contribution Z^T(k, i) W_i Z(i, l) */
		std::vector<int> ZtWZ_contrib_obs_;
		/*! \brief Positions of Z^T(k, i) and Z^T(l, i) of a contribution in the values of 'Zt_' */
		std::vector<int> ZtWZ_contrib_pos_row_;
		std::vector<int> ZtWZ_contrib_pos_col_;
		/*! \brief Positions of the entries of Sigma^-1 in 'SigmaI_plus_ZtWZ_pattern_' and in its row-major storage */
		std::vector<int> SigmaI_pos_in_pattern_;
		std::vector<int> SigmaI_pos_in_pattern_rm_;
		/*! \brief Incremented whenever 'SigmaI_plus_ZtWZ_pattern_' and the contributions are determined again */
		int64_t SigmaI_plus_ZtWZ_pattern_version_ = 0;
		/*! \brief Version of 'SigmaI_plus_ZtWZ_pattern_' whose sparsity pattern 'SigmaI_plus_ZtWZ_rm_' has, or -1 if it has been calculated without the contributions */
		int64_t SigmaI_plus_ZtWZ_rm_pattern_version_ = -1;
		/*! \brief Version of 'SigmaI_plus_ZtWZ_pattern_' for which 'P_SSOR_L_D_sqrt_inv_rm_' and 'P_SSOR_diag_pos_' have been determined, or -1 */
		int64_t P_SSOR_pattern_version_ = -1;
		/*! \brief Positions of the diagonal entries in the values of 'SigmaI_plus_ZtWZ_rm_' */
		std::vector<int> P_SSOR_diag_pos_;
		/*! \brief Sparsity pattern of Sigma^-1 and the matrix Z^T for which 'SigmaI_plus_ZtWZ_pattern_' has been determined */
		std::vector<int> SigmaI_pattern_outer_;
		std::vector<int> SigmaI_pattern_inner_;
		const sp_mat_t* Zt_of_SigmaI_plus_ZtWZ_pattern_ = nullptr;
		int num_entries_Zt_of_pattern_ = 0;

		//B) RANDOM VECTOR VARIABLES
		/*! See counter for parallel RNG */
		uint64_t cg_generator_counter_ = 0;
		/*! If reuse_rand_vec_trace_ is true and rand_vec_trace_I_ has been generated for the first time, then saved_rand_vec_trace_ is set to true */
		bool saved_rand_vec_trace_ = false;
		/*! Matrix of random vectors (r_1, r_2, r_3, ...) with Cov(r_i) = I, r_i is of dimension num_data, and t = num_rand_vec_trace_ */
		den_mat_t rand_vec_trace_I_;
		/*! Matrix of random vectors (r_1, r_2, r_3, ...) with Cov(r_i) = I, r_i is of dimension fitc_piv_chol_preconditioner_rank_, and t = num_rand_vec_trace_. This is used only if cg_preconditioner_type_ == "pivoted_cholesky" */
		den_mat_t rand_vec_trace_I2_;
		/*! Matrix of random vectors (r_1, r_2, r_3, ...) with Cov(r_i) = I, r_i is of dimension fitc_piv_chol_preconditioner_rank_, and t = num_rand_vec_trace_. This is used only if cg_preconditioner_type_ == "pivoted_cholesky" */
		den_mat_t rand_vec_trace_I3_;
		/*! Matrix Z of random vectors (z_1, ..., z_t) with Cov(z_i) = P (P being the preconditioner matrix), z_i is of dimension num_data, and t = num_rand_vec_trace_ */
		den_mat_t rand_vec_trace_P_;
		/*! Matrix to store (Sigma^(-1) + W)^(-1) (z_1, ..., z_t) calculated in CGTridiagVecchiaLaplace() for later use in the stochastic trace approximation when calculating the gradient*/
		den_mat_t SigmaI_plus_W_inv_Z_;
		/*! Matrix to store (W^(-1) + Sigma)^(-1) (z_1, ..., z_t) calculated in CGTridiagVecchiaLaplace_Version_SigmaPlusWinv() for later use in the stochastic trace approximation when calculating the gradient*/
		den_mat_t WI_plus_Sigma_inv_Z_;

		//C) PRECONDITIONER VARIABLES
		/*! \brief piv_chol_on_Sigma: matrix of dimension nxk with rank(Sigma_L_k_) <= fitc_piv_chol_preconditioner_rank generated in re_model_template.h*/
		den_mat_t Sigma_L_k_;
		/*! \brief piv_chol_on_Sigma: Factor E of matrix EE^T = (I_k + Sigma_L_k_^T W Sigma_L_k_)*/
		chol_den_mat_t chol_fact_I_k_plus_Sigma_L_kt_W_Sigma_L_k_vecchia_;
		/*! \brief Sigma_inv_plus_BtWB (P = B^T (D^(-1) + W) B): matrix that contains the product (D^(-1) + W) B */
		sp_mat_rm_t D_inv_plus_W_B_rm_;
		/*! \brief Information that was used for finding the mode (e.g., the Fisher information) if it is replaced by another one
		*		(e.g., the observed Hessian) after the mode finding with iterative methods, see 'InformationForPreconditioner()'.
		*		Empty otherwise */
		vec_t information_ll_mode_finding_;
		/*! \brief zero_infill_incomplete_cholesky (P = L^T L): sparse cholesky factor L of matrix L^T L =  B^T D^(-1) B + W*/
		sp_mat_rm_t L_SigmaI_plus_W_rm_;
		/*! \brief B of vecchia preconditioner */
		sp_mat_rm_t B_vecchia_pc_rm_;
		/*! \brief D_inv of vecchia preconditioner */
		sp_mat_t D_inv_vecchia_pc_;
		/*! \brief Key: labels of independent realizations of REs/GPs, values: Diagonal of residual covariance matrix (Preconditioner) */
		vec_t diagonal_approx_preconditioner_;
		/*! \brief Key: labels of independent realizations of REs/GPs, values: Inverse of diagonal of residual covariance matrix (Preconditioner) */
		vec_t diagonal_approx_inv_preconditioner_;
		/*! \brief Key: labels of independent realizations of REs/GPs, values: Cholesky decompositions of matrix sigma_ip + cross_cov^T * D^-1 * cross_cov used in Woodbury identity where D is given by the Preconditioner */
		chol_den_mat_t chol_fact_woodbury_preconditioner_;
		/*! \brief Sigma_ip */
		den_mat_t sigma_ip_stable_;
		/*! \brief Sigma_ip^(-1/2) Sigma_mn */
		den_mat_t chol_ip_cross_cov_;
		/*! \brief Cholesky decompositions of inducing points matrix sigma_ip */
		chol_den_mat_t chol_fact_sigma_ip_;
		/*! \brief Doubled Woodbury */
		den_mat_t sigma_woodbury_woodbury_;
		/*! \brief Cholesky decompositions of doubled Woodbury */
		chol_den_mat_t chol_fact_sigma_woodbury_woodbury_;
		/*! \brief Matrix D^(-1) B Sigma_nm */
		den_mat_t D_inv_B_cross_cov_;
		/*! \brief Row-major matrix D^(-1) B*/
		sp_mat_rm_t D_inv_B_rm_;

		// VARIABLES FOR SAMPLING FROM THE LAPLACE-APPROXIMATED POSTERIOR
		/*! \brief If true, samples are generated from the Laplace-approximated posterior after the mode is found */
		bool sample_from_posterior_after_mode_finding_ = false;
		/*! \brief True if samples have been generated from the Laplace-approximated posterior */
		bool rand_vec_sim_post_calculated_ = false;
		/*! \brief Number of random vectors (e.g., Rademacher) for sampling from the Laplace-approximated posterior */
		int num_rand_vec_sim_post_ = 100;
		/*! Matrix of random vectors (r_1, r_2, r_3, ...) with samples from the Laplace-approximated posterior */
		den_mat_t rand_vec_sim_post_;
		/*! Matrix with iid normal random vectors for sampling from the Laplace-approximated posterior */
		den_mat_t rand_vec_I_sim_post_;
		/*! Second set of iid normal random vectors for sampling from the Laplace-approximated posterior (e.g., for iterative methods) */
		den_mat_t rand_vec_I_2_sim_post_;
		/*! Second set of iid normal random vectors for sampling from the Laplace-approximated posterior (e.g., for iterative methods) */
		den_mat_t rand_vec_I_3_sim_post_;
		/*! If true, the mean is added for sampling from the Laplace-approximated posterior (otherwise the mean of the samples is 0)  */
		bool add_mean_sim_post_ = true;
		/*! Constant by whose square the the covariance of the posterior is multiplied with */
		double c_mult_sim_post_ = 1.;
		/*! Vector of length num_rand_vec_sim_post_ with sums of squared random vectors from the Laplace-approximated posterior minus the mean / mode */
		std::vector<double> sum_sq_rand_vec_sim_post_zero_mean_;
		/*! \brief If true, iid normal random vectors for sampling from the Laplace-approximated posterior are sampled only once and are then reused later */
		bool reuse_rand_vec_I_sim_post_ = true;
		/*! If reuse_rand_vec_I_sim_post_ is true and rand_vec_I_sim_post_ has been generated for the first time, then sampled_rand_vec_I_sim_post_ is set to true */
		bool sampled_rand_vec_I_sim_post_ = false;

		/*! \brief Order of the (adaptive) Gauss-Hermite quadrature */
		int order_GH_ = 30;
		/*!
		\brief Nodes and weights for the Gauss-Hermite quadrature
		Source: https://keisan.casio.com/exec/system/1281195844

		Can also be computed using the following Python code:
		import numpy as np
		from scipy.special import roots_hermite

		N = 30  # Number of quadrature points
		nodes, weights = roots_hermite(N)
		adaptive_weights = weights * np.exp(nodes**2)

		*/
		const std::vector<double> GH_nodes_ = { -6.863345293529891581061,
										-6.138279220123934620395,
										-5.533147151567495725118,
										-4.988918968589943944486,
										-4.48305535709251834189,
										-4.003908603861228815228,
										-3.544443873155349886925,
										-3.099970529586441748689,
										-2.667132124535617200571,
										-2.243391467761504072473,
										-1.826741143603688038836,
										-1.415527800198188511941,
										-1.008338271046723461805,
										-0.6039210586255523077782,
										-0.2011285765488714855458,
										0.2011285765488714855458,
										0.6039210586255523077782,
										1.008338271046723461805,
										1.415527800198188511941,
										1.826741143603688038836,
										2.243391467761504072473,
										2.667132124535617200571,
										3.099970529586441748689,
										3.544443873155349886925,
										4.003908603861228815228,
										4.48305535709251834189,
										4.988918968589943944486,
										5.533147151567495725118,
										6.138279220123934620395,
										6.863345293529891581061 };
		const std::vector<double> GH_weights_ = { 2.908254700131226229411E-21,
										2.8103336027509037088E-17,
										2.87860708054870606219E-14,
										8.106186297463044204E-12,
										9.1785804243785282085E-10,
										5.10852245077594627739E-8,
										1.57909488732471028835E-6,
										2.9387252289229876415E-5,
										3.48310124318685523421E-4,
										0.00273792247306765846299,
										0.0147038297048266835153,
										0.0551441768702342511681,
										0.1467358475408900997517,
										0.2801309308392126674135,
										0.386394889541813862556,
										0.3863948895418138625556,
										0.2801309308392126674135,
										0.1467358475408900997517,
										0.0551441768702342511681,
										0.01470382970482668351528,
										0.002737922473067658462989,
										3.48310124318685523421E-4,
										2.938725228922987641501E-5,
										1.579094887324710288346E-6,
										5.1085224507759462774E-8,
										9.1785804243785282085E-10,
										8.10618629746304420399E-12,
										2.87860708054870606219E-14,
										2.81033360275090370876E-17,
										2.9082547001312262294E-21 };
		const std::vector<double> adaptive_GH_weights_ = { 0.83424747101276179534,
										0.64909798155426670071,
										0.56940269194964050397,
										0.52252568933135454964,
										0.491057995832882696506,
										0.46837481256472881677,
										0.45132103599118862129,
										0.438177022652683703695,
										0.4279180629327437485828,
										0.4198950037368240886418,
										0.413679363611138937184,
										0.4089815750035316024972,
										0.4056051233256844363121,
										0.403419816924804022553,
										0.402346066701902927115,
										0.4023460667019029271154,
										0.4034198169248040225528,
										0.4056051233256844363121,
										0.4089815750035316024972,
										0.413679363611138937184,
										0.4198950037368240886418,
										0.427918062932743748583,
										0.4381770226526837037,
										0.45132103599118862129,
										0.46837481256472881677,
										0.4910579958328826965056,
										0.52252568933135454964,
										0.56940269194964050397,
										0.64909798155426670071,
										0.83424747101276179534 };

		const char* NA_OR_INF_WARNING_ = "Mode finding algorithm for Laplace approximation: NA or Inf occurred. "
			"This is not necessary a problem as it might have been the cause of a too large learning rate which, "
			"consequently, might have been decreased by the optimization algorithm ";
		const char* CANNOT_CALC_STDEV_ERROR_ = "Cannot calculate standard deviations for the regression coefficients since "
			"the marginal likelihood is numerically unstable (NA or Inf) in a neighborhood of the optimal values. "
			"The likely reason for this is that the marginal likelihood is very flat. "
			"If you include an intercept in your model, you can try estimating your model without an intercept (and excluding variables that are almost constant) ";
		const char* NA_OR_INF_ERROR_ = "NA or Inf occurred in the mode finding algorithm for the Laplace approximation ";
		const char* NO_INCREASE_IN_MLL_WARNING_ = "Mode finding algorithm for Laplace approximation: "
			"The convergence criterion (log-likelihood + log-prior) has decreased and the algorithm has been terminated ";
		const char* NO_CONVERGENCE_WARNING_ = "Algorithm for finding mode for Laplace approximation has not "
			"converged after the maximal number of iterations ";
		const char* CG_NA_OR_INF_WARNING_GRADIENT_ = "NA or Inf occured in the conjugate gradient (CG) algorithm when calculating gradients. The CG algorithm was terminated early ";
		const char* CG_NA_OR_INF_WARNING_SAMPLE_POSTERIOR_ = "NA or Inf occured in the conjugate gradient (CG) algorithm when sampling from the posterior. The CG algorithm was terminated early ";

	};//end class Likelihood

}  // namespace GPBoost

// Definitions of the Laplace approximation member functions declared above
#include <GPBoost/likelihoods_laplace.h>
#include <GPBoost/likelihoods_aux_pars.h>
#include <GPBoost/likelihoods_predict.h>

#endif   // GPB_LIKELIHOODS_
