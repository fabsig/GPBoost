/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_COV_FCTS_SCALAR_H_
#define GPB_COV_FCTS_SCALAR_H_

#include <GPBoost/host_device.h>

#include <cmath>

// Covariances of two points and their derivatives, which the CovFunction class in cov_fcts.h and the CUDA kernels share. The
// unqualified exp, pow, and log are the functions of the C library on the CPU, which std:: also calls for double arguments,
// and those of CUDA on the GPU. The functions that are templates on the floating-point type T are also used in single
// precision on the GPU; for T = double, T(1) and T(2) are the constants 1. and 2.

namespace GPBoost {

#ifdef __CUDA_ARCH__
	/*! \brief Product without contraction with a subsequent addition to a fused multiply-add, which rounds differently */
	__device__ inline double ProductRoundedToNearest(double a,
		double b) {
		return __dmul_rn(a, b);
	}

	/*! \brief Product without contraction with a subsequent addition to a fused multiply-add, which rounds differently */
	__device__ inline float ProductRoundedToNearest(float a,
		float b) {
		return __fmul_rn(a, b);
	}
#endif

	/*!
	* \brief Matern covariance with smoothness 0.5
	* \param range_dist Distance multiplied by the transformed range parameter
	* \param var Marginal variance
	*/
	template <typename T>
	GPB_HOST_DEVICE inline T MaternCovarianceShape0_5(T range_dist,
		T var) {
		return var * exp(-range_dist);
	}

	/*! \brief Matern covariance with smoothness 1.5, see 'MaternCovarianceShape0_5' */
	template <typename T>
	GPB_HOST_DEVICE inline T MaternCovarianceShape1_5(T range_dist,
		T var) {
		return var * (T(1) + range_dist) * exp(-range_dist);
	}

	/*! \brief Matern covariance with smoothness 2.5, see 'MaternCovarianceShape0_5' */
	template <typename T>
	GPB_HOST_DEVICE inline T MaternCovarianceShape2_5(T range_dist,
		T var) {
		return var * (T(1) + range_dist + range_dist * range_dist / T(3)) * exp(-range_dist);
	}

	/*!
	* \brief Matern covariance with smoothness 0.5, 1.5, or 2.5, see 'MaternCovarianceShape0_5'
	* \param half_integer_order Smoothness parameter minus 0.5
	*/
	template <typename T>
	GPB_HOST_DEVICE inline T MaternCovariance(T range_dist,
		T var,
		int half_integer_order) {
		if (half_integer_order == 0) {
			return MaternCovarianceShape0_5(range_dist, var);
		}
		if (half_integer_order == 1) {
			return MaternCovarianceShape1_5(range_dist, var);
		}
		return MaternCovarianceShape2_5(range_dist, var);
	}

	/*!
	* \brief Derivative of the Matern covariance with smoothness 0.5 with respect to a parameter on which both 'range_dist' and 'var'
	*		depend, see 'MaternCovarianceShape0_5'
	* \param range_dist_deriv Derivative of 'range_dist'
	* \param var_deriv Derivative of 'var'
	*/
	GPB_HOST_DEVICE inline double MaternCovarianceDerivativeShape0_5(double range_dist,
		double var,
		double range_dist_deriv,
		double var_deriv) {
		return (var_deriv - var * range_dist_deriv) * exp(-range_dist);
	}

	/*! \brief Derivative of the Matern covariance with smoothness 1.5, see 'MaternCovarianceDerivativeShape0_5' */
	GPB_HOST_DEVICE inline double MaternCovarianceDerivativeShape1_5(double range_dist,
		double var,
		double range_dist_deriv,
		double var_deriv) {
		return (var_deriv * (1. + range_dist) - var * range_dist * range_dist_deriv) * exp(-range_dist);
	}

	/*! \brief Derivative of the Matern covariance with smoothness 2.5, see 'MaternCovarianceDerivativeShape0_5' */
	GPB_HOST_DEVICE inline double MaternCovarianceDerivativeShape2_5(double range_dist,
		double var,
		double range_dist_deriv,
		double var_deriv) {
		return (var_deriv * (1. + range_dist + range_dist * range_dist / 3.) -
			var * (range_dist + range_dist * range_dist) / 3. * range_dist_deriv) * exp(-range_dist);
	}

	/*!
	* \brief Derivative of the 'matern' covariance with smoothness 0.5 with respect to the range parameter
	* \param cm Constant from 'DetermineConstantsForGradient' in cov_fcts.h, which contains the transformed range parameter
	* \param dist Distance
	* \param cov Covariance at 'dist'
	*/
	GPB_HOST_DEVICE inline double MaternGradientRangeShape0_5(double cm,
		double dist,
		double cov) {
		return cm * dist * cov;
	}

	/*!
	* \brief Derivative of the 'matern' covariance with smoothness 1.5 with respect to the range parameter, see
	*		'MaternGradientRangeShape0_5'
	* \param range Transformed range parameter
	*/
	GPB_HOST_DEVICE inline double MaternGradientRangeShape1_5(double cm,
		double dist,
		double range) {
		return cm * dist * dist * exp(-range * dist);
	}

	/*!
	* \brief Derivative of the 'matern' covariance with smoothness 2.5 with respect to the range parameter, see
	*		'MaternGradientRangeShape1_5'
	*/
	GPB_HOST_DEVICE inline double MaternGradientRangeShape2_5(double cm,
		double dist,
		double range) {
		const double range_dist = range * dist;
		return cm / 3. * dist * dist * (1. + range_dist) * exp(-range_dist);
	}

	/*!
	* \brief Derivative of the 'matern_ard' and 'matern_space_time' covariance functions with smoothness 0.5 with respect to a range
	*		parameter
	* \param cm Constant from 'DetermineConstantsForGradient' in cov_fcts.h
	* \param dist Distance between the scaled coordinates, which must not be zero
	* \param dist_sq_coord Squared difference of the scaled coordinates that belong to the range parameter, see
	*		'SquaredScaledCoordDifference' in cov_fcts.h
	* \param cov Covariance at 'dist'
	*/
	GPB_HOST_DEVICE inline double MaternGradientRangeScaledCoordsShape0_5(double cm,
		double dist,
		double dist_sq_coord,
		double cov) {
		return cm * dist_sq_coord / dist * cov;
	}

	/*!
	* \brief Derivative of the 'matern_ard' and 'matern_space_time' covariance functions with smoothness 1.5 with respect to a range
	*		parameter, see 'MaternGradientRangeScaledCoordsShape0_5'
	*/
	GPB_HOST_DEVICE inline double MaternGradientRangeScaledCoordsShape1_5(double cm,
		double dist,
		double dist_sq_coord) {
		return cm * dist_sq_coord * exp(-dist);
	}

	/*!
	* \brief Derivative of the 'matern_ard' and 'matern_space_time' covariance functions with smoothness 2.5 with respect to a range
	*		parameter, see 'MaternGradientRangeScaledCoordsShape0_5'
	*/
	GPB_HOST_DEVICE inline double MaternGradientRangeScaledCoordsShape2_5(double cm,
		double dist,
		double dist_sq_coord) {
		return cm * dist_sq_coord * (1. + dist) * exp(-dist);
	}

	/*!
	* \brief Gaussian covariance
	* \param dist Distance
	* \param var Marginal variance
	* \param range Transformed range parameter
	*/
	GPB_HOST_DEVICE inline double GaussianCovariance(double dist,
		double var,
		double range) {
		return var * exp(-range * dist * dist);
	}

	/*! \brief Derivative of the 'gaussian' covariance with respect to the range parameter, see 'MaternGradientRangeShape0_5' */
	GPB_HOST_DEVICE inline double GaussianGradientRange(double cm,
		double dist,
		double cov) {
		return cm * dist * dist * cov;
	}

	/*!
	* \brief Derivative of the 'gaussian_ard' covariance with respect to a range parameter, see
	*		'MaternGradientRangeScaledCoordsShape0_5'
	*/
	GPB_HOST_DEVICE inline double GaussianGradientRangeARD(double cm,
		double dist_sq_coord,
		double cov) {
		return cm * dist_sq_coord * cov;
	}

	/*!
	* \brief Powered exponential covariance
	* \param dist Distance
	* \param var Marginal variance
	* \param range Transformed range parameter
	* \param shape Exponent of the distance
	*/
	GPB_HOST_DEVICE inline double PoweredExponentialCovariance(double dist,
		double var,
		double range,
		double shape) {
		return var * exp(-range * pow(dist, shape));
	}

	/*!
	* \brief Derivative of the 'powered_exponential' covariance with respect to the range parameter, see
	*		'MaternGradientRangeShape0_5'
	* \param shape Exponent of the distance
	*/
	GPB_HOST_DEVICE inline double PoweredExponentialGradientRange(double cm,
		double dist,
		double cov,
		double shape) {
		return cm * pow(dist, shape) * cov;
	}

	/*!
	* \brief Terms of the 'space_time_gneiting' covariance function in Eq. (16) of Gneiting (2002),
	*		sigma2 / psi^(delta + beta d / 2) * M_nu(c h / psi^(beta / 2)) with psi = a u^(2 alpha) + 1, where u is the time lag,
	*		h the spatial distance, d the number of spatial coordinates, and M_nu the Matern correlation
	* \param dist_time Time lag u
	* \param dist_space Spatial distance h
	* \param dim_space Number of spatial coordinates d
	* \param pars Parameters in the following order: sigma2, a, c, alpha, nu, beta, delta
	* \param[out] psi a u^(2 alpha) + 1
	* \param[out] scaled_dist c h / psi^(beta / 2)
	* \param[out] scaled_var sigma2 / psi^(delta + beta d / 2)
	*/
	template <typename T>
	GPB_HOST_DEVICE inline void SpaceTimeGneitingTerms(T dist_time,
		T dist_space,
		int dim_space,
		const T* pars,
		T& psi,
		T& scaled_dist,
		T& scaled_var) {
#ifdef __CUDA_ARCH__
		// as on the CPU, which does not use a fused multiply-add here
		psi = ProductRoundedToNearest(pars[1], pow(dist_time, 2 * pars[3])) + T(1);
#else
		psi = pars[1] * pow(dist_time, 2 * pars[3]) + T(1);
#endif
		scaled_dist = pars[2] * dist_space / pow(psi, pars[5] / T(2));
		scaled_var = pars[0] / pow(psi, pars[6] + pars[5] * dim_space / T(2));
	}

	/*!
	* \brief Derivatives of the terms 'scaled_dist' and 'scaled_var' of the 'space_time_gneiting' covariance function with respect to
	*		a, c, alpha, beta, or delta, see 'SpaceTimeGneitingTerms'
	* \param psi a u^(2 alpha) + 1
	* \param ind_par 0, 1, 2, 4, or 5 for a, c, alpha, beta, or delta, i.e., the parameter pars[ind_par + 1]
	* \param[out] scaled_dist_deriv Derivative of 'scaled_dist'
	* \param[out] scaled_var_deriv Derivative of 'scaled_var'
	*/
	GPB_HOST_DEVICE inline void SpaceTimeGneitingTermsDerivatives(double dist_time,
		double dist_space,
		int dim_space,
		const double* pars,
		double psi,
		int ind_par,
		double& scaled_dist_deriv,
		double& scaled_var_deriv) {
		scaled_dist_deriv = 0.;
		scaled_var_deriv = 0.;
		if (ind_par == 0 || ind_par == 2) {//a or alpha, which enter only through psi
			double psi_deriv;
			if (ind_par == 0) {
				psi_deriv = pow(dist_time, 2 * pars[3]);
			}
			else if (dist_time > 0.) {
				psi_deriv = 2 * pars[1] * log(dist_time) * pow(dist_time, 2 * pars[3]);
			}
			else {
				// u^(2 alpha) log(u) tends to 0 for u -> 0, where log(u) is not defined
				return;
			}
			scaled_dist_deriv = -pars[5] / 2. * pars[2] * dist_space / pow(psi, pars[5] / 2. + 1.) * psi_deriv;
			scaled_var_deriv = -(pars[6] + pars[5] * dim_space / 2.) * pars[0] /
				pow(psi, pars[6] + pars[5] * dim_space / 2. + 1.) * psi_deriv;
		}
		else if (ind_par == 1) {//c
			scaled_dist_deriv = dist_space / pow(psi, pars[5] / 2.);
		}
		else if (ind_par == 4) {//beta
			scaled_dist_deriv = -pars[2] * dist_space / 2. * log(psi) / pow(psi, pars[5] / 2.);
			scaled_var_deriv = -pars[0] * dim_space / 2. * log(psi) / pow(psi, pars[6] + pars[5] * dim_space / 2.);
		}
		else if (ind_par == 5) {//delta
			scaled_var_deriv = -pars[0] * log(psi) / pow(psi, pars[6] + pars[5] * dim_space / 2.);
		}
	}

}  // namespace GPBoost

#endif   // GPB_COV_FCTS_SCALAR_H_
