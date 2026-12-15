# Copyright (c) 2020 - 2026 Fabio Sigrist. All rights reserved.
# 
# Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.

#' @name GPModel_shared_params
#' @keywords internal
#' @title Documentation for parameters shared by \code{GPModel}, \code{gpb.cv}, and \code{gpboost}
#' @description Documentation for parameters shared by \code{GPModel}, \code{gpb.cv}, and \code{gpboost}
#' @param likelihood A \code{string} specifying the likelihood function (distribution) of the response variable.
#' The currently supported likelihoods, grouped by response type, are:
#'
#' \tabular{lll}{
#' \strong{Response type} \tab \strong{Support} \tab \strong{Likelihoods} \cr
#' Continuous \tab y in (-inf, inf) \tab "gaussian", "t", "t_fix_df", "quantile_regression" / "asymmetric_laplace", "gaussian_heteroscedastic", "gaussian_heteroscedastic_fixed_and_random" \cr
#' Positive continuous \tab y in (0, inf) \tab "gamma", "gamma_varying_shape", "lognormal", "gpd", "egpd_power", "egpd_power_mixture", "egpd_beta", "egpd_power_beta" \cr
#' Non-negative continuous / semicontinuous \tab y in [0, inf) with point mass at 0 \tab "tweedie", "tweedie_fixed_p", "tweedie_joint", "tweedie_varying_dispersion", "tweedie_joint_varying_dispersion" (and their "_fixed_p" variants), "hurdle_gamma", "hurdle_lognormal", hurdle GPD / EGPD likelihoods, "zero_censored_power_transformed_normal", "zero_censored_shifted_gamma" \cr
#' Count \tab y in \{0, 1, 2, ...\} \tab "poisson", "negative_binomial", "negative_binomial_1", zero-inflated count likelihoods \cr
#' Binary \tab y in \{0, 1\} \tab "bernoulli_logit", "bernoulli_probit" \cr
#' Proportion / fractional / bounded \tab y in [0, 1] \tab "quasi_bernoulli_logit", "quasi_bernoulli_probit", "binomial_logit", "binomial_probit", "beta_binomial", "beta", "zoctn", "zero_one_censored_transformed_beta", "zero_one_censored_shifted_gamma" \cr
#' }
#'
#' The table lists the main likelihood names. Aliases, heteroscedastic and varying-shape variants,
#' and the "_regression" variants of the two-part likelihoods are documented in the detailed descriptions below.
#'
#' \strong{Continuous response: y in (-inf, inf)}
#' \itemize{
#' \item{ "gaussian": Gaussian likelihood }
#' \item{ "t": t-distribution (e.g., for robust regression). The default approximation is Fisher-Laplace, i.e., the Fisher information is used instead of the observed Hessian in the Laplace approximation of the marginal likelihood. For small data sets or data with little noise, this approximation can favor fits that interpolate the data, with df below 2 and a scale close to zero. The likelihood "t_fisher_laplace_combined" uses the Fisher information for finding the mode and the observed Hessian for the log-determinant (the usual Laplace approximation) and does not have this tendency. Some iterative methods do not allow a negative Hessian. In this case, use \code{matrix_inversion_method = "cholesky"}. }
#' \item{ "t_fix_df": t-distribution with the degrees-of-freedom (df) held fixed and not estimated
#' \itemize{ \item{ The degrees-of-freedom (df) can be set via the \code{likelihood_additional_param} parameter. The default is df = 2 }}
#' }
#' \item{ "quantile_regression" / "asymmetric_laplace" : an asymmetric Laplace likelihood for quantile regression. Both names are accepted, as is the alias "quantile"
#' \itemize{ \item{ The quantile must be supplied through the \code{likelihood_additional_param} parameter and must be strictly between 0 and 1 }}
#' The default approximation is Fisher-Laplace, i.e., the Fisher information is used instead of the observed Hessian in the Laplace approximation of the marginal likelihood.
#' The triangular-kernel-curvature (TKC) approximation can be enabled by appending "_triangular_kernel_curvature" or the shorthand "_tkc",
#' for example, "quantile_regression_tkc" or "asymmetric_laplace_triangular_kernel_curvature".
#' \itemize{ \item{ experimental: the log-likelihood is not differentiable at the kinks where 'y_i' equals the location parameter, and the
#' quasi-Newton mode finding can therefore stall at a point that is not the exact posterior mode. Appending "_ssn_alm", for example
#' "quantile_regression_ssn_alm", enables an exact check of the (non-smooth) optimality conditions after the mode finding and, if the check
#' fails, a refinement of the mode with a semismooth Newton method applied to the subproblems of an augmented Lagrangian method (SSN-ALM).
#' Appending "_admm_ssn_alm" additionally runs an alternating direction method of multipliers (ADMM) phase before the SSN-ALM, which
#' typically halves its cost when \code{matrix_inversion_method = "cholesky"} and is not recommended for iterative methods }}
#' }
#' \item{ "gaussian_heteroscedastic": Gaussian likelihood where the mean is related to fixed and random effects and
#' the log-error variance is related to fixed effects only (linear predictor or GPBoost algorithm). The estimated coefficients of the
#' log-variance model are returned alongside the mean-model coefficients (with the suffix "_scale").
#' Fisher-Laplace is the default and currently the only implemented approximation. }
#' \item{ "gaussian_heteroscedastic_fixed_and_random": Gaussian likelihood where both the mean and the variance
#' are related to fixed and random effects. This is currently only implemented for GPs with a 'vecchia' approximation.
#' Fisher-Laplace is the default and currently the only implemented approximation. By default, Cholesky factorizations are used. If init_cov_pars is not given, the initial values are obtained from a homoscedastic Gaussian process model (unless some weights are zero). }
#' }
#'
#' \strong{Positive continuous response: y in (0, inf)}
#' \itemize{
#' \item{ "gamma": Gamma likelihood with a log link function }
#' \item{ "gamma_varying_shape": As "gamma", but the gamma shape varies across observations and is modeled
#' by an additional fixed-effects-only predictor: log(shape) = F_s(X) (F_s(X) = linear predictor or the GPBoost
#' algorithm), while the log mean log(mu) = F(X) + Zb is related to both fixed and random effects. Note that the shape
#' also governs the dispersion, var(y) = mu^2 / shape. The estimated coefficients of the log-shape model are returned
#' alongside the mean-model coefficients (with the suffix "_shape"). See also the corresponding two-part likelihoods
#' "hurdle_gamma_varying_shape" and "hurdle_regression_gamma_varying_shape" below }
#' \item{ "lognormal": Log-normal likelihood with a log link function }
#' \item{ "gpd": Generalized Pareto likelihood for finite positive responses. The log scale parameter equals the latent predictor eta (sum of fixed and random effects), sigma = exp(eta), and the estimated auxiliary parameter is shape > -0.5 }
#' \item{ "egpd_power": Naveau power-carrier extended generalized Pareto likelihood with auxiliary parameters shape and kappa }
#' \item{ "egpd_power_mixture": Naveau ordered power-mixture carrier with auxiliary parameters shape, kappa1, delta_kappa, and p }
#' \item{ "egpd_beta": Naveau beta-carrier extended generalized Pareto likelihood with auxiliary parameters shape and delta }
#' \item{ "egpd_power_beta": Naveau power-beta carrier with auxiliary parameters shape, delta, and kappa }
#' }
#'
#' \strong{Non-negative continuous / semicontinuous response: y in [0, inf) with point mass at 0}
#' \itemize{
#' \item{ "tweedie": Compound Poisson--Gamma Tweedie likelihood with a log link, variance phi * mu^p, and 1.001 < p < 1.999. The dispersion phi and power p are estimated }
#' \item{ "tweedie_fixed_p": The same Tweedie likelihood with p fixed through \code{likelihood_additional_param}; only phi is estimated. The fixed power must satisfy 1.001 < p < 1.999 }
#' \item{ "tweedie_joint", "tweedie_joint_fixed_p": The same Tweedie model, but the observed number of events (e.g., claims) N, given in the first
#' column of \code{additional_likelihood_data}, is used jointly with the aggregate response y. The likelihood is the joint density of (y, N) of the
#' compound Poisson--Gamma representation, N ~ Poisson(mu^(2-p) / (phi * (2-p))) and y | N = n ~ Gamma(n * (2-p) / (p-1), scale = phi * (p-1) * mu^(p-1)),
#' see Jorgensen and de Souza (1994, Scandinavian Actuarial Journal).
#' Given phi and p, the mean model is the same as for "tweedie"; N adds information
#' for estimating phi and p. N must be a non-negative integer that is 0 if and only if y is 0. Predictions are the same as for "tweedie", and the
#' "test_neg_log_likelihood" metric uses the marginal density of y since N is not known for new data }
#' \item{ "tweedie_varying_dispersion", "tweedie_varying_dispersion_fixed_p": As "tweedie" and "tweedie_fixed_p", but the dispersion phi varies across
#' observations: log(phi) = F_d(X) is related to fixed effects only (linear predictor or GPBoost algorithm), while log(mu) = F(X) + Zb is related
#' to both fixed and random effects. The power p is then the only (auxiliary) parameter. The estimated coefficients of the log-dispersion model are
#' returned alongside the mean-model coefficients (with the suffix "_dispersion") }
#' \item{ "tweedie_joint_varying_dispersion", "tweedie_joint_varying_dispersion_fixed_p": The joint (y, N) likelihood of "tweedie_joint" with the
#' varying dispersion of "tweedie_varying_dispersion" }
#' \item{ "hurdle_<base>": Two-part likelihoods for non-negative response variables with an excess probability 'p0' of exact zeros.
#' They combine a point mass 'p0' at zero with a base distribution with support 'y > 0' for the remaining mass '1 - p0'. The fixed effects 'F(X)'
#' and random effects 'Zb' enter only through the base component: 'exp(F(X) + Zb)' is its mean or scale parameter, not the unconditional response
#' mean, which is E(y) = (1 - p0) * base_mean. The structural-zero probability 'p0' is estimated jointly with the base auxiliary parameters.
#' Currently supported bases: "hurdle_gamma", "hurdle_lognormal", and the extreme-value bases "hurdle_gpd", "hurdle_egpd_power",
#' "hurdle_egpd_power_mixture", "hurdle_egpd_beta", "hurdle_egpd_power_beta".
#' For all these bases, the "zero_inflated" prefix is accepted as an alias, e.g. "zero_inflated_gamma" maps to "hurdle_gamma".
#' See "zero_inflated_<base>" under count
#' responses for the corresponding count-data family }
#' \item{ "hurdle_regression_<base>": As "hurdle_<base>", but the structural-zero probability is modeled as a logistic regression on the
#' covariates instead of as a constant (e.g. "hurdle_regression_gamma", "hurdle_regression_lognormal", "hurdle_regression_gpd",
#' "hurdle_regression_egpd_power", "hurdle_regression_egpd_power_mixture", "hurdle_regression_egpd_beta", "hurdle_regression_egpd_power_beta").
#' The zero probability is then pi_i = 1 / (1 + exp(-x_i'alpha)), modeled through a second fixed-effects-only predictor that reuses the same
#' design matrix X as the response model (the response predictor carries the random effects, the zero predictor does not). The estimated
#' zero-model coefficients alpha are returned by get_coef() alongside the response-model coefficients, with the suffix "_zero" }
#' \item{ "hurdle_gamma_varying_shape", "hurdle_regression_gamma_varying_shape": As "hurdle_gamma" and "hurdle_regression_gamma", but with
#' the observation-specific gamma shape of "gamma_varying_shape". For "hurdle_regression_gamma_varying_shape" there are three predictors:
#' the response mean, the structural-zero logit (coefficients with the suffix "_zero"), and log(shape) }
#' \item{ "zero_censored_power_transformed_normal": Likelihood of a censored and power-transformed normal variable
#' for modeling data with a point mass at 0 and a continuous distribution for y > 0.
#' The model used is Y = max(0,X)^lambda, X ~ N(mu, sigma^2), where mu = F(X) + Zb,
#' and sigma and lambda are (auxiliary) parameters that are estimated.
#' For more details on this model, see Sigrist et al. (2012, AOAS) "A dynamic nonstationary spatio-temporal model for short term prediction of precipitation" }
#' \item{ "zero_censored_power_transformed_normal_heteroscedastic": As "zero_censored_power_transformed_normal", but the
#' standard deviation sigma of the latent normal variable varies across observations: log(sigma) = F_2(X) is related to
#' fixed effects only (linear predictor or GPBoost algorithm), while
#' mu = F(X) + Zb is related to both fixed and random effects. lambda is then the only (auxiliary) parameter that is estimated }
#' \item{ "zero_censored_shifted_gamma": Zero-censored shifted gamma likelihood for modeling data with a point mass at 0
#' and a continuous distribution for y > 0. The model used is Y = max(Z - xi, 0), where Z follows a gamma distribution
#' with mean mu = exp(F(X) + Zb) and shape k. The shape k and shift xi are (auxiliary) parameters that are estimated.
#' This is the version of "zero_one_censored_shifted_gamma" (Sigrist and Stahel, 2011) without the upper censoring at 1 }
#' \item{ "zero_censored_shifted_gamma_varying_shape": As "zero_censored_shifted_gamma", but the shape k varies across
#' observations: log(k) = F_s(X) is related to fixed effects only (covariates and / or the GPBoost tree-boosting
#' algorithm; no random effects / GPs for the shape), while log(mu) = F(X) + Zb is related to both fixed and random
#' effects. The shift xi is then the only (auxiliary) parameter that is estimated. The estimated coefficients of the
#' log-shape model are returned alongside the mean-model coefficients (with the suffix "_shape") }
#' }
#'
#' \strong{Count response: y in \{0, 1, 2, ...\}}
#' \itemize{
#' \item{ "poisson": Poisson likelihood with a log link function }
#' \item{ "negative_binomial": negative binomial likelihood with a log link function (aka "nbinom2", "negative_binomial_2").
#' The variance is mu * (mu + r) / r, mu = mean, r = shape, with this parametrization }
#' \item{ "negative_binomial_1": Negative binomial 1 (aka "nbinom1") likelihood with a log link function.
#' The variance is mu * (1 + phi), mu = mean, phi = dispersion, with this parametrization }
#' \item{ "zero_inflated_<base>": Two-part count likelihoods that combine a point mass 'p0' at zero with a count base distribution for the
#' remaining mass '1 - p0' (the base can itself generate additional zeros). As for the hurdle likelihoods, 'exp(F(X) + Zb)' is the mean of the
#' (non-structural) base component - not the unconditional response mean - so E(y) = (1 - p0) * base_mean, and 'p0' is estimated jointly with
#' the base auxiliary parameters. Currently supported bases: "zero_inflated_poisson", "zero_inflated_negative_binomial" (aux: shape; aka
#' "zero_inflated_nbinom2"), "zero_inflated_negative_binomial_1" (aux: dispersion; aka "zero_inflated_nbinom1") }
#' \item{ "zero_inflated_regression_<base>": As "zero_inflated_<base>", but with the logistic structural-zero model described under
#' "hurdle_regression_<base>" above: "zero_inflated_regression_poisson", "zero_inflated_regression_negative_binomial", and
#' "zero_inflated_regression_negative_binomial_1" }
#' }
#'
#' \strong{Binary response: y in \{0, 1\}}
#' \itemize{
#' \item{ "bernoulli_logit": Bernoulli likelihood with a logit link function for binary classification. Aliases: "binary", "binary_logit" }
#' \item{ "bernoulli_probit": Bernoulli likelihood with a probit link function for binary classification. Aliases: "binary_probit" }
#' }
#'
#' \strong{Proportion / fractional / bounded response: y in [0, 1]}
#' \itemize{
#' \item{ "quasi_bernoulli_logit": quasi-Bernoulli likelihood with a logit link function for y in [0,1]. Aliases: "quasi_binary", "quasi_binary_logit" }
#' \item{ "quasi_bernoulli_probit": quasi-Bernoulli likelihood with a probit link function for y in [0,1]. Aliases: "quasi_binary_probit" }
#' \item{ "binomial_logit": Binomial likelihood with a logit link function.
#' The response variable \code{y} needs to contain proportions of successes / trials,
#' and the \code{weights} parameter needs to contain the numbers of trials. Aliases: "binomial"}
#' \item{ "binomial_probit": Binomial likelihood with a probit link function.
#' The response variable \code{y} needs to contain proportions of successes / trials,
#' and the \code{weights} parameter needs to contain the numbers of trials }
#' \item{ "beta_binomial": Beta-binomial likelihood with a logit link function.
#' The response variable \code{y} needs to contain proportions of successes / trials,
#' and the \code{weights} parameter needs to contain the numbers of trials. Aliases: "betabinomial", "beta-binomial"}
#' \item{ "beta" : Beta likelihood with a logit link function (parametrization of Ferrari and Cribari-Neto, 2004). The response must lie strictly in (0,1) }
#' \item{ "zoctn": Zero-one censored transformed normal likelihood for modeling data in [0,1] with point masses at 0 and 1
#' and a continuous distribution on (0,1). The model used is T ~ N(mu, sigma^2), W = max(min(T,1),0), and Y = g(W),
#' where g(x) = expit(a + b * logit(x)) for x in (0,1), mu = F(X) + Z_RE u, u denotes the random effects, Z_RE is their design matrix,
#' and sigma, a, and b are (auxiliary) parameters
#' that are estimated. For more details on this model, see Qiang and Sigrist (2026) }
#' \item{ "zero_one_censored_transformed_beta": Zero-one censored transformed beta likelihood for modeling data in [0,1]
#' with point masses at 0 and 1 and a continuous distribution on (0,1). If T follows a beta distribution with mean
#' mu = expit(F(X) + Zb) and precision phi, the observed response is obtained by applying the linear transformation
#' Y = (1 + 2u) * T - u and censoring the result to [0,1]. The precision phi and shift u are (auxiliary) parameters
#' that are estimated. For more details on this model, see Kosmidis and Zeileis (2025) }
#' \item{ "zero_one_censored_shifted_gamma": Zero-one censored shifted gamma likelihood for modeling data in [0,1]
#' with point masses at 0 and 1 and a continuous distribution on (0,1). The model used is Y = min(max(Z - xi, 0), 1),
#' where Z follows a gamma distribution with mean mu = exp(F(X) + Zb) and shape k. The shape k and shift xi are
#' (auxiliary) parameters that are estimated. For more details on this model, see Sigrist and Stahel (2011) }
#' }
#'
#' \strong{Notes}
#' \itemize{
#' \item{ The first lines in the \href{https://github.com/fabsig/GPBoost/blob/master/include/GPBoost/likelihoods.h}{likelihoods source file} contain additional comments on the specific parametrizations used }
#' \item{ Other likelihoods can be implemented upon request }
#' }
#' @param likelihood_additional_param A \code{numeric} specifying an additional parameter for the \code{likelihood} 
#' which cannot be estimated for this \code{likelihood} (e.g., degrees of freedom for \code{likelihood = "t_fix_df"}). 
#' This is not to be confused with any auxiliary parameters that can be estimated and accessed through 
#' the function \code{get_aux_pars} after estimation.
#' Note that this \code{likelihood_additional_param} parameter is irrelevant for many likelihoods.
#' If \code{likelihood_additional_param = NULL}, the following default and mandatory-value rules apply:
#' \itemize{
#' \item{ df = 2 for likelihood = "t_fix_df" }
#' \item{ No default is used for likelihood = "asymmetric_laplace"; a quantile strictly between 0 and 1 is required }
#' \item{ No default is used for the Tweedie likelihoods with a fixed power ("tweedie_fixed_p" and the other "_fixed_p" variants); a power strictly between 1.001 and 1.999 is required }
#' }
#' @param group_data A \code{vector} or \code{matrix} whose columns are categorical grouping variables. 
#' The elements being group levels defining grouped random effects.
#' The elements of 'group_data' can be integer, double, or character.
#' The number of columns corresponds to the number of grouped (intercept) random effects
#' @param group_rand_coef_data A \code{vector} or \code{matrix} with numeric covariate data 
#' for grouped random coefficients
#' @param ind_effect_group_rand_coef A \code{vector} with \code{integer} indices that 
#' indicate the corresponding categorical grouping variable (=columns) in 'group_data' for 
#' every covariate in 'group_rand_coef_data'. Counting starts at 1.
#' The length of this index vector must equal the number of covariates in 'group_rand_coef_data'.
#' For instance, c(1,1,2) means that the first two covariates (=first two columns) in 'group_rand_coef_data'
#' have random coefficients corresponding to the first categorical grouping variable (=first column) in 'group_data',
#' and the third covariate (=third column) in 'group_rand_coef_data' has a random coefficient
#' corresponding to the second grouping variable (=second column) in 'group_data'
#' @param drop_intercept_group_rand_effect A \code{vector} of type \code{logical} (boolean). 
#' Indicates whether intercept random effects are dropped (only for random coefficients). 
#' If drop_intercept_group_rand_effect[k] is TRUE, the intercept random effect number k is dropped / not included. 
#' Only random effects with random slopes can be dropped.
#' @param gp_coords A \code{matrix} with numeric coordinates (= inputs / features) for defining Gaussian processes
#' @param gp_rand_coef_data A \code{vector} or \code{matrix} with numeric covariate data for  
#' Gaussian process random coefficients
#' @param cov_function A \code{string} specifying the covariance function for the Gaussian process. 
#' Available options:
#' \itemize{
#' \item{ "matern": Matern covariance function with the smoothness specified by
#' the \code{cov_fct_shape} parameter (using the parametrization of Rasmussen and Williams, 2006).
#' For a half-integer smoothness (0.5, 1.5, 2.5, 3.5, ...), the covariance is calculated in closed form. Other values
#' require Bessel functions, which are slower to evaluate.
#' This also holds for "matern_space_time" and "matern_ard" }
#' \item{ "matern_estimate_shape": same as "matern" but the smoothness parameter is also estimated.
#' The estimated smoothness is at most 100, for which the covariance is practically the Gaussian one (this also holds for the other covariance functions with an estimated smoothness) }
#' \item{ "matern_space_time": Spatio-temporal Matern covariance function with different range parameters for space and time.
#' Note that the first column in \code{gp_coords} must correspond to the time dimension }
#' \item{ "matern_space_time_estimate_shape": same as "matern_space_time" but the smoothness parameter is also estimated }
#' \item{ "space_time_gneiting": Spatio-temporal covariance function given in Eq. (16) of Gneiting (2002). 
#' Note that the first column in \code{gp_coords} must correspond to the time dimension. 
#' This covariance has seven parameters (in the following order: sigma2, a, c, alpha, nu, beta, delta) which are all estimated by default. 
#' You can disable the estimation of some of these parameter using the 'estimate_cov_par_index' argument of the \code{params} argument in either 
#' the \code{fit} function of a \code{gp_model} object or the \code{set_optim_params} function prior to estimation. }
#' \item{ "space_time_gneiting_powered_exponential": same as "space_time_gneiting", but with the powered exponential spatial
#' correlation exp(-x^(2 * gamma)), 0 < gamma <= 1, in place of the Matern correlation: C(h, u) = sigma2 / psi(u)^(delta + beta * d / 2) *
#' exp(-x^(2 * gamma)) with x = c * |h| / psi(u)^(beta / 2), psi(u) = a * |u|^(2 * alpha) + 1, and the spatial dimension d. gamma = 1/2
#' gives "space_time_gneiting" with nu = 1/2, and gamma = 1 a Gaussian spatial correlation. The seven parameters are, in this order,
#' sigma2, a, c, alpha, gamma, beta, delta. }
#' \item{ "matern_ard": anisotropic Matern covariance function with Automatic Relevance Determination (ARD), 
#' i.e., with a different range parameter for every coordinate of \code{gp_coords} }
#' \item{ "matern_ard_estimate_shape": same as "matern_ard" but the smoothness parameter is also estimated }
#' \item{ "exponential": Exponential covariance function (using the parametrization of Diggle and Ribeiro, 2007) }
#' \item{ "gaussian": Gaussian, aka squared exponential, covariance function (using the parametrization of Diggle and Ribeiro, 2007) }
#' \item{ "gaussian_ard": anisotropic Gaussian, aka squared exponential, covariance function with Automatic Relevance Determination (ARD), 
#' i.e., with a different range parameter for every coordinate of \code{gp_coords} }
#' \item{ "powered_exponential": powered exponential covariance function with the exponent specified by 
#' the \code{cov_fct_shape} parameter (using the parametrization of Diggle and Ribeiro, 2007) }
#' \item{ "wendland": Compactly supported Wendland covariance function 
#' (using the parametrization of Bevilacqua et al., 2019, AOS) }
#' \item{ "linear": linear covariance function. This corresponds to a Bayesian linear 
#' regression model with a Gaussian prior on the coefficients with a constant variance 
#' diagonal prior covariance, and the prior variance is estimated using empirical Bayes. }
#' \item{ "hurst": Hurst covariance function cov(s, s') = (sigma2 / 2) * ( ||s||^(2H) + ||s'||^(2H) - ||s - s'||^(2H) ), 0 < H < 1.
#' For H = 0.5, this corresponds to Brownian motion in one dimension (-> see the 'estimate_cov_par_index' argument).
#' This is the covariance for \code{cov_fct_order = 1} (default). For \code{cov_fct_order = 2}, the second-order Hurst covariance
#' cov(s, s') = sigma2 / (2 (2H - 1)) * ( ||s - s'||^(2H) - ||s||^(2H) - ||s'||^(2H) + 2H (s^T s') (||s||^(2H-2) + ||s'||^(2H-2)) ), 1 < H < 2,
#' is used. In one dimension and for s, s' >= 0, H = 1.5 corresponds to an integrated Wiener process. See \code{cov_fct_order} for more details }
#' \item{ "hurst_ard": Hurst covariance function with with Automatic Relevance Determination (ARD), 
#' i.e., with a different range parameter for every coordinate of ``gp_coords`` except 
#' for the first coordinate which has a range parameter of 1 due to identifiability with the marginal variance: 
#' \eqn{ cov(s, s') = (\sigma^2/2)\left[ \left(s_1^2 + \sum_{k=2}^d (s_k/l_k)^2\right)^H + \left({s'}_1^2 + \sum_{k=2}^d ({s'}_k/l_k)^2\right)^H - \left((s_1-{s'}_1)^2 + \sum_{k=2}^d ((s_k-{s'}_k)/l_k)^2\right)^H \right] }.
#' For \code{cov_fct_order = 2}, the second-order Hurst covariance (see "hurst") is applied to the scaled coordinates (s_1, s_2/l_2, ..., s_d/l_d) }
#' \item{ "ar1_mf_<base>": two-level autoregressive multifidelity covariance defined by
#' \eqn{f_H(x)=\rho f_L(x)+\delta(x)}, where \eqn{f_L} and \eqn{\delta} are independent Gaussian processes
#' using the same base covariance type but separate parameter vectors. 
#' \itemize{
#' \item{ For example, use "ar1_mf_matern", "ar1_mf_matern_ard", or "ar1_mf_matern_estimate_shape".}
#' \item{ The last column of \code{gp_coords} must be 0 for low fidelity or 1 for high fidelity. All preceding columns are input coordinates for the GPs.}
#' \item{ Covariance parameters are ordered as [low-fidelity base parameters, discrepancy base parameters, rho].
#' The two base blocks use the ordinary parameter ordering of the base covariance, and rho is unrestricted and
#' can be negative.} 
#' \item{ Any supported base covariance except "wendland" can be used. Correlation tapering and
#' Gaussian-process random coefficients are currently not supported for this model. }}}
#' }
#' @param fidelity_specific_mean A \code{logical}. For an \code{ar1_mf_<base>} covariance,
#' whether marginal mean models are fitted independently for low and high fidelity. If \code{TRUE}
#' (the default), linear covariates supplied to \code{fit()} are internally expanded into separate
#' low- and high-fidelity coefficient blocks, and the fidelity indicator is automatically added as
#' a feature to the training and validation \code{gpb.Dataset}s when the model is used in the GPBoost
#' algorithm; these \code{gpb.Dataset}s can then not be used with models without a fidelity-specific mean.
#' Ignored for other covariance functions.
#' @param cov_fct_shape A \code{numeric} specifying the shape parameter of the covariance function 
#' (e.g., smoothness parameter for Matern and Wendland covariance)  
#' This parameter is irrelevant for some covariance functions such as the exponential or Gaussian
#' @param cov_fct_order An \code{integer} specifying the order m of the "hurst" and "hurst_ard" covariance functions
#' (also when used as base covariance in "ar1_mf_hurst" and "ar1_mf_hurst_ard"). Currently, the orders 1 (default) and 2 are supported.
#' The Hurst exponent H of the order m satisfies m - 1 < H < m, and H = m - 0.5 is used as initial value.
#' Order 1 is a fractional Brownian motion / field anchored at the origin (b(0) = 0), and order 2 is a second-order Hurst process / field
#' anchored at the origin such that both the process and its gradient are zero there (b(0) = 0, grad b(0) = 0).
#' The origin of the coordinates thus is a part of the model, and the coordinates are not centered internally.
#' The order is not estimated. It can be chosen, e.g., by comparing the marginal likelihoods or by cross-validation.
#' \itemize{
#' \item{ Continuous-time RW1 prior: use \code{cov_function = "hurst"}, \code{cov_fct_order = 1}, and fix H = 0.5.
#' This is a Brownian motion with b(0) = 0 and b'(t) = sqrt(q) W'(t), where W' denotes white noise and q = sigma2 }
#' \item{ Continuous-time RW2 prior: use \code{cov_function = "hurst"}, \code{cov_fct_order = 2}, and fix H = 1.5.
#' This is an integrated Wiener process with b(0) = b'(0) = 0 and b''(t) = sqrt(q) W'(t), where q = 3 * sigma2 }
#' }
#' For these priors, use a one-dimensional time coordinate t >= 0 whose origin t = 0 is the desired anchor (shift the time points if necessary).
#' H can be fixed using the 'init_cov_pars' and 'estimate_cov_par_index' arguments of the \code{params} argument,
#' see the examples of \code{\link{fitGPModel}}.
#' If the polynomial null space of the intrinsic model should not be penalized, include an intercept (RW1) or
#' an intercept and a linear time trend (RW2) as fixed effects.
#' Note that the order 2 model with H = 1.5 is the continuous-time RW2 prior evaluated at the time points and
#' not the usual discrete intrinsic RW2 prior on a lattice: for equally spaced time points, adjacent second differences
#' are correlated (correlation 1/4) whereas they are independent for the discrete RW2
#' @param gp_approx A \code{string} specifying the large data approximation
#' for Gaussian processes. Available options: 
#' \itemize{
#' \item{"none": No approximation }
#' \item{"vecchia": Vecchia approximation; see Sigrist (2022, JMLR) for more details.
#' For "matern_space_time", "matern_space_time_estimate_shape", "matern_ard", "gaussian_ard", "matern_ard_estimate_shape",
#' "space_time_gneiting", "space_time_gneiting_powered_exponential", and "ar1_mf_<base>", neighbors are the points with the
#' largest absolute correlations and are redetermined during parameter estimation. For "space_time_gneiting",
#' "space_time_gneiting_powered_exponential", and "ar1_mf_<base>", gp_approx = "vecchia_euclidean" selects the nearest neighbors in
#' Euclidean distance instead. }
#' \item{"full_scale_vecchia": Vecchia-inducing points full-scale (VIF) approximation; 
#' see Gyger, Furrer, and Sigrist (2026, JMLR) for more details. gp_approx = "vif" is an alias.
#' By default, the neighbors of the Vecchia part are the nearest points in Euclidean distance, except for "matern_space_time",
#' "matern_space_time_estimate_shape", "matern_ard", "gaussian_ard", and "matern_ard_estimate_shape", for which they are the
#' points with the largest absolute correlations and are redetermined during parameter estimation.
#' gp_approx = "vif_correlation_based" selects the points with the largest absolute correlations of the residual process,
#' i.e., of the Gaussian process minus its predictive process approximation given the inducing points, for all covariance
#' functions. These neighbors are also redetermined during parameter estimation. gp_approx = "vif_correlation_based" can be
#' more accurate. For large data, however, its neighbor searches can take much longer, since their time can grow
#' quadratically with the number of data points, depending on the covariance parameters and the inducing points. }
#' \item{"tapering": The covariance function is multiplied by 
#' a compactly supported Wendland correlation function }
#' \item{"fitc": Fully Independent Training Conditional approximation aka 
#' modified predictive process approximation }
#' \item{"full_scale_tapering": Full-scale approximation combining an 
#' inducing point / predictive process approximation with tapering on the residual process; 
#' see Gyger, Furrer, and Sigrist (2026, JUQ) for more details }
#' \item{"vecchia_latent": similar as "vecchia" but a Vecchia approximation is applied to the latent Gaussian process 
#' for likelihood == "gaussian". For likelihood != "gaussian", "vecchia" and "vecchia_latent" are equivalent }
#' }
#' @param num_parallel_threads An \code{integer} specifying the number of parallel threads for OMP.
#' If num_parallel_threads = NULL, the default number of threads of the session is used, see
#' \code{\link{gpb.get.default.num.threads}}. Initially, this is the number of physical performance
#' cores, which is determined automatically as follows. On CPUs whose
#' cores have different speeds (e.g., the performance and efficiency cores of recent Intel CPUs or
#' Apple silicon), the fastest cores are counted, and hyperthreads are counted only once, since slow
#' threads can slow down an entire model. The next fastest cores are added if the fastest ones alone
#' would leave only a single thread. On Linux, a CPU bandwidth limit of a control group (e.g., of a
#' container) is respected as well. If the environment variable OMP_NUM_THREADS is set, it takes
#' precedence over both the topology of the CPU and the limit of the control group, and the number of
#' threads that OpenMP is configured to use is taken as it is if the cores of the CPU cannot be
#' determined. In either case, the limits of the OpenMP runtime itself still apply, in particular the
#' limit of the contention group (OMP_THREAD_LIMIT).
#' For ordinary use, leave num_parallel_threads unspecified to use this default. The default of the
#' session can be changed with \code{\link{gpb.tune.num.threads}}, which benchmarks different numbers
#' of threads, or with \code{\link{gpb.set.default.num.threads}}. Setting
#' num_parallel_threads = 1 disables the OpenMP parallelization of the model and can substantially
#' increase the runtime. A single thread should be chosen deliberately, e.g., to distribute the
#' resources among concurrent model fits or for a specific test; it is not required for correctness
#' or reproducibility. In the GPBoost algorithm, a number of threads that is specified only for the
#' GPModel or only for the tree-boosting (parameter num_threads) is used for both of them
#' @param GPU_use A \code{boolean}. If TRUE, GPU acceleration will be used if supported, see
#' \code{\link{gpb.cuda.available}}
#' @param cov_fct_taper_range A \code{numeric} specifying the range parameter 
#' of the Wendland covariance function and Wendland correlation taper function. 
#' We follow the notation of Bevilacqua et al. (2019, AOS)
#' @param cov_fct_taper_shape A \code{numeric} specifying the shape (=smoothness) parameter 
#' of the Wendland covariance function and Wendland correlation taper function. 
#' We follow the notation of Bevilacqua et al. (2019, AOS)
#' @param num_neighbors An \code{integer} specifying the number of neighbors for 
#' the Vecchia and VIF approximations. Internal default values if NULL: 
#' \itemize{
#'    \item{ 20 for gp_approx = "vecchia" }
#'    \item{ 30 for gp_approx = "full_scale_vecchia" }
#'    }
#' Note: for prediction, the number of neighbors can 
#' be set through the 'num_neighbors_pred' parameter in the 'set_prediction_data'
#' function. By default, num_neighbors_pred = 2 * num_neighbors. Further, 
#' the type of Vecchia approximation used for making predictions is set through  
#' the 'vecchia_pred_type' parameter in the 'set_prediction_data' function
#' @param vecchia_ordering A \code{string} specifying the ordering used in 
#' the Vecchia approximation. Available options:
#' \itemize{
#' \item{"none": the default ordering in the data is used }
#' \item{"random": a random ordering }
#' \item{"time": ordering accorrding to time (only for space-time models) }
#' \item{"time_random_space": ordering according to time and randomly for all 
#' spatial points with the same time points (only for space-time models) }
#' }
#' @param ind_points_selection A \code{string} specifying the method for choosing inducing points
#' Available options:
#' \itemize{
#' \item{"kmeans++: the k-means++ algorithm }
#' \item{"cover_tree": the cover tree algorithm }
#' \item{"random": random selection from data points }
#' }
#' @param num_ind_points An \code{integer} specifying the number of inducing 
#' points / knots for FITC, full_scale_tapering, and VIF approximations. Internal default values if NULL: 
#' \itemize{
#'    \item{ 500 for gp_approx = "FITC" and gp_approx = "full_scale_tapering" }
#'    \item{ 200 for gp_approx = "full_scale_vecchia" }
#'    }
#' @param cover_tree_radius A \code{numeric} specifying the radius (= "spatial resolution") 
#' for the cover tree algorithm
#' @param matrix_inversion_method A \code{string} specifying the method used for inverting covariance matrices. 
#' Available options:
#' \itemize{
#' \item{"default": iterative methods where possible, otherwise Cholesky factorization. Cholesky factorization is also used for likelihood = "gaussian_heteroscedastic_fixed_and_random" }
#' \item{"cholesky": Cholesky factorization }
#' \item{"iterative": iterative methods. A combination of the conjugate gradient, the Lanczos algorithm, and other methods. 
#' 
#' This is currently only supported for the following cases: 
#' \itemize{
#' \item{ grouped random effects with more than one level }
#' \item{likelihood != "gaussian" and gp_approx == "vecchia" (non-Gaussian likelihoods with a Vecchia-Laplace approximation) }
#' \item{likelihood != "gaussian" and gp_approx == "full_scale_vecchia" (non-Gaussian likelihoods with a VIF approximation) }
#' \item{likelihood == "gaussian" and gp_approx == "full_scale_tapering" (Gaussian likelihood with a full-scale tapering approximation) }
#' }
#' }
#' }
#' @param seed An \code{integer} specifying the seed used for model creation 
#' (e.g., random ordering in Vecchia approximation) and for posterior and prior samples
#' @param vecchia_pred_type A \code{string} specifying the type of Vecchia approximation used for making predictions.
#' Default value if vecchia_pred_type = NULL: "order_obs_first_cond_obs_only". 
#' Available options:
#' \itemize{
#'    \item{"order_obs_first_cond_obs_only": Vecchia approximation for the observable process and observed training data is 
#'    ordered first and the neighbors are only observed training data points }
#'    \item{"order_obs_first_cond_all": Vecchia approximation for the observable process and observed training data is 
#'    ordered first and the neighbors are selected among all points (training + prediction) }
#'    \item{"latent_order_obs_first_cond_obs_only": Vecchia approximation for the latent process and observed data is 
#'    ordered first and neighbors are only observed points}
#'    \item{"latent_order_obs_first_cond_all": Vecchia approximation 
#'    for the latent process and observed data is ordered first and neighbors are selected among all points }
#'    \item{"order_pred_first": Vecchia approximation for the observable process and prediction data is 
#'    ordered first for making predictions. This option is only available for Gaussian likelihoods }
#' }
#' @param num_neighbors_pred an \code{integer} specifying the number of neighbors for the Vecchia approximation 
#' for making predictions. Default value if NULL: num_neighbors_pred = 2 * num_neighbors
#' @param cg_delta_conv_pred a \code{numeric} specifying the tolerance level for L2 norm of residuals for 
#' checking convergence in conjugate gradient algorithms when being used for prediction.
#' This is the tolerance of the "absolute" criterion only, the "relative" criterion is controlled
#' by cg_rel_tol_pred and cg_abs_tol_pred.
#' Default value if NULL: 1e-3
#' @param cg_convergence_criterion_pred a \code{string} specifying the stopping rule of conjugate
#' gradient algorithms when being used for prediction: "absolute" (stop when ||r||_2 < cg_delta_conv_pred)
#' or "relative" (stop when ||r||_2 <= max(cg_abs_tol_pred, cg_rel_tol_pred * ||b||_2)).
#' Default value if NULL: the value of cg_convergence_criterion used for the parameter estimation
#' @param cg_rel_tol_pred a \code{numeric} specifying the relative tolerance of the "relative"
#' stopping rule when being used for prediction.
#' Default value if NULL: the value of cg_rel_tol used for the parameter estimation. This is
#' inherited independently of cg_convergence_criterion_pred
#' @param cg_abs_tol_pred a \code{numeric} specifying the absolute tolerance floor of the "relative"
#' stopping rule when being used for prediction. This makes the rule robust for right-hand sides
#' that are zero or very small.
#' Default value if NULL: the value of cg_abs_tol used for the parameter estimation. This is
#' inherited independently of the other two prediction options
#' @param nsim_var_pred an \code{integer} specifying the number of samples when simulation 
#' is used for calculating predictive variances
#' Internal default values if NULL: 
#' \itemize{
#'    \item{ 500 for grouped random effects }
#'    \item{ 1000 for gp_approx = "vecchia" and gp_approx = "full_scale_tapering" }
#'    \item{ 100 for gp_approx = "full_scale_vecchia" }
#'    }
#' @param rank_pred_approx_matrix_lanczos an \code{integer} specifying the rank 
#' of the matrix for approximating predictive covariances obtained using the Lanczos algorithm
#' Default value if NULL: 1000
#' @param cluster_ids A \code{vector} with elements indicating independent realizations of 
#' random effects / Gaussian processes (same values = same process realization).
#' The elements of 'cluster_ids' can be integer, double, or character.
#' @param weights A \code{vector} with sample weights. For a Gaussian likelihood, the error variance ("nugget") for
#' observation \code{i} is divided by \code{weights[i]}. For non-Gaussian likelihoods, the conditional
#' log-likelihood contribution of observation \code{i} is multiplied by \code{weights[i]}. Note that a Gaussian
#' likelihood is calculated via the Laplace approximation when \code{gp_approx = "vecchia_latent"}, when
#' \code{likelihood = "gaussian_latent"}, and when grouped random effects are combined with a
#' Vecchia-approximated Gaussian process. In these cases, the weights act as for a non-Gaussian likelihood.
#' @param additional_likelihood_data A \code{vector} or \code{matrix} with observation-level data that some
#' likelihoods require in addition to the response variable \code{y} (one row per data point). Currently, this is only
#' used by the joint Tweedie likelihoods ("tweedie_joint" and its variants), for which its first column contains
#' the observed number of events (e.g., claims) N. N must be a non-negative integer that is 0 if and only if y is 0
#' @param likelihood_learning_rate A \code{numeric} with a learning rate for the likelihood for generalized Bayesian inference (only non-Gaussian likelihoods)
#' @param free_raw_data A \code{boolean}. If TRUE, the data (groups, coordinates, covariate data for random coefficients,
#' cluster IDs, weights, and additional likelihood data) is freed in R after initialization
#' @param y A \code{vector} with response variable data
#' @param X A \code{matrix} with numeric covariate data for the 
#' fixed effects linear regression term (if there is one)
#' @param params A \code{list} with parameters for the estimation / optimization
#'             \itemize{
#'                \item{trace: \code{boolean} (default = FALSE). 
#'                If TRUE, information on the progress of the parameter
#'                optimization is printed}
#'                \item{init_cov_pars: \code{vector} with \code{numeric} elements (default = NULL). 
#'                Initial values for covariance parameters of Gaussian process and 
#'                random effects (can be NULL). The order is same as the order 
#'                of the parameters in the summary function: first is the error variance 
#'                (only for "gaussian" likelihood), next follow the variances of the 
#'                grouped random effects (if there are any, in the order provided in 'group_data'), 
#'                and then follow the marginal variance and the ranges of the Gaussian process. 
#'                If there are multiple Gaussian processes, then the variances and ranges follow alternatingly.
#'                If 'init_cov_pars = NULL', an internal choice is used that depends on the 
#'                likelihood and the random effects type and covariance function. 
#'                If you select the option 'trace = TRUE' in the 'params' argument, 
#'                you will see the first initial covariance parameters in iteration 0. }
#'                \item{init_coef: \code{vector} with \code{numeric} elements (default = NULL). 
#'                Initial values for the regression coefficients (if there are any, can be NULL) }
#'                \item{init_aux_pars: \code{vector} with \code{numeric} elements (default = NULL). 
#'                Initial values for additional parameters for non-Gaussian likelihoods 
#'                (e.g., shape parameter of a gamma or negative_binomial likelihood) }
#'                \item{init_coef_aux_pars_from_iid_model: \code{boolean} (default = TRUE).
#'                If TRUE, regression coefficients and auxiliary parameters are initialized from an iid model (only for models with a linear regression term).
#'                This option is ignored if init_coef is provided. If init_aux_pars is provided but init_coef is not, only regression coefficients are initialized from an iid model. }
#'                \item{estimate_cov_par_index: \code{vector} with \code{integer} (default = -1). 
#'                This allows for disabling the estimation of some (or all) covariance parameters. 
#'                If 'estimate_cov_par_index' = -1, all covariance parameters are estimated. 
#'                If estimate_cov_par_index != -1, this should be a vector with length equal to the number of covariance parameters, 
#'                and estimate_cov_par_index[i] should be of bool type indicating whether parameter number i is estimated or not. 
#'                For instance, estimate_cov_par_index = c(1,1,0) means that the first two covariance parameters 
#'                are estimated and the last one not. 
#'                Parameters that are not estimated are kept at their initial values (see 'init_cov_pars'). They are treated as known constants when calculating the standard errors of the estimated parameters, and their own standard errors are NaN. }  
#'                \item{estimate_aux_pars: \code{boolean} (default = TRUE). 
#'                If TRUE, additional parameters for non-Gaussian likelihoods 
#'                are also estimated (e.g., shape parameter of a gamma or negative_binomial likelihood) }
#'                \item{optimizer_cov: \code{string} (default = "lbfgs"). 
#'                Optimizer used for estimating covariance parameters. 
#'                Options: "lbfgs", "gradient_descent", "fisher_scoring", "newton", "nelder_mead".
#'                If there are additional auxiliary parameters for non-Gaussian likelihoods, 
#'                'optimizer_cov' is also used for those }
#'                \item{optimizer_coef: \code{string} (default = "wls" for Gaussian likelihoods and "lbfgs" for other likelihoods). 
#'                Optimizer used for estimating linear regression coefficients, if there are any 
#'                (for the GPBoost algorithm there are usually none). 
#'                Options: "gradient_descent", "lbfgs", "wls", "nelder_mead". Gradient descent steps are done simultaneously 
#'                with gradient descent steps for the covariance parameters. 
#'                "wls" refers to doing coordinate descent for the regression coefficients using weighted least squares.
#'                If 'optimizer_cov' is set to "nelder_mead" or "lbfgs", 
#'                'optimizer_coef' is automatically also set to the same value.}
#'                \item{maxit: \code{integer} (default = 1000). 
#'                Maximal number of iterations for optimization algorithm.
#'                If maxit = -999, internal default values are used }
#'                \item{delta_rel_conv: \code{numeric} (default = 1E-6 except for "nelder_mead" for which the default is 1E-8). 
#'                Convergence tolerance. The algorithm stops if the relative change 
#'                in either the (approximate) log-likelihood or the parameters is below this value. 
#'                If delta_rel_conv = -999, internal default values are used }
#'                \item{cg_max_num_it: \code{integer} (default = 1000). 
#'                Maximal number of iterations for conjugate gradient algorithms.
#'                If cg_max_num_it = -999, internal default values are used }
#'                \item{cg_max_num_it_tridiag: \code{integer} (default = 1000). 
#'                Maximal number of iterations for conjugate gradient algorithm 
#'                when being run as Lanczos algorithm for tridiagonalization.
#'                If cg_max_num_it_tridiag = -999, internal default values are used }
#'                \item{cg_delta_conv: \code{numeric} (default = 1E-2).
#'                Tolerance level for L2 norm of residuals for checking convergence 
#'                in conjugate gradient algorithm when being used for parameter estimation.
#'                This is the tolerance of the "absolute" criterion only, the "relative" criterion
#'                is controlled by cg_rel_tol and cg_abs_tol.
#'                If cg_delta_conv = -999, internal default values are used }
#'                \item{cg_convergence_criterion: \code{string} (default = "absolute").
#'                Stopping rule of conjugate gradient algorithms.
#'                \itemize{
#'                  \item{"absolute": stop when ||r||_2 < cg_delta_conv }
#'                  \item{"relative": stop when ||r||_2 <= max(cg_abs_tol, cg_rel_tol * ||b||_2),
#'                  where b is the right-hand side of the linear system. The cg_abs_tol floor makes
#'                  this robust for right-hand sides that are zero or very small }
#'                } }
#'                \item{cg_rel_tol: \code{numeric} (default = 1E-6).
#'                Relative tolerance of the "relative" stopping rule.
#'                If cg_rel_tol = -999, internal default values are used }
#'                \item{cg_abs_tol: \code{numeric} (default = 1E-8).
#'                Absolute tolerance floor of the "relative" stopping rule, which makes it robust
#'                for right-hand sides that are zero or very small. This is independent of
#'                cg_delta_conv, so that the two criteria can be varied separately.
#'                If cg_abs_tol = -999, internal default values are used }
#'                \item{cg_multi_rhs_convergence: \code{string} (default = "average").
#'                How the stopping rule is aggregated over the columns of a linear system with
#'                several right-hand sides, such as the stochastic Lanczos quadrature.
#'                For cg_convergence_criterion = "relative", every right-hand side is normalized by
#'                its own norm, i.e. q_j = ||r_j||_2 / max(cg_abs_tol, cg_rel_tol * ||b_j||_2):
#'                \itemize{
#'                  \item{"average": stop when mean(q_j) <= 1 }
#'                  \item{"max": stop when max(q_j) <= 1 }
#'                  \item{"per_rhs": stop iterating on column j individually as soon as q_j <= 1 }
#'                }
#'                For cg_convergence_criterion = "absolute" there is no per-column normalization:
#'                \itemize{
#'                  \item{"average": stop when mean(||r_j||_2) < cg_delta_conv. This is the
#'                  historic behavior and the default }
#'                  \item{"max": stop when ||r_j||_2 < cg_delta_conv for all j }
#'                  \item{"per_rhs": stop iterating on column j as soon as ||r_j||_2 < cg_delta_conv }
#'                } }
#'                \item{num_rand_vec_trace: \code{integer} (default = 50). 
#'                Number of random vectors (e.g., Rademacher) for stochastic approximation of the trace of a matrix.
#'                If num_rand_vec_trace = -999, internal default values are used }
#'                \item{reuse_rand_vec_trace: \code{boolean} (default = TRUE). 
#'                If true, random vectors (e.g., Rademacher) for stochastic approximations 
#'                of the trace of a matrix are sampled only once at the beginning of 
#'                the parameter estimation and reused in later trace approximations.
#'                Otherwise they are sampled every time a trace is calculated }
#'                \item{seed_rand_vec_trace: \code{integer} (default = 1). 
#'                Seed number to generate random vectors (e.g., Rademacher) }
#'                \item{cg_preconditioner_type (\code{string}):
#'                Type of preconditioner used for conjugate gradient algorithms.
#'                \itemize{
#'                  \item Options for grouped random effects: 
#'                  \itemize{
#'                      \item "ssor" (= default): SSOR preconditioner
#'                      \item "incomplete_cholesky": zero fill-in incomplete Cholesky factorization
#'                      }
#'                  \item Options for likelihood != "gaussian" and gp_approx == "vecchia" or
#'                  likelihood == "gaussian" and gp_approx == "vecchia_latent": 
#'                    \itemize{
#'                      \item{"vadu" (= default): (B^T * (D^-1 + W) * B) as preconditioner for inverting (B^T * D^-1 * B + W), 
#'                  where B^T * D^-1 * B approx= Sigma^-1 }
#'                      \item{"fitc": FITC / modified predictive process preconditioner for inverting (B^-1 * D * B^-T + W^-1)}
#'                      \item{"pivoted_cholesky": (Lk * Lk^T + W^-1) as preconditioner for inverting (B^-1 * D * B^-T + W^-1), 
#'                  where Lk is a low-rank pivoted Cholesky approximation for Sigma and B^-1 * D * B^-T approx= Sigma }
#'                      \item{"incomplete_cholesky": zero fill-in incomplete (reverse) Cholesky factorization of 
#'                      (B^T * D^-1 * B + W) using the sparsity pattern of B^T * D^-1 * B approx= Sigma^-1 }
#'                    }
#'                  \item Options for likelihood != "gaussian" and gp_approx == "full_scale_vecchia": 
#'                    \itemize{
#'                      \item{"fitc" ( = default): FITC / modified predictive process preconditioner }
#'                      \item{"vifdu": VIF with diagonal update preconditioner }
#'                    }
#'                  \item Options for likelihood == "gaussian" and gp_approx == "full_scale_tapering": 
#'                    \itemize{
#'                      \item{"fitc" (= default): modified predictive process preconditioner }
#'                      \item{"none": no preconditioner }
#'                  }
#'                }
#'                }
#'                \item{fitc_piv_chol_preconditioner_rank (\code{integer} ): 
#'                Rank of the FITC and pivoted Cholesky decomposition preconditioners for 
#'                iterative methods for Vecchia and VIF approximations 
#'                (for full_scale_tapering, the same inducing points as in the approximation as used).
#'                If fitc_piv_chol_preconditioner_rank = -999, internal default values are used: 
#'                \itemize{
#'                      \item{ 200 for the FITC preconditioner }
#'                      \item{ 50 for the pivoted Cholesky decomposition preconditioner }
#'                      }
#'                  }
#'                \item{convergence_criterion: \code{string} (default = "relative_change_in_log_likelihood", only relevant for "gradient_descent", "fisher_scoring", and "newton"). 
#'                The convergence criterion used for terminating the optimization algorithm.
#'                Options: "relative_change_in_log_likelihood" or "relative_change_in_parameters".
#'                If convergence_criterion = "default", internal default values are used }
#'                \item{lr_cov: \code{numeric} (default = 0.1 for "gradient_descent" and 1. otherwise, relevant for "gradient_descent", "fisher_scoring", "newton", and "lbfgs"). 
#'                Initial learning rate for covariance parameters if a gradient-based optimization method is used 
#'                \itemize{
#'                \item{If lr_cov = -999, internal default values are used (0.1 for "gradient_descent" and 1. otherwise) }
#'                \item{If there are additional auxiliary parameters for non-Gaussian likelihoods, 
#'                'lr_cov' is also used for those }
#'                \item{For "gradient_descent", "fisher_scoring", and "newton", this is the learning rate by which the 
#'                search direction is multiplied. It can be decreased, and increased again, during the optimization }
#'                \item{For "lbfgs" and "lbfgs_linesearch_nocedal_wright", this is not a learning rate by which every 
#'                update is multiplied. It only determines the first trial step, which is the negative gradient divided 
#'                by its norm and multiplied by 'lr_cov', i.e., a step of length 'lr_cov'. The subsequent steps are 
#'                determined by the approximate Hessian of the L-BFGS algorithm and the line search. 'lr_cov' has no 
#'                effect when the approximate Hessian of a previous call is reused (see 'reuse_learning_rates_gp_model' 
#'                of the GPBoost algorithm) }}}
#'                \item{lr_coef: \code{numeric} (default = 0.1, only relevant for "gradient_descent", "fisher_scoring", and "newton"). 
#'                Learning rate for fixed effect regression coefficients if gradient descent is used.
#'                If lr_coef = -999, internal default values are used }
#'                \item{use_nesterov_acc: \code{boolean} (default = TRUE, only relevant for "gradient_descent"). 
#'                If TRUE Nesterov acceleration is used.
#'                This is used only for gradient descent }
#'                \item{nesterov_schedule_version: \code{integer} (Default = 0, only relevant for "gradient_descent")}. 
#'                Which version of Nesterov schedule should be used. If nesterov_schedule_version = -999, internal default values are used.
#'                \item{acc_rate_coef: \code{numeric} (default = 0.5, only relevant for "gradient_descent"). 
#'                Acceleration rate for regression coefficients (if there are any) 
#'                for Nesterov acceleration. If acc_rate_coef = -999, internal default values are used }
#'                \item{acc_rate_cov: \code{numeric} (default = 0.5, only relevant for "gradient_descent"). 
#'                Acceleration rate for covariance parameters for Nesterov acceleration. If acc_rate_cov = -999, internal default values are used }
#'                \item{momentum_offset: \code{integer} (Default = 2, only relevant for "gradient_descent")}. 
#'                Number of iterations for which no momentum is applied in the beginning. If momentum_offset = -999, internal default values are used.
#'                \item{m_lbfgs: \code{integer} (Default = 6)}. Number of corrections to approximate the inverse Hessian matrix for the "lbfgs" optimizer. If m_lbfgs = -999, internal default values are used
#'                \item{cold_restart_lbfgs: \code{boolean} (Default = TRUE)}. If TRUE, restarts of the "lbfgs" optimizers are
#'                "cold" restarts: the regression coefficients, the auxiliary parameters, and the modes of the Laplace
#'                approximations are reset to their initial values and only the covariance parameters are kept. Such restarts
#'                can escape a local optimum in which the optimizer is stuck. If FALSE, "warm" restarts are done: the
#'                optimization simply continues from the current parameters with a re-initialized approximate Hessian.
#'                Only relevant if \code{max_num_restarts_lbfgs} > 0. Note that every cold restart is a full optimization
#'                with up to \code{maxit} iterations, and the number of iterations reported is the sum over all restarts
#'                \item{max_num_restarts_lbfgs: \code{integer} (Default = 0)}. Maximal number of restarts of the "lbfgs" optimizers
#'                after they have terminated. A restart continues from the current parameters with a re-initialized approximate Hessian.
#'                What else is reset depends on \code{cold_restart_lbfgs}.
#'                Restarts are only done as long as the negative log-likelihood still decreases by more than \code{delta_rel_conv} and
#'                as long as the total number of iterations is below \code{maxit}. This can help when the line search of "lbfgs" fails
#'                and the optimizer thus terminates prematurely without having converged. This can happen, e.g., for the
#'                \code{"asymmetric_laplace"} (= quantile regression) likelihood, whose approximate marginal likelihood is not smooth
#'                \item{reset_modes_line_search_lbfgs: \code{boolean} (Default = FALSE)}. If TRUE, the mode finding of the Laplace approximation
#'                starts at the modes of the current parameters for every trial point of the line search of the "lbfgs" optimizer, and not at the
#'                modes of the previous trial point. Only relevant for non-Gaussian likelihoods and \code{optimizer_cov = "lbfgs"} or \code{"lbfgs_linesearch_nocedal_wright"}
#'                \item{delta_conv_mode_finding: \code{numeric} (Default = 1E-8, and 1E-10 for the likelihood "gaussian_heteroscedastic_fixed_and_random")}. Convergence tolerance in mode finding algorithm for Laplace approximation for non-Gaussian likelihoods. If delta_conv_mode_finding = -999, internal default values are used
#'            }
#' @param offset A \code{numeric} \code{vector} with 
#' additional fixed effects contributions that are added to the linear predictor (= offset). 
#' The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
#' @param fixed_effects This is discontinued. Use the renamed equivalent argument \code{offset} instead
#' @param group_data_pred A \code{vector} or \code{matrix} with elements being group levels 
#' for which predictions are made (if there are grouped random effects in the \code{GPModel})
#' @param group_rand_coef_data_pred A \code{vector} or \code{matrix} with covariate data 
#' for grouped random coefficients (if there are some in the \code{GPModel})
#' @param gp_coords_pred A \code{matrix} with prediction coordinates (=features) for 
#' Gaussian process (if there is a GP in the \code{GPModel})
#' @param gp_rand_coef_data_pred A \code{vector} or \code{matrix} with covariate data for 
#' Gaussian process random coefficients (if there are some in the \code{GPModel})
#' @param cluster_ids_pred A \code{vector} with elements indicating the realizations of 
#' random effects / Gaussian processes for which predictions are made 
#' (set to NULL if you have not specified this when creating the \code{GPModel})
#' @param X_pred A \code{matrix} with prediction covariate data for the 
#' fixed effects linear regression term (if there is one in the \code{GPModel})
#' @param predict_cov_mat A \code{boolean}. If TRUE, the (posterior) 
#' predictive covariance is calculated in addition to the (posterior) predictive mean
#' @param predict_var A \code{boolean}. If TRUE, the (posterior) 
#' predictive variances are calculated
#' @param sample_posterior A \code{boolean}. If TRUE, samples from the posterior are drawn 
#' @param sample_prior A \code{boolean}. If TRUE, samples from the prior are drawn 
#' @param num_post_samples A \code{numeric} with the number of posterior samples to draw if 'sample_posterior=TRUE'
#' @param num_prior_samples A \code{numeric} with the number of prior samples to draw if 'sample_prior=TRUE'
#' @param std_err A \code{boolean}. If TRUE, (approximate) standard errors are calculated 
#'                (= square root of diagonal of the inverse Fisher information for Gaussian likelihoods and 
#'                square root of diagonal of a numerically approximated inverse Hessian for non-Gaussian likelihoods).
#'                For non-Gaussian likelihoods, no standard errors of the covariance and auxiliary parameters
#'                are calculated if the model is used in the GPBoost algorithm, since they require the
#'                fixed effects given by the tree ensemble
#' @param vecchia_approx Discontinued. Use the argument \code{gp_approx} instead
#' @param num_data A \code{numeric} with the number of samples. This is only used for iid models

# Internal documentation anchor. roxygen2 <= 6.0.1 needs a real function in
# order to retain this topic for @inheritParams and generate a \usage section.
GPModel_shared_params <- function(likelihood = NULL,
                                  likelihood_additional_param = NULL,
                                  group_data = NULL,
                                  group_rand_coef_data = NULL,
                                  ind_effect_group_rand_coef = NULL,
                                  drop_intercept_group_rand_effect = NULL,
                                  gp_coords = NULL,
                                  gp_rand_coef_data = NULL,
                                  cov_function = NULL,
                                  fidelity_specific_mean = NULL,
                                  cov_fct_shape = NULL,
                                  cov_fct_order = NULL,
                                  gp_approx = NULL,
                                  num_parallel_threads = NULL,
                                  GPU_use = NULL,
                                  cov_fct_taper_range = NULL,
                                  cov_fct_taper_shape = NULL,
                                  num_neighbors = NULL,
                                  vecchia_ordering = NULL,
                                  ind_points_selection = NULL,
                                  num_ind_points = NULL,
                                  cover_tree_radius = NULL,
                                  matrix_inversion_method = NULL,
                                  seed = NULL,
                                  vecchia_pred_type = NULL,
                                  num_neighbors_pred = NULL,
                                  cg_delta_conv_pred = NULL,
                                  cg_convergence_criterion_pred = NULL,
                                  cg_rel_tol_pred = NULL,
                                  cg_abs_tol_pred = NULL,
                                  nsim_var_pred = NULL,
                                  rank_pred_approx_matrix_lanczos = NULL,
                                  cluster_ids = NULL,
                                  weights = NULL,
                                  additional_likelihood_data = NULL,
                                  likelihood_learning_rate = NULL,
                                  free_raw_data = NULL,
                                  y = NULL,
                                  X = NULL,
                                  params = NULL,
                                  offset = NULL,
                                  fixed_effects = NULL,
                                  group_data_pred = NULL,
                                  group_rand_coef_data_pred = NULL,
                                  gp_coords_pred = NULL,
                                  gp_rand_coef_data_pred = NULL,
                                  cluster_ids_pred = NULL,
                                  X_pred = NULL,
                                  predict_cov_mat = NULL,
                                  predict_var = NULL,
                                  sample_posterior = NULL,
                                  sample_prior = NULL,
                                  num_post_samples = NULL,
                                  num_prior_samples = NULL,
                                  std_err = NULL,
                                  vecchia_approx = NULL,
                                  num_data = NULL) {
  invisible(NULL)
}


#' @importFrom R6 R6Class
gpb.GPModel <- R6::R6Class(
  # Class for random effects model (Gaussian process, grouped random effects, mixed effects models, etc.)
  # Author: Fabio Sigrist
  classname = "GPModel",
  cloneable = FALSE,
  public = list(
    
    # Initialize will create a GPModel
    initialize = function(likelihood = "gaussian",
                          group_data = NULL,
                          group_rand_coef_data = NULL,
                          ind_effect_group_rand_coef = NULL,
                          drop_intercept_group_rand_effect = NULL,
                          gp_coords = NULL,
                          gp_rand_coef_data = NULL,
                          cov_function = "matern",
                          cov_fct_shape = 1.5,
                          gp_approx = "none",
                          num_parallel_threads = NULL,
                          GPU_use = FALSE,
                          matrix_inversion_method = "default",
                          weights = NULL,
                          additional_likelihood_data = NULL,
                          likelihood_learning_rate = 1.,
                          cov_fct_taper_range = 1.,
                          cov_fct_taper_shape = 1.,
                          num_neighbors = NULL,
                          vecchia_ordering = "random",
                          ind_points_selection = "kmeans++",
                          num_ind_points = NULL,
                          cover_tree_radius = 1.,
                          seed = 0L,
                          cluster_ids = NULL,
                          num_data = NULL,
                          likelihood_additional_param = NULL,
                          fidelity_specific_mean = TRUE,
                          cov_fct_order = 1L,
                          free_raw_data = FALSE,
                          modelfile = NULL,
                          model_list = NULL,
                          vecchia_approx = NULL,
                          vecchia_pred_type = NULL,
                          num_neighbors_pred = NULL) {
      
      if (!is.null(vecchia_approx)) {
        stop("GPModel: The argument 'vecchia_approx' is discontinued. Use the argument 'gp_approx' instead")
      }
      if (!is.null(vecchia_pred_type)) {
        stop("GPModel: The argument 'vecchia_pred_type' is discontinued. Use the function 'set_prediction_data' to specify this")
      }
      if (!is.null(num_neighbors_pred)) {
        stop("GPModel: The argument 'num_neighbors_pred' is discontinued. Use the function 'set_prediction_data' to specify this")
      }
      
      if (!is.null(modelfile) | !is.null(model_list)){
        # Load model from file or list
        if (!is.null(modelfile)) {
          if (!(is.character(modelfile) && length(modelfile) == 1L)) {
            stop("gpb.GPModel: modelfile should be a string")
          }
          if (!file.exists(modelfile)) {
            stop(sprintf("gpb.GPModel: file '%s' passed to modelfile does not exist", modelfile))
          }
          # Load data
          model_list = RJSONIO::fromJSON(content=modelfile)
        } else {
          if (!is.list(model_list)) {
            stop("gpb.GPModel: Can only use a list as model_list")
          }
        }
        # Make sure that data in correct format
        MAYBE_CONVERT_TO_MATRIX <- c("cov_pars", "group_data", "group_rand_coef_data", 
                                     "gp_coords", "gp_rand_coef_data", 
                                     "ind_effect_group_rand_coef",
                                     "cluster_ids", "coefs", "X", "weights", "offset",
                                     "additional_likelihood_data")
        for (feature in MAYBE_CONVERT_TO_MATRIX) {
          if (!is.null(model_list[[feature]])) {
            if (is.list(model_list[[feature]])) {
              model_list[[feature]] <- matrix(unlist(model_list[[feature]]),
                                              nrow = length(model_list[[feature]]),
                                              byrow = TRUE)
              if (dim(model_list[[feature]])[2]==1) {
                model_list[[feature]] <- as.vector(model_list[[feature]])
              }
            }
          }
        }
        # Set feature data overwriting arguments for constructor
        group_data = model_list[["group_data"]]
        private$nb_groups = model_list[["nb_groups"]]
        group_rand_coef_data = model_list[["group_rand_coef_data"]]
        ind_effect_group_rand_coef = model_list[["ind_effect_group_rand_coef"]]
        drop_intercept_group_rand_effect = model_list[["drop_intercept_group_rand_effect"]]
        gp_coords = model_list[["gp_coords"]]
        gp_rand_coef_data = model_list[["gp_rand_coef_data"]]
        cov_function = model_list[["cov_function"]]
        fidelity_specific_mean <- if (is.null(model_list[["fidelity_specific_mean"]])) FALSE else isTRUE(model_list[["fidelity_specific_mean"]])
        cov_fct_shape = model_list[["cov_fct_shape"]]
        cov_fct_order <- if (is.null(model_list[["cov_fct_order"]])) 1L else model_list[["cov_fct_order"]]
        gp_approx = model_list[["gp_approx"]]
        matrix_inversion_method = model_list[["matrix_inversion_method"]]
        weights = model_list[["weights"]]
        additional_likelihood_data = model_list[["additional_likelihood_data"]]
        likelihood_learning_rate = model_list[["likelihood_learning_rate"]]
        cov_fct_taper_range = model_list[["cov_fct_taper_range"]]
        cov_fct_taper_shape = model_list[["cov_fct_taper_shape"]]
        num_neighbors = model_list[["num_neighbors"]]
        vecchia_ordering = model_list[["vecchia_ordering"]]
        num_ind_points = model_list[["num_ind_points"]]
        ind_points_selection = model_list[["ind_points_selection"]]
        cover_tree_radius = model_list[["cover_tree_radius"]]
        seed = model_list[["seed"]]
        num_parallel_threads = model_list[["num_parallel_threads"]]
        GPU_use = model_list[["GPU_use"]]
        cluster_ids = model_list[["cluster_ids"]]
        likelihood = model_list[["likelihood"]]
        if (!is.null(likelihood) && likelihood %in% c("zero_inflated_gamma", "zero-inflated-gamma")) {
          # A saved model always contains the canonical likelihood name, so this name identifies a model that
          # was saved with GPBoost <= 1.7.0. There, the predictor was the mean of the entire response,
          # E(y) = exp(eta), whereas the predictor of "hurdle_gamma" is the mean of the positive part,
          # E(y | y > 0) = exp(eta). The two differ by the factor 1 - p0, so loading such a model under the
          # current parameterization would change its predictions
          stop("The model was saved with the likelihood 'zero_inflated_gamma' of GPBoost <= 1.7.0, whose ",
               "predictor was the mean of the entire response, E(y) = exp(eta). This likelihood is now called ",
               "'hurdle_gamma' and its predictor is the mean of the positive part, E(y | y > 0) = exp(eta). The ",
               "model can therefore not be loaded unchanged. Either refit it, or convert it by adding -log(1 - p0) ",
               "to the predictor (e.g., to the intercept coefficient or to the offset) and setting the likelihood ",
               "to 'hurdle_gamma' in the saved file")
        }
        if (!is.null(likelihood) && likelihood == "gaussian_heteroscedastic") {
          # Up to and including the models saved with num_sets_re = 2, "gaussian_heteroscedastic" denoted the
          # likelihood whose variance predictor contains both fixed and random effects. That model is now called
          # "gaussian_heteroscedastic_fixed_and_random", and "gaussian_heteroscedastic" has a variance predictor
          # with fixed effects only (num_sets_re = 1)
          num_sets_re_saved = model_list[["num_sets_re"]]
          if (is.null(num_sets_re_saved) || num_sets_re_saved > 1) {
            likelihood = "gaussian_heteroscedastic_fixed_and_random"
          }
        }
        likelihood_additional_param = model_list[["likelihood_additional_param"]]
        # Set additionally required data
        private$model_has_been_loaded_from_saved_file = TRUE
        private$cov_pars_loaded_from_file = model_list[["cov_pars"]]
        if (!is.null(model_list[["y"]])) {
          private$y_loaded_from_file = model_list[["y"]]
        }
        if (is.null(model_list[["num_sets_re"]])) {
          private$num_sets_re = 1 # for backwards compatibility
        } else {
          private$num_sets_re = model_list[["num_sets_re"]]
        }
        if (is.null(model_list[["num_sets_fe"]])) {
          private$num_sets_fe = 1 # for backwards compatibility
        } else {
          private$num_sets_fe = model_list[["num_sets_fe"]]
        }
        private$has_covariates = model_list[["has_covariates"]]
        if (model_list[["has_covariates"]]) {
          # Note: the coefficients are restored via 'params$init_coef' in the pseudo call to 'fit'
          #   below and are then kept in C++ (they are read from there by 'get_coef')
          private$num_coef = model_list[["num_coef"]]
          private$num_covariates = model_list[["num_covariates"]]
          private$num_covariates_original <- if (is.null(model_list[["num_covariates_original"]])) private$num_covariates else model_list[["num_covariates_original"]]
          if (private$num_coef != private$num_covariates * private$num_sets_fe) stop("incorrect 'num_coef'")
          private$X_loaded_from_file = model_list[["X"]]
          if (is.null(colnames(private$X_loaded_from_file))) {
            private$coef_names <- paste0("Covariate_", 1:private$num_covariates)
          } else {
            private$coef_names <- colnames(private$X_loaded_from_file)
          }
          # The suffixes of the additional predictors are appended below, once the likelihood is known
        }
        private$model_fitted = model_list[["model_fitted"]]
        if (private$model_fitted) {
          private$current_neg_log_likelihood_loaded_from_file <- model_list[["current_neg_log_likelihood"]]
        }
        private$has_offset = model_list[["has_offset"]]
      }# end !is.null(modelfile) | !is.null(model_list)
      
      if (is.null(group_data) & is.null(gp_coords)) {
        if (is.null(num_data)) {
          stop("GPModel: Both ", sQuote("group_data"), " and " , sQuote("gp_coords"),
               " are NULL. Provide at least one of them or provide 'num_data' if you want an iid model ")
        } else {
          # -999 is the reserved group label used by C++ to identify an explicitly requested iid model
          group_data <- rep(-999, num_data)
          private$iid_model <- TRUE
        }
      }
      if (likelihood == "gaussian_heteroscedastic_fixed_and_random") {
        private$num_sets_re = 2
        private$num_sets_fe = 2
        private$extra_fe_block_suffixes = "_scale"
      } else if (likelihood == "gaussian_heteroscedastic" ||
                 likelihood == "zero_censored_power_transformed_normal_heteroscedastic") {
        # A second fixed-effects-only predictor: the log-error variance for "gaussian_heteroscedastic" and
        # the log standard deviation of the latent normal variable for the zero-censored power-transformed normal
        private$num_sets_fe = 2
        private$extra_fe_block_suffixes = "_scale"
      } else if (likelihood == "hurdle_regression_gamma_varying_shape") {
        # Three predictors: the response mean (with random effects), the structural-zero logit, and log(shape)
        private$num_sets_fe = 3
        private$extra_fe_block_suffixes = c("_zero", "_shape")
      } else if (grepl("^(hurdle|zero_inflated)_regression_", likelihood)) {
        # Hurdle / zero-inflated regression zero model (e.g. "hurdle_regression_gamma", "zero_inflated_regression_poisson"):
        # a second fixed-effects-only predictor (zeta = X * alpha) for the structural-zero logit
        private$num_sets_fe = 2
        private$extra_fe_block_suffixes = "_zero"
      } else if (likelihood == "gamma_varying_shape" || likelihood == "hurdle_gamma_varying_shape" ||
                 likelihood == "zero_censored_shifted_gamma_varying_shape") {
        # A second fixed-effects-only predictor for log(shape)
        private$num_sets_fe = 2
        private$extra_fe_block_suffixes = "_shape"
      } else if (grepl("^tweedie(_joint)?_varying_dispersion", likelihood)) {
        # A second fixed-effects-only predictor for log(dispersion)
        private$num_sets_fe = 2
        private$extra_fe_block_suffixes = "_dispersion"
      }
      if (private$model_has_been_loaded_from_saved_file && private$has_covariates &&
          length(private$extra_fe_block_suffixes) > 0) {
        # The coefficient names of a loaded model were set to the base names above, before the likelihood was known
        private$coef_names <- private$append_extra_fe_block_suffixes(private$coef_names)
      }
      private$cov_par_names <- c()
      private$is_ar1_multifidelity <- startsWith(as.character(cov_function), "ar1_mf_")
      private$fidelity_specific_mean <- private$is_ar1_multifidelity && isTRUE(fidelity_specific_mean)
      private$matrix_inversion_method <- as.character(matrix_inversion_method)
      private$seed <- as.integer(seed)
      if (!is.null(num_parallel_threads)) {
        if (num_parallel_threads > 0) {
          private$num_parallel_threads <- as.integer(num_parallel_threads)
        }
      }
      if (is.null(GPU_use)) {
          private$GPU_use = FALSE
      } else {
          private$GPU_use = GPU_use
      }
      if (is.null(likelihood_additional_param)) {
        private$likelihood_additional_param <- likelihood_additional_param
      } else {
        private$likelihood_additional_param <- as.numeric(likelihood_additional_param)
      }
      # Set data for grouped random effects
      group_data_c_str <- NULL
      if (!is.null(group_data)) {
        # Check for correct format
        if (!(is.data.frame(group_data) | is.matrix(group_data) | 
              is.numeric(group_data) | is.character(group_data) | is.factor(group_data))) {
          stop("GPModel: Can only use the following types for as ", sQuote("group_data"),": ",
               sQuote("data.frame"), ", ", sQuote("matrix"), ", ", sQuote("character"),
               ", ", sQuote("numeric"), ", ", sQuote("factor"))
        }
        if (is.data.frame(group_data) | is.numeric(group_data) |
            is.character(group_data) | is.factor(group_data)) {
          group_data <- as.matrix(group_data)
        }
        private$num_group_re <- as.integer(dim(group_data)[2])
        private$num_data <- as.integer(dim(group_data)[1])
        private$group_data <- group_data
        if (is.null(colnames(private$group_data))) {
          new_name <- paste0("Group_", 1:private$num_group_re)
        } else {
          new_name <- colnames(private$group_data)
        }
        private$cov_par_names <- c(private$cov_par_names, new_name)
        private$re_comp_names <- c(private$re_comp_names, new_name)
        group_data_c_str <- private$group_data_to_c_str(group_data)
        private$nb_groups <- private$num_groups(group_data)
        # Set data for grouped random coefficients
        if (!is.null(group_rand_coef_data)) {
          if (is.numeric(group_rand_coef_data)) {
            group_rand_coef_data <- as.matrix(group_rand_coef_data)
          }
          if (is.matrix(group_rand_coef_data)) {
            # Check whether matrix is the correct type first ("double")
            if (storage.mode(group_rand_coef_data) != "double") {
              storage.mode(group_rand_coef_data) <- "double"
            }
          } else {
            stop("GPModel: Can only use ", sQuote("matrix"), " as ", sQuote("group_rand_coef_data"))
          }
          if (dim(group_rand_coef_data)[1] != private$num_data) {
            stop("GPModel: Number of data points in ", sQuote("group_rand_coef_data"), 
                 " does not match number of data points in ", sQuote("group_data"))
          }
          if (is.null(ind_effect_group_rand_coef)) {
            stop("GPModel: Indices of grouped random effects (", 
                 sQuote("ind_effect_group_rand_coef"), ") for random slopes in ", 
                 sQuote("group_rand_coef_data"), " not provided")
          }
          if (dim(group_rand_coef_data)[2] != length(ind_effect_group_rand_coef)) {
            stop("GPModel: Number of random coefficients in ", 
                 sQuote("group_rand_coef_data"), " does not match number in ", 
                 sQuote("ind_effect_group_rand_coef"))
          }
          if (storage.mode(ind_effect_group_rand_coef) != "integer") {
            storage.mode(ind_effect_group_rand_coef) <- "integer"
          }
          if (!is.null(drop_intercept_group_rand_effect)) {
            if (length(drop_intercept_group_rand_effect) != private$num_group_re) {
              stop("GPModel: Length of ", sQuote("drop_intercept_group_rand_effect"), 
                   " does not match number of random effects")
            }
            if (storage.mode(drop_intercept_group_rand_effect) != "logical") {
              stop("GPModel: Can only use ", sQuote("logical"), " as ",
                   sQuote("drop_intercept_group_rand_effect"))
            }
          }
          private$num_group_rand_coef <- as.integer(dim(group_rand_coef_data)[2])
          private$group_rand_coef_data <- group_rand_coef_data
          group_rand_coef_data <- as.vector(matrix((private$group_rand_coef_data))) #convert to correct format for sending to C
          ind_effect_group_rand_coef <- as.vector(ind_effect_group_rand_coef)
          private$ind_effect_group_rand_coef <- ind_effect_group_rand_coef
          private$drop_intercept_group_rand_effect <- drop_intercept_group_rand_effect
          counter_re <- rep(1,private$num_group_re)
          for (ii in 1:private$num_group_rand_coef) {
            if (is.null(colnames(private$group_rand_coef_data))) {
              new_name <- paste0(private$cov_par_names[ind_effect_group_rand_coef[ii]],
                                 "_rand_coef_nb_",counter_re[ind_effect_group_rand_coef[ii]])
              counter_re[ind_effect_group_rand_coef[ii]] <- counter_re[ind_effect_group_rand_coef[ii]] + 1
            } else {
              new_name <- paste0(private$cov_par_names[ind_effect_group_rand_coef[ii]],
                                 "_rand_coef_",colnames(private$group_rand_coef_data)[ii])
            }
            private$cov_par_names <- c(private$cov_par_names,new_name)
            private$re_comp_names <- c(private$re_comp_names,new_name)
          }
          if (!is.null(private$drop_intercept_group_rand_effect)) {
            if (sum(private$drop_intercept_group_rand_effect) > 0) {
              ind_drop <- (1:private$num_group_re)[private$drop_intercept_group_rand_effect]
              private$cov_par_names <- private$cov_par_names[-ind_drop]
              private$re_comp_names <- private$re_comp_names[-which(private$drop_intercept_group_rand_effect)]
            }
          }
        } # End set data for grouped random coefficients
      } # End set data for grouped random effects
      # Set data for Gaussian process part
      private$cover_tree_radius <- as.numeric(cover_tree_radius)##TODO DELETE: this is a hack for setting the quantile parameter
      if (!is.null(gp_coords)) {
        if (private$num_group_re > 0 & gp_approx == "vecchia") {
          gp_approx <- "vecchia_latent"
        }
        # Check for correct format
        if (!(is.data.frame(gp_coords) | is.matrix(gp_coords) | 
              is.numeric(gp_coords))) {
          stop("GPModel: Can only use the following types for as ", sQuote("gp_coords"),": ",
               sQuote("data.frame"), ", ", sQuote("matrix"), ", ", sQuote("numeric"))
        }
        if (is.data.frame(gp_coords) | is.numeric(gp_coords)) {
          gp_coords <- as.matrix(gp_coords)
        }
        if (!is.null(private$num_data)) {
          if (dim(gp_coords)[1] != private$num_data) {
            stop("GPModel: Number of data points in ", sQuote("gp_coords"), 
                 " does not match number of data points in ", sQuote("group_data"))
          }
        } else {
          private$num_data <- as.integer(dim(gp_coords)[1])
        }
        private$num_gp <- 1L
        private$dim_coords <- as.integer(dim(gp_coords)[2])
        private$gp_coords <- gp_coords
        gp_coords <- as.vector(matrix(private$gp_coords)) #convert to correct format for sending to C
        private$cov_function <- as.character(cov_function)
        private$cov_fct_shape <- as.numeric(cov_fct_shape)
        if (!(is.numeric(cov_fct_order) && length(cov_fct_order) == 1L && !is.na(cov_fct_order) &&
              cov_fct_order == round(cov_fct_order))) {
          stop("GPModel: ", sQuote("cov_fct_order"), " must be a single integer")
        }
        private$cov_fct_order <- as.integer(cov_fct_order)
        private$gp_approx <- as.character(gp_approx)
        private$cov_fct_taper_range <- as.numeric(cov_fct_taper_range)
        private$cov_fct_taper_shape <- as.numeric(cov_fct_taper_shape)
        if (!is.null(num_neighbors)) {
          if (num_neighbors > 0) {
            private$num_neighbors <- as.integer(num_neighbors)
          }
        }
        private$vecchia_ordering <- as.character(vecchia_ordering)
        if (!is.null(num_ind_points)) {
          if (num_ind_points > 0) {
            private$num_ind_points <- as.integer(num_ind_points)
          }
        }
        private$cover_tree_radius <- as.numeric(cover_tree_radius)
        private$ind_points_selection <- as.character(ind_points_selection)
        if (startsWith(private$cov_function, "ar1_mf_")) {
          if (private$dim_coords < 2L) {
            stop("AR1 multifidelity covariance functions require at least one input coordinate and a fidelity indicator in the last column")
          }
          if (any(!(private$gp_coords[, private$dim_coords] %in% c(0, 1)))) {
            stop("The last column of gp_coords must contain only 0 (low fidelity) and 1 (high fidelity) for AR1 multifidelity covariance functions")
          }
          base_cov_function <- substring(private$cov_function, nchar("ar1_mf_") + 1L)
          if (base_cov_function == "wendland") {
            stop("The Wendland covariance is not supported as a base covariance for AR1 multifidelity models")
          }
          dim_spatial <- private$dim_coords - 1L
          if (base_cov_function == "space_time_gneiting") {
            base_names <- c("sigma2", "a", "c", "alpha", "nu", "beta", "delta")
          } else if (base_cov_function == "space_time_gneiting_powered_exponential") {
            base_names <- c("sigma2", "a", "c", "alpha", "gamma", "beta", "delta")
          } else if (base_cov_function == "matern_space_time" || base_cov_function == "exponential_space_time") {
            base_names <- c("GP_var", "GP_range_time", "GP_range_space")
          } else if (base_cov_function == "matern_space_time_estimate_shape") {
            base_names <- c("GP_var", "GP_range_time", "GP_range_space", "GP_smoothness")
          } else if (base_cov_function == "matern_estimate_shape") {
            base_names <- c("GP_var", "GP_range", "GP_smoothness")
          } else if (base_cov_function == "matern_ard" || base_cov_function == "gaussian_ard" ||
                     base_cov_function == "exponential_ard") {
            base_names <- c("GP_var", paste0("GP_range_", seq_len(dim_spatial)))
          } else if (base_cov_function == "matern_ard_estimate_shape") {
            base_names <- c("GP_var", paste0("GP_range_", seq_len(dim_spatial)), "GP_smoothness")
          } else if (base_cov_function == "linear") {
            base_names <- "GP_var"
          } else if (base_cov_function == "hurst" || base_cov_function == "hurst_ard") {
            base_names <- c("GP_var", "H")
            if (base_cov_function == "hurst_ard" && dim_spatial > 1L) {
              base_names <- c(base_names, paste0("GP_range_", 2:dim_spatial))
            }
          } else {
            base_names <- c("GP_var", "GP_range")
          }
          private$cov_par_names <- c(private$cov_par_names,
                                     paste0("low_", base_names),
                                     paste0("discrepancy_", base_names),
                                     "rho")
        } else if (private$cov_function == "space_time_gneiting") {
          private$cov_par_names <- c(private$cov_par_names,"sigma2", "a", "c", "alpha", "nu", "beta", "delta")
        } else if (private$cov_function == "space_time_gneiting_powered_exponential") {
          private$cov_par_names <- c(private$cov_par_names,"sigma2", "a", "c", "alpha", "gamma", "beta", "delta")
        } else if (private$cov_function == "matern_space_time" | private$cov_function == "exponential_space_time") {
          private$cov_par_names <- c(private$cov_par_names,"GP_var", "GP_range_time", "GP_range_space")
        } else if (private$cov_function == "matern_space_time_estimate_shape") {
          private$cov_par_names <- c(private$cov_par_names,"GP_var", "GP_range_time", "GP_range_space", "GP_smoothness")
        } else if (private$cov_function == "matern_ard" | private$cov_function == "gaussian_ard" |
                   private$cov_function == "exponential_ard") {
          private$cov_par_names <- c(private$cov_par_names,"GP_var", paste0("GP_range_",1:private$dim_coords))
        } else if (private$cov_function == "wendland" || private$cov_function == "linear" || private$cov_function == "linear_no_woodbury") {
          private$cov_par_names <- c(private$cov_par_names,"GP_var")
        } else if (private$cov_function == "matern_estimate_shape") {
          private$cov_par_names <- c(private$cov_par_names,"GP_var", "GP_range", "GP_smoothness")
        } else if (private$cov_function == "matern_ard_estimate_shape") {
          private$cov_par_names <- c(private$cov_par_names,"GP_var", paste0("GP_range_",1:private$dim_coords), "GP_smoothness")
        } else if (private$cov_function == "hurst" || private$cov_function == "hurst_ard") {
          private$cov_par_names <- c(private$cov_par_names,"GP_var", "H")
          if (private$cov_function == "hurst_ard" && private$dim_coords > 1L) {
            private$cov_par_names <- c(private$cov_par_names,paste0("GP_range_",2:private$dim_coords))
          }
        } else {
          private$cov_par_names <- c(private$cov_par_names,"GP_var", "GP_range")
        }
        private$re_comp_names <- c(private$re_comp_names,"GP")
        # Set data for GP random coefficients
        if (!is.null(gp_rand_coef_data)) {
          if (startsWith(private$cov_function, "ar1_mf_")) {
            stop("AR1 multifidelity covariance functions are not supported for random coefficient Gaussian processes")
          }
          if (is.numeric(gp_rand_coef_data)) {
            gp_rand_coef_data <- as.matrix(gp_rand_coef_data)
          }
          if (is.matrix(gp_rand_coef_data)) {
            # Check whether matrix is the correct type first ("double")
            if (storage.mode(gp_rand_coef_data) != "double") {
              storage.mode(gp_rand_coef_data) <- "double"
            }
          } else {
            stop("GPModel: Can only use ", sQuote("matrix"), " as ", sQuote("gp_rand_coef_data"))
          }
          if (dim(gp_rand_coef_data)[1] != private$num_data) {
            stop("GPModel: Number of data points in ", sQuote("gp_rand_coef_data"), " does not match number of data points")
          }
          if (private$cov_function %in% c("space_time_gneiting", "space_time_gneiting_powered_exponential")) {
            stop("random coefficients are currently not supported for '", private$cov_function, "' ")
          }
          private$num_gp_rand_coef <- as.integer(dim(gp_rand_coef_data)[2])
          private$gp_rand_coef_data <- gp_rand_coef_data
          gp_rand_coef_data <- as.vector(matrix(private$gp_rand_coef_data)) #convert to correct format for sending to C
          # The covariance parameters of a random coefficient GP have the name of the random
          #   coefficient followed by the same suffixes as the ones of the corresponding intercept GP
          if (private$cov_function == "matern_space_time" | private$cov_function == "exponential_space_time") {
            par_name_suffixes <- c("_var", "_range_time", "_range_space")
          } else if (private$cov_function == "matern_space_time_estimate_shape") {
            par_name_suffixes <- c("_var", "_range_time", "_range_space", "_smoothness")
          } else if (private$cov_function == "matern_ard" | private$cov_function == "gaussian_ard" | 
                     private$cov_function == "exponential_ard") {
            par_name_suffixes <- c("_var", paste0("_range_",1:private$dim_coords))
          } else if (private$cov_function == "wendland" || private$cov_function == "linear" || private$cov_function == "linear_no_woodbury") {
            par_name_suffixes <- "_var"
          } else if (private$cov_function == "matern_estimate_shape") {
            par_name_suffixes <- c("_var", "_range", "_smoothness")
          } else if (private$cov_function == "matern_ard_estimate_shape") {
            par_name_suffixes <- c("_var", paste0("_range_",1:private$dim_coords), "_smoothness")
          } else if (private$cov_function == "hurst" || private$cov_function == "hurst_ard") {
            par_name_suffixes <- c("_var", "_H")
            if (private$cov_function == "hurst_ard" && private$dim_coords > 1L) {
              par_name_suffixes <- c(par_name_suffixes, paste0("_range_",2:private$dim_coords))
            }
          } else {
            par_name_suffixes <- c("_var", "_range")
          }
          for (ii in 1:private$num_gp_rand_coef) {
            if (is.null(colnames(private$gp_rand_coef_data))) {
              rand_coef_name <- paste0("GP_rand_coef_nb_", ii)
            } else {
              rand_coef_name <- paste0("GP_rand_coef_", colnames(private$gp_rand_coef_data)[ii])
            }
            private$cov_par_names <- c(private$cov_par_names, paste0(rand_coef_name, par_name_suffixes))
            private$re_comp_names <- c(private$re_comp_names, rand_coef_name)
          }
        } # End set data for GP random coefficients
      } # End set data for Gaussian process part
      
      if (private$num_sets_re == 2) {
        private$cov_par_names <- c(private$cov_par_names, paste0(private$cov_par_names,"_scale"))
        private$re_comp_names <- c(private$re_comp_names, paste0(private$re_comp_names,"_scale"))
      }
      if (likelihood == "gaussian" & gp_approx != "vecchia_latent") {
        private$cov_par_names <- c("Error_var", private$cov_par_names)
      }
      
      # Set IDs for independent processes (cluster_ids)
      if (!is.null(cluster_ids)) {
        private$cluster_ids <- cluster_ids
        cluster_ids_int <- private$convert_cluster_ids(cluster_ids, private$num_data)
        cluster_ids <- cluster_ids_int$cluster_ids
        private$cluster_ids_map_to_int <- cluster_ids_int$map_to_int
          }
      # Set up weights
      if (!is.null(weights)) {
        private$weights <- private$convert_weights(weights, private$num_data)
        private$has_weights <- TRUE
      }
      # Set up additional likelihood data (stored column-major as a matrix with one row per data point)
      num_additional_likelihood_data <- 0L
      if (!is.null(additional_likelihood_data)) {
        private$additional_likelihood_data <- private$convert_additional_likelihood_data(additional_likelihood_data,
                                                                                         private$num_data)
        num_additional_likelihood_data <- as.integer(dim(private$additional_likelihood_data)[2])
      }
      private$likelihood_learning_rate <- as.numeric(likelihood_learning_rate)
      private$determine_num_cov_pars(likelihood)
      if (is.null(private$likelihood_additional_param)) {
        likelihood_additional_param_c <- -999 # internal default values are used
      } else {
        likelihood_additional_param_c <- private$likelihood_additional_param
      }
      
      # Create handle for the GPModel
      handle <- NULL
      # Create handle for the GPModel
      handle <- .Call(
        GPB_CreateREModel_R
        , private$num_data
        , cluster_ids
        , group_data_c_str
        , private$num_group_re
        , group_rand_coef_data
        , private$ind_effect_group_rand_coef
        , private$num_group_rand_coef
        , private$drop_intercept_group_rand_effect
        , private$num_gp
        , gp_coords
        , private$dim_coords
        , gp_rand_coef_data
        , private$num_gp_rand_coef
        , private$cov_function
        , private$cov_fct_shape
        , private$cov_fct_order
        , private$gp_approx
        , private$cov_fct_taper_range
        , private$cov_fct_taper_shape
        , private$num_neighbors
        , private$vecchia_ordering
        , private$num_ind_points
        , private$cover_tree_radius
        , private$ind_points_selection
        , likelihood
        , likelihood_additional_param_c
        , private$matrix_inversion_method
        , private$seed
        , private$num_parallel_threads
        , private$GPU_use
        , private$has_weights
        , private$weights
        , private$likelihood_learning_rate
        , num_additional_likelihood_data
        , private$additional_likelihood_data
      )
      # Check whether the handle was created properly if it was not stopped earlier by a stop call
      if (gpb.is.null.handle(handle)) {
        stop("GPModel: Cannot create handle")
      } else {
        # Add class label
        class(handle) <- "GPModel.handle"
        private$handle <- handle
      }
      private$free_raw_data <- free_raw_data
      # Should we free raw data?
      if (isTRUE(private$free_raw_data)) {
        private$group_data <- NULL
        private$group_rand_coef_data <- NULL
        private$gp_coords <- NULL
        private$gp_rand_coef_data <- NULL
        private$cluster_ids <- NULL
        private$weights <- NULL
        private$additional_likelihood_data <- NULL
      }
      if (private$model_has_been_loaded_from_saved_file) {
        # pseudo call to fit to save things in C++ 
        params <- model_list[["params"]]
        # Before the internal default-value sentinel was changed to -999, any non-positive value of
        #   these parameters was a request for the internal default (the former default was -1), so a
        #   saved model can contain -1, another negative number, or 0, all of which are rejected now
        legacy_sentinels <- list(delta_rel_conv = -999., lr_cov = -999.,
                                 fitc_piv_chol_preconditioner_rank = -999L, m_lbfgs = -999L,
                                 delta_conv_mode_finding = -999.)
        for (param_name in names(legacy_sentinels)) {
          if (!is.null(params[[param_name]]) && params[[param_name]] <= 0) {
            params[[param_name]] <- legacy_sentinels[[param_name]]
          }
        }
        params[["maxit"]] <- 0
        if (private$has_covariates) {
          X_loaded <- private$X_loaded_from_file
          if (private$fidelity_specific_mean && ncol(X_loaded) == 2L * private$num_covariates_original) {
            p_original <- private$num_covariates_original
            X_loaded <- X_loaded[, seq_len(p_original), drop = FALSE] +
              X_loaded[, p_original + seq_len(p_original), drop = FALSE]
            colnames(X_loaded) <- sub("_low$", "", colnames(private$X_loaded_from_file)[seq_len(p_original)])
          }
          self$fit(y = private$y_loaded_from_file, X = X_loaded,
                   params = params, offset = model_list[["offset"]])
        } else {
          self$fit(y = private$y_loaded_from_file, params = params, offset = model_list[["offset"]])
        }
        # The call to 'fit' above has reset this, see the end of 'fit'
        private$model_has_been_loaded_from_saved_file <- TRUE
        # Later fits use the saved maximal number of iterations and not the 0 of the call to 'fit' above
        self$set_optim_params(params = list(maxit = model_list[["params"]][["maxit"]]))
        # The parameters have not been estimated with the saved data if it has been replaced with
        #   'set_conditioning_data'. The call to 'fit' above has reset this
        if (isTRUE(model_list[["conditioning_data_has_been_set"]])) {
          .Call(GPB_SetConditioningDataHasBeenSet_R, private$handle)
          private$conditioning_data_has_been_set <- TRUE
        }
      }
    }, # End initialize
    
    # Find parameters that minimize the negative log-likelihood (=MLE)
    fit = function(y,
                   X = NULL,
                   params = list(),
                   offset = NULL,
                   fixed_effects = NULL) {
      
      if (!is.null(fixed_effects)) {
        stop("The argument 'fixed_effects' is discontinued. Use the renamed equivalent argument 'offset' instead")
      }
      if (gpb.is.null.handle(private$handle)) {
        stop("fit.GPModel: Gaussian process model has not been initialized")
      }
      if ((private$num_cov_pars == 1L && (self$get_likelihood_name() == "gaussian" & private$gp_approx != "vecchia_latent")) ||
          (private$num_cov_pars == 0L && (self$get_likelihood_name() != "gaussian" | private$gp_approx == "vecchia_latent"))) {
        stop("fit.GPModel: No random effects (grouped, spatial, etc.) have been defined")
      }
      if (!is.vector(y)) {
        if (is.matrix(y)) {
          if (dim(y)[2] != 1) {
            stop("fit.GPModel: Can only use ", sQuote("vector"), " as ", sQuote("y"))
          }
        } else{
          stop("fit.GPModel: Can only use ", sQuote("vector"), " as ", sQuote("y"))
        }
      }
      if (storage.mode(y) != "double") {
        storage.mode(y) <- "double"
      }
      y <- as.vector(y)
      if (length(y) != private$num_data) {
        stop("fit.GPModel: Number of data points in ", sQuote("y"), " does not match number of data points of initialized model")
      }# end handling of y
      # The offset of this fit replaces that of a previous fit
      private$has_offset <- !is.null(offset)
      if (!is.null(offset)) {
        self$check_format_offset_data(offset)
        if (storage.mode(offset) != "double") {
          storage.mode(offset) <- "double"
        }
        offset <- as.vector(offset)
      } # end handling of offset
      # Set data linear fixed-effects
      if (!is.null(X)) {
        if (is.numeric(X)) {
          X <- as.matrix(X)
        }
        if (is.matrix(X)) {
          if (storage.mode(X) != "double") {
            storage.mode(X) <- "double"
          }
        } else {
          stop("fit.GPModel: Can only use ", sQuote("matrix"), " as ", sQuote("X"))
        }
        if (dim(X)[1] != private$num_data) {
          stop("fit.GPModel: Number of data points in ", sQuote("X"), " does not match number of data points of initialized model")
        }
        private$num_covariates_original <- as.integer(dim(X)[2])
        if (private$fidelity_specific_mean) {
          fidelity <- private$gp_coords[, private$dim_coords]
          X <- private$expand_fidelity_specific_covariates(X, fidelity, "fit.GPModel")
        }
        private$has_covariates <- TRUE
        private$num_covariates <- as.integer(dim(X)[2])
        private$num_coef <- private$num_covariates * private$num_sets_fe
        if (is.null(colnames(X))) {
          private$coef_names <- paste0("Covariate_", 1:private$num_covariates)
        } else {
          private$coef_names <- colnames(X)
        }
        private$coef_names <- private$append_extra_fe_block_suffixes(private$coef_names)
        X <- as.vector(matrix(X))#matrix() is needed in order that all values are contiguous in memory (when colnames is not NULL)
      } else {
        private$has_covariates <- FALSE
      }
      # end handling of X
      self$set_optim_params(params)
      if (is.null(X)) {
        .Call(
          GPB_OptimCovPar_R
          , private$handle
          , y
          , offset
        )
      } else {
        .Call(
          GPB_OptimLinRegrCoefCovPar_R
          , private$handle
          , y
          , X
          , private$num_covariates
          , offset
        )
      }
      if (private$params$trace) {
        message(paste0("GPModel: Number of iterations until convergence: ", 
                       self$get_num_optim_iter()))
      }
      if (self$get_num_optim_iter() > 0) {
        private$model_fitted <- TRUE
      }
      private$conditioning_data_has_been_set <- FALSE
      # The predictions and the log-likelihood of a model that has been loaded from a file are now those of this fit
      #   and no longer those of the saved model
      private$model_has_been_loaded_from_saved_file <- FALSE
      return(invisible(self))
    },
    
    # Evaluate the negative log-likelihood
    neg_log_likelihood = function(cov_pars, 
                                  y,
                                  fixed_effects = NULL,
                                  aux_pars = NULL) {
      if (gpb.is.null.handle(private$handle)) {
        stop("GPModel: Gaussian process model has not been initialized")
      }
      if ((private$num_cov_pars == 1L && (self$get_likelihood_name() == "gaussian" & private$gp_approx != "vecchia_latent")) ||
          (private$num_cov_pars == 0L && (self$get_likelihood_name() != "gaussian" | private$gp_approx == "vecchia_latent"))) {
        stop("GPModel.neg_log_likelihood: No random effects (grouped, spatial, etc.) have been defined")
      }
      if (is.vector(cov_pars)) {
        if (storage.mode(cov_pars) != "double") {
          storage.mode(cov_pars) <- "double"
        }
        cov_pars <- as.vector(cov_pars)
      } else {
        stop("GPModel.neg_log_likelihood: Can only use ", sQuote("vector"), " as ", 
             sQuote("cov_pars"))
      }
      if (length(cov_pars) != private$num_cov_pars) {
        add_message <- ""
        if (private$gp_approx == "vecchia_latent" || self$get_likelihood_name() == "gaussian_latent") add_message <- ". The error variance should be provided via the 'aux_pars' argument"
        stop("GPModel.neg_log_likelihood: Size of ", sQuote("cov_pars"), 
             " does not correspond to the number of parameters", add_message)
      }
      if (!is.vector(y)) {
        if (is.matrix(y)) {
          if (dim(y)[2] != 1) {
            stop("GPModel.neg_log_likelihood: Can only use ", sQuote("vector"), " as ", sQuote("y"))
          }
        } else{
          stop("GPModel.neg_log_likelihood: Can only use ", sQuote("vector"), " as ", sQuote("y"))
        }
      }
      if (storage.mode(y) != "double") {
        storage.mode(y) <- "double"
      }
      y <- as.vector(y)
      if (length(y) != private$num_data) {
        stop("GPModel.neg_log_likelihood: Number of data points in ", sQuote("y"), " does not match number of data points of initialized model")
      }
      if (!is.null(fixed_effects)) {
        if (is.vector(fixed_effects)) {
          if (storage.mode(fixed_effects) != "double") {
            storage.mode(fixed_effects) <- "double"
          }
          fixed_effects <- as.vector(fixed_effects)
        } else {
          stop("GPModel.neg_log_likelihood: Can only use ", sQuote("vector"), " as ", sQuote("fixed_effects"))
        }
        if (length(fixed_effects) != private$num_data * private$num_sets_fe) {
          stop("GPModel.neg_log_likelihood: Length of ", sQuote("fixed_effects"), " is not correct ")
        }
      }# end fixed_effects
      if (!is.null(aux_pars)) {
        if (!is.vector(aux_pars)) {
          stop("GPModel.neg_log_likelihood: Can only use ", sQuote("vector"), " as ", sQuote("aux_pars"))
        }
        if (storage.mode(aux_pars) != "double") {
          storage.mode(aux_pars) <- "double"
        }
        aux_pars <- as.vector(aux_pars)
        if (length(aux_pars) != self$get_num_aux_pars()) {
          stop("GPModel.neg_log_likelihood: Number of parameters in ", sQuote("aux_pars"), " is not correct")
        }
      }
      # Allocate a fresh writable output buffer. Using the numeric literal `0.`
      # can share the same R scalar across calls; the C API mutates this buffer
      # in place, which can make previously returned values change retroactively.
      negll <- numeric(1L)
      .Call(
        GPB_EvalNegLogLikelihood_R
        , private$handle
        , y
        , cov_pars
        , fixed_effects
        , aux_pars
        , negll
      )
      return(negll)
    },
    
    # Set configuration parameters for the optimizer
    set_optim_params = function(params = list()) {
      if (gpb.is.null.handle(private$handle)) {
        stop("GPModel: Gaussian process model has not been initialized")
      }
      private$update_params(params)
      # prepare for calling C++
      optimizer_cov_c_str <- NULL
      if (!is.null(params[["optimizer_cov"]])) {
        optimizer_cov_c_str <- params[["optimizer_cov"]]
      }
      init_cov_pars <- NULL
      if (!is.null(params[["init_cov_pars"]])) {
        init_cov_pars <- params[["init_cov_pars"]]
      }
      optimizer_coef_c_str <- NULL
      if (!is.null(params[["optimizer_coef"]])) {
        optimizer_coef_c_str <- params[["optimizer_coef"]]
      }
      cg_preconditioner_type_c_str <- NULL
      if (!is.null(params[["cg_preconditioner_type"]])) {
        cg_preconditioner_type_c_str <- params[["cg_preconditioner_type"]]
      }
      init_aux_pars <- NULL
      if (!is.null(params[["init_aux_pars"]])) {
        init_aux_pars <- params[["init_aux_pars"]]
      }
      .Call(
        GPB_SetOptimConfig_R
        , private$handle
        , init_cov_pars
        , private$params[["lr_cov"]]
        , private$params[["acc_rate_cov"]]
        , private$params[["maxit"]]
        , private$params[["delta_rel_conv"]]
        , private$params[["use_nesterov_acc"]]
        , private$params[["nesterov_schedule_version"]]
        , private$params[["trace"]]
        , optimizer_cov_c_str
        , private$params[["momentum_offset"]]
        , private$params[["convergence_criterion"]]
        , private$num_covariates
        , private$params[["init_coef"]]
        , private$params[["lr_coef"]]
        , private$params[["acc_rate_coef"]]
        , optimizer_coef_c_str
        , private$params[["cg_max_num_it"]]
        , private$params[["cg_max_num_it_tridiag"]]
        , private$params[["cg_delta_conv"]]
        , private$params[["num_rand_vec_trace"]]
        , private$params[["reuse_rand_vec_trace"]]
        , cg_preconditioner_type_c_str
        , private$params[["seed_rand_vec_trace"]]
        , private$params[["fitc_piv_chol_preconditioner_rank"]]
        , init_aux_pars
        , private$params[["estimate_aux_pars"]]
        , private$params[["init_coef_aux_pars_from_iid_model"]]
        , private$params[["estimate_cov_par_index"]]
        , private$params[["m_lbfgs"]]
        , private$params[["delta_conv_mode_finding"]]
        , private$params[["max_num_restarts_lbfgs"]]
        , private$params[["cold_restart_lbfgs"]]
        , private$params[["cg_convergence_criterion"]]
        , private$params[["cg_rel_tol"]]
        , private$params[["cg_abs_tol"]]
        , private$params[["cg_multi_rhs_convergence"]]
        , private$params[["reset_modes_line_search_lbfgs"]]
      )
      return(invisible(self))
    },
    
    get_optim_params = function() {
      params <- private$params
      params$optimizer_cov <- .Call(
        GPB_GetOptimizerCovPars_R
        , private$handle
      )
      params$optimizer_coef <- .Call(
        GPB_GetOptimizerCoef_R
        , private$handle
      )
      params$cg_preconditioner_type <- .Call(
        GPB_GetCGPreconditionerType_R
        , private$handle
      )
      init_cov_pars <- numeric(private$num_cov_pars)
      .Call(
        GPB_GetInitCovPar_R
        , private$handle
        , init_cov_pars
      )
      if (sum(abs(init_cov_pars - rep(-1,private$num_cov_pars))) < 1E-6) {
        params["init_cov_pars"] <- list(NULL)
      } else {
        params$init_cov_pars <- init_cov_pars
      }
      if (self$get_num_aux_pars() > 0) {
        init_aux_pars <- numeric(self$get_num_aux_pars())
        .Call(
          GPB_GetInitAuxPars_R
          , private$handle
          , init_aux_pars
        )
        if (sum(abs(init_aux_pars - rep(-1,self$get_num_aux_pars()))) < 1E-6) {
          params["init_aux_pars"] <- list(NULL)
        } else {
          params$init_aux_pars <- init_aux_pars
        }
      } else {
        params["init_aux_pars"] <- list(NULL)
      }
      return(params)
    },
    
    get_cov_pars = function(std_err = FALSE) {
      if (!is.logical(std_err)) {
        stop("GPModel: ", sQuote("std_err"), " needs to be of boolean type ")
      }
      if (!self$can_calculate_standard_errors_cov_pars()) {
        std_err <- FALSE
      }
      private$update_cov_par_names(self$get_likelihood_name())
      if (std_err) {
        optim_pars <- numeric(2 * private$num_cov_pars)
      } else {
        optim_pars <- numeric(private$num_cov_pars)
      }
      .Call(
        GPB_GetCovPar_R
        , private$handle
        , std_err
        , optim_pars
      )
      cov_pars <- optim_pars[1:private$num_cov_pars]
      names(cov_pars) <- private$cov_par_names
      if (std_err) {
        cov_pars_std_err <- optim_pars[1:private$num_cov_pars + private$num_cov_pars]
        cov_pars <- rbind(cov_pars, cov_pars_std_err)
        rownames(cov_pars) <- c("Param.", "Std. err.")
      }
      return(cov_pars)
    },
    
    get_coef = function(std_err = FALSE) {
      if (!is.logical(std_err)) {
        stop("GPModel: ", sQuote("std_err"), " needs to be of boolean type ")
      }
      if (!self$can_calculate_standard_errors_coef()) {
        std_err <- FALSE
      }
      if (is.null(private$num_covariates)) {
        stop("GPModel: ", sQuote("fit"), " has not been called")
      }
      if (std_err) {
        optim_pars <- numeric(2 * private$num_coef)
      } else {
        optim_pars <- numeric(private$num_coef)
      }
      .Call(
        GPB_GetCoef_R
        , private$handle
        , std_err
        , optim_pars
      )
      coef <- optim_pars[1:private$num_coef]
      names(coef) <- private$coef_names
      if (std_err) {
        coef_std_err <- optim_pars[1:private$num_coef+private$num_coef]
        coef <- rbind(coef, coef_std_err)
        rownames(coef) <- c("Param.", "Std. err.")
      }
      return(coef)
    },
    
    get_aux_pars = function(std_err = FALSE) {
      if (!is.logical(std_err)) {
        stop("GPModel: ", sQuote("std_err"), " needs to be of boolean type ")
      }
      if (!self$can_calculate_standard_errors_aux_pars()) {
        std_err <- FALSE
      }
      num_aux_pars <- self$get_num_aux_pars()
      if (num_aux_pars > 0) {
        if (std_err) {
          aux_pars <- numeric(2 * num_aux_pars)
        } else {
          aux_pars <- numeric(num_aux_pars)
        }
        aux_pars_name_str <- .Call(
          GPB_GetAuxPars_R
          , private$handle
          , std_err
          , aux_pars
        )
        aux_pars_name <- strsplit(aux_pars_name_str, "_SEP_")[[1]]
        if (length(aux_pars_name) != num_aux_pars) stop("get_aux_pars: wrong length of 'aux_par_name'")
        if (std_err) {
          aux_pars_std_err <- aux_pars[1:num_aux_pars + num_aux_pars]
          aux_pars <- rbind(aux_pars[1:num_aux_pars], aux_pars_std_err)
          colnames(aux_pars) <- aux_pars_name
          rownames(aux_pars) <- c("Param.", "Std. err.")
        } else {
          names(aux_pars) <- aux_pars_name
        }
      } else {
        aux_pars <- NULL
      }
      return(aux_pars)
    },
    
    set_prediction_data = function(vecchia_pred_type = NULL,
                                   num_neighbors_pred = NULL,
                                   cg_delta_conv_pred = NULL,
                                   cg_convergence_criterion_pred = NULL,
                                   cg_rel_tol_pred = NULL,
                                   cg_abs_tol_pred = NULL,
                                   nsim_var_pred = NULL,
                                   rank_pred_approx_matrix_lanczos = NULL,
                                   group_data_pred = NULL,
                                   group_rand_coef_data_pred = NULL,
                                   gp_coords_pred = NULL,
                                   gp_rand_coef_data_pred = NULL,
                                   cluster_ids_pred = NULL,
                                   X_pred = NULL) {
      num_data_pred <- 0
      group_data_pred_c_str <- NULL
      # Set data for grouped random effects
      if (!is.null(group_data_pred)) {
        # Check for correct format and set meta data
        if (!(is.data.frame(group_data_pred) | is.matrix(group_data_pred) |
              is.numeric(group_data_pred) | is.character(group_data_pred) |
              is.factor(group_data_pred))) {
          stop("set_prediction_data: Can only use the following types for as ", sQuote("group_data_pred"), ": ",
               sQuote("data.frame"), ", ", sQuote("matrix"), ", ", sQuote("character"),
               ", ", sQuote("numeric"), ", ", sQuote("factor"))
        }
        if (is.data.frame(group_data_pred) | is.numeric(group_data_pred) |
            is.character(group_data_pred) | is.factor(group_data_pred)) {
          group_data_pred <- as.matrix(group_data_pred)
        }
        if (dim(group_data_pred)[2] != private$num_group_re) {
          stop("set_prediction_data: Number of grouped random effects in ", sQuote("group_data_pred"), " is not correct")
        }
        num_data_pred <- as.integer(dim(group_data_pred)[1])
        group_data_pred_c_str <- private$group_data_to_c_str(group_data_pred)
        # Set data for grouped random coefficients
        if (!is.null(group_rand_coef_data_pred)) {
          if (is.numeric(group_rand_coef_data_pred)) {
            group_rand_coef_data_pred <- as.matrix(group_rand_coef_data_pred)
          }
          if (is.matrix(group_rand_coef_data_pred)) {
            if (storage.mode(group_rand_coef_data_pred) != "double") {
              storage.mode(group_rand_coef_data_pred) <- "double"
            }
          } else {
            stop("set_prediction_data: Can only use ", sQuote("matrix"), " as group_rand_coef_data_pred")
          }
          if (dim(group_rand_coef_data_pred)[1] != num_data_pred) {
            stop("set_prediction_data: Number of data points in ", sQuote("group_rand_coef_data_pred"), " does not match number of data points in ", sQuote("group_data_pred"))
          }
          if (dim(group_rand_coef_data_pred)[2] != private$num_group_rand_coef) {
            stop("set_prediction_data: Number of random coef in ", sQuote("group_rand_coef_data_pred"), " is not correct")
          }
          group_rand_coef_data_pred <- as.vector(matrix(group_rand_coef_data_pred))
        } # End set data for grouped random coefficients
      } # End set data for grouped random effects
      # Set data for Gaussian process
      if (!is.null(gp_coords_pred)) {
        if (is.numeric(gp_coords_pred)) {
          gp_coords_pred <- as.matrix(gp_coords_pred)
        }
        if (is.matrix(gp_coords_pred)) {
          if (storage.mode(gp_coords_pred) != "double") {
            storage.mode(gp_coords_pred) <- "double"
          }
        } else {
          stop("set_prediction_data: Can only use ", sQuote("matrix"), " as ", sQuote("gp_coords_pred"))
        }
        if (num_data_pred != 0) {
          if (dim(gp_coords_pred)[1] != num_data_pred) {
            stop("set_prediction_data: Number of data points in ", sQuote("gp_coords_pred"), " does not match number of data points in ", sQuote("group_data_pred"))
          }
        } else {
          num_data_pred <- as.integer(dim(gp_coords_pred)[1])
        }
        if (dim(gp_coords_pred)[2] != private$dim_coords) {
          stop("set_prediction_data: Dimension / number of coordinates in ", sQuote("gp_coords_pred"), " is not correct")
        }
        private$gp_coords_pred <- gp_coords_pred
        gp_coords_pred <- as.vector(matrix(gp_coords_pred))
        # Set data for GP random coefficients
        if (!is.null(gp_rand_coef_data_pred)) {
          if (is.numeric(gp_rand_coef_data_pred)) {
            gp_rand_coef_data_pred <- as.matrix(gp_rand_coef_data_pred)
          }
          if (is.matrix(gp_rand_coef_data_pred)) {
            if (storage.mode(gp_rand_coef_data_pred) != "double") {
              storage.mode(gp_rand_coef_data_pred) <- "double"
            }
          } else {
            stop("set_prediction_data: Can only use ", sQuote("matrix"), " as ", sQuote("gp_rand_coef_data_pred"))
          }
          if (dim(gp_rand_coef_data_pred)[1] != num_data_pred) {
            stop("set_prediction_data: Number of data points in ", sQuote("gp_rand_coef_data_pred"), " does not match number of data points")
          }
          if (dim(gp_rand_coef_data_pred)[2] != num_gp_rand_coef) {
            stop("set_prediction_data: Number of covariates in ", sQuote("gp_rand_coef_data_pred"), " is not correct")
          }
          gp_rand_coef_data_pred <- as.vector(matrix(gp_rand_coef_data_pred))
        } # End set data for GP random coefficients
      } # End set data for Gaussian process
      # Set data linear fixed-effects
      if (!is.null(X_pred)) {
        if(!private$has_covariates){
          stop("set_prediction_data: Covariate data provided in ", sQuote("X_pred"), " but model has no linear predictor")
        }
        if (is.numeric(X_pred)) {
          X_pred <- as.matrix(X_pred)
        }
        if (is.matrix(X_pred)) {
          if (storage.mode(X_pred) != "double") {
            storage.mode(X_pred) <- "double"
          }
        } else {
          stop("set_prediction_data: Can only use ", sQuote("matrix"), " as ", sQuote("X_pred"))
        }
        if (dim(X_pred)[1] != num_data_pred) {
          stop("set_prediction_data: Number of data points in ", sQuote("X_pred"), " is not correct")
        }
        if (dim(X_pred)[2] != private$num_covariates_original) {
          stop("set_prediction_data: Number of covariates in ", sQuote("X_pred"), " is not correct")
        }
        if (private$fidelity_specific_mean) {
          if (is.null(private$gp_coords_pred)) {
            stop("set_prediction_data: 'gp_coords_pred' is required for an AR1 multifidelity model with fidelity-specific means")
          }
          X_pred <- private$expand_fidelity_specific_covariates(
            X_pred, private$gp_coords_pred[, private$dim_coords], "set_prediction_data")
        }
        X_pred <- as.vector(matrix(X_pred))
      } # End set data linear fixed-effects
      # Set cluster_ids_pred for independent processes
      cluster_ids_pred_int <- NULL
      if (!is.null(cluster_ids_pred)) {
        cluster_ids_pred_int <- private$convert_cluster_ids_pred(cluster_ids_pred, private$cluster_ids_map_to_int,
                                                                 num_data_pred, "set_prediction_data")
      }
      # Without data, the data for predictions that has been set before is kept. Data for another number of points
      #   replaces all of it, also the parts that are not given (as in C++)
      if (num_data_pred > 0) {
        if (is.null(private$num_data_pred) || num_data_pred != private$num_data_pred) {
          private$cluster_ids_pred <- NULL
        }
        private$num_data_pred <- num_data_pred
      }
      if (!is.null(vecchia_pred_type)) {
        private$vecchia_pred_type <- vecchia_pred_type
      }
      if (!is.null(num_neighbors_pred)) {
        private$num_neighbors_pred <- as.integer(num_neighbors_pred)
      }
      if (!is.null(cg_delta_conv_pred)) {
        private$cg_delta_conv_pred <- as.numeric(cg_delta_conv_pred)
      }
      if (!is.null(cg_convergence_criterion_pred)) {
        if (!is.character(cg_convergence_criterion_pred)) {
          stop("set_prediction_data: Can only use ", sQuote("character"), " as ", sQuote("cg_convergence_criterion_pred"))
        }
        if (!(cg_convergence_criterion_pred %in% c("absolute", "relative"))) {
          stop("set_prediction_data: ", sQuote("cg_convergence_criterion_pred"), " must be ", sQuote("absolute"), " or ", sQuote("relative"))
        }
        private$cg_convergence_criterion_pred <- cg_convergence_criterion_pred
      }
      if (!is.null(cg_rel_tol_pred)) {
        private$cg_rel_tol_pred <- as.numeric(cg_rel_tol_pred)
      }
      if (!is.null(cg_abs_tol_pred)) {
        private$cg_abs_tol_pred <- as.numeric(cg_abs_tol_pred)
      }
      if (!is.null(nsim_var_pred)) {
        private$nsim_var_pred <- as.integer(nsim_var_pred)
      }
      if (!is.null(rank_pred_approx_matrix_lanczos)) {
        private$rank_pred_approx_matrix_lanczos <- as.integer(rank_pred_approx_matrix_lanczos)
      }
      .Call(
        GPB_SetPredictionData_R
        , private$handle
        , num_data_pred
        , cluster_ids_pred_int
        , group_data_pred_c_str
        , group_rand_coef_data_pred
        , gp_coords_pred
        , gp_rand_coef_data_pred
        , X_pred
        , private$vecchia_pred_type
        , private$num_neighbors_pred
        , private$cg_delta_conv_pred
        , private$nsim_var_pred
        , private$rank_pred_approx_matrix_lanczos
        , private$cg_convergence_criterion_pred
        , private$cg_rel_tol_pred
        , private$cg_abs_tol_pred
      )
      if (!is.null(cluster_ids_pred)) {
        private$cluster_ids_pred <- cluster_ids_pred
      }
      return(invisible(self))
    },
    
    predict = function(y = NULL,
                       group_data_pred = NULL,
                       group_rand_coef_data_pred = NULL,
                       gp_coords_pred = NULL,
                       gp_rand_coef_data_pred = NULL,
                       cluster_ids_pred = NULL,
                       predict_cov_mat = FALSE,
                       predict_var = FALSE,
                       sample_posterior = FALSE,
                       sample_prior = FALSE,
                       num_post_samples = 100,
                       num_prior_samples = 100,
                       cov_pars = NULL,
                       X_pred = NULL,
                       use_saved_data = FALSE,
                       predict_response = TRUE,
                       offset = NULL,
                       offset_pred = NULL,
                       fixed_effects = NULL,
                       fixed_effects_pred = NULL,
                       vecchia_pred_type = NULL,
                       num_neighbors_pred = NULL) {
      
      if (!is.null(fixed_effects)) {
        stop("The argument 'fixed_effects' is discontinued. Use the renamed equivalent argument 'offset' instead ")
      }
      if (!is.null(fixed_effects_pred)) {
        stop("The argument 'fixed_effects_pred' is discontinued. Use the renamed equivalent argument 'offset_pred' instead ")
      }
      if (!is.null(vecchia_pred_type)) {
        stop("predict.GPModel: The argument 'vecchia_pred_type' is discontinued. Use the function 'set_prediction_data' to specify this")
      }
      if (!is.null(vecchia_pred_type)) {
        stop("predict.GPModel: The argument 'vecchia_pred_type' is discontinued. Use the function 'set_prediction_data' to specify this")
      }
      if (!is.null(num_neighbors_pred)) {
        stop("predict.GPModel: The argument 'num_neighbors_pred' is discontinued. Use the function 'set_prediction_data' to specify this")
      }
      if (private$model_has_been_loaded_from_saved_file) {
        if (is.null(y)) {
          y <- private$y_loaded_from_file
        }
        if (is.null(cov_pars)) {
          cov_pars <- private$loaded_cov_pars()
        }
      }
      if(predict_cov_mat && predict_var){
        predict_cov_mat <- TRUE
        predict_var <- FALSE
      }
      if (gpb.is.null.handle(private$handle)) {
        stop("predict.GPModel: Gaussian process model has not been initialized")
      }
      group_data_pred_c_str <- NULL
      if (!is.null(y)) {
        if (!is.vector(y)) {
          if (is.matrix(y)) {
            if (dim(y)[2] != 1) {
              stop("predict.GPModel: Can only use ", sQuote("vector"), " as ", sQuote("y"))
            }
          } else {
            stop("predict.GPModel: Can only use ", sQuote("vector"), " as ", sQuote("y"))
          }
        }
        if (storage.mode(y) != "double") {
          storage.mode(y) <- "double"
        }
        y <- as.vector(y)
        if (length(y) != private$num_data) {
          stop("predict.GPModel: Number of data points in ", sQuote("y"), " does not match number of data points of initialized model")
        }
      }
      if (!is.null(cov_pars)) {
        if (is.vector(cov_pars)) {
          if (storage.mode(cov_pars) != "double") {
            storage.mode(cov_pars) <- "double"
          }
          cov_pars <- as.vector(cov_pars)
        } else {
          stop("predict.GPModel: Can only use ", sQuote("vector"), " as ", sQuote("cov_pars"))
        }
        if (length(cov_pars) != private$num_cov_pars) {
          add_message <- ""
          if (private$gp_approx == "vecchia_latent" || self$get_likelihood_name() == "gaussian_latent") add_message <- ". The error variance should be provided via the 'aux_pars' argument"
          stop("predict.GPModel: Size of ", sQuote("cov_pars"), " does not correspond to the number of parameters", add_message)
        }
      }
      # Set data for linear fixed-effects
      if (!is.null(X_pred) & !private$has_covariates) {
        stop("set_prediction_data: Covariate data provided in ", sQuote("X_pred"), " but model has no linear predictor")
      }
      if(private$has_covariates){
        if (is.null(X_pred)) {
          stop("predict.GPModel: No covariate data is provided in ", sQuote("X_pred"), " but model has linear predictor")
        } 
        if (is.numeric(X_pred)) {
          X_pred <- as.matrix(X_pred)
        }
        if (is.matrix(X_pred)) {
          if (storage.mode(X_pred) != "double") {
            storage.mode(X_pred) <- "double"
          }
        } else {
          stop("predict.GPModel: Can only use ", sQuote("matrix"), " as ", sQuote("X_pred"))
        }
        if (private$iid_model) {
          group_data_pred <- rep(0,dim(X_pred)[1])
        }
      }# End set data for linear fixed-effects
      if (!use_saved_data) {
        num_data_pred <- 0
        # Set data for grouped random effects
        if (private$num_group_re > 0) {
          if (is.null(group_data_pred)) {
            stop("predict.GPModel: the argument ", sQuote("group_data_pred"), " is missing")
          } else {
            # Check for correct format and set meta data
            if (!(is.data.frame(group_data_pred) | is.matrix(group_data_pred) |
                  is.numeric(group_data_pred) | is.character(group_data_pred) |
                  is.factor(group_data_pred))) {
              stop("predict.GPModel: Can only use the following types for as ", sQuote("group_data_pred"), ": ",
                   sQuote("data.frame"), ", ", sQuote("matrix"), ", ", sQuote("character"),
                   ", ", sQuote("numeric"), ", ", sQuote("factor"))
            }
            if (is.data.frame(group_data_pred) | is.numeric(group_data_pred) |
                is.character(group_data_pred) | is.factor(group_data_pred)) {
              group_data_pred <- as.matrix(group_data_pred)
            }
            if (dim(group_data_pred)[2] != private$num_group_re) {
              stop("predict.GPModel: Number of grouped random effects in ", sQuote("group_data_pred"), " does not correspond to the number of random effects in the training data")
            }
            num_data_pred <- as.integer(dim(group_data_pred)[1])
            group_data_pred_c_str <- private$group_data_to_c_str(group_data_pred)
          }
        } # End set data for grouped random coefficients
        # Set data for grouped random coefficients
        if (private$num_group_rand_coef > 0) {
          if (is.null(group_rand_coef_data_pred)) {
            stop("predict.GPModel: the argument ", sQuote("group_rand_coef_data_pred"), " is missing")
          } else {
            if (is.numeric(group_rand_coef_data_pred)) {
              group_rand_coef_data_pred <- as.matrix(group_rand_coef_data_pred)
            }
            if (is.matrix(group_rand_coef_data_pred)) {
              if (storage.mode(group_rand_coef_data_pred) != "double") {
                storage.mode(group_rand_coef_data_pred) <- "double"
              }
            } else {
              stop("predict.GPModel: Can only use ", sQuote("matrix"), " as group_rand_coef_data_pred")
            }
            if (dim(group_rand_coef_data_pred)[1] != num_data_pred) {
              stop("predict.GPModel: Number of data points in ", sQuote("group_rand_coef_data_pred"), " does not match number of data points in ", sQuote("group_data_pred"))
            }
            if (dim(group_rand_coef_data_pred)[2] != private$num_group_rand_coef) {
              stop("predict.GPModel: Number of covariates in ", sQuote("group_rand_coef_data_pred"), " is not correct")
            }
            group_rand_coef_data_pred <- as.vector(matrix(group_rand_coef_data_pred))
          }
        } # End set data for grouped random coefficients
        # Set data for Gaussian process
        if (private$num_gp > 0) {
          if (is.null(gp_coords_pred)) {
            stop("predict.GPModel: the argument ", sQuote("gp_coords_pred"), " is missing")
          } else {
            if (is.numeric(gp_coords_pred)) {
              gp_coords_pred <- as.matrix(gp_coords_pred)
            }
            if (is.matrix(gp_coords_pred)) {
              if (storage.mode(gp_coords_pred) != "double") {
                storage.mode(gp_coords_pred) <- "double"
              }
            } else {
              stop("predict.GPModel: Can only use ", sQuote("matrix"), " as ", sQuote("gp_coords_pred"))
            }
            if (num_data_pred != 0) {
              if (dim(gp_coords_pred)[1] != num_data_pred) {
                stop("predict.GPModel: Number of data points in ", sQuote("gp_coords_pred"), " does not match number of data points in ", sQuote("group_data_pred"))
              }
            } else {
              num_data_pred <- as.integer(dim(gp_coords_pred)[1])
            }
            if (dim(gp_coords_pred)[2] != private$dim_coords) {
              stop("predict.GPModel: Dimension / number of coordinates in ", sQuote("gp_coords_pred"), " is not correct")
            }
            private$gp_coords_pred <- gp_coords_pred
            gp_coords_pred <- as.vector(matrix(gp_coords_pred))
          }
        } # End set data for Gaussian process
        # Set data for GP random coefficients
        if (private$num_gp_rand_coef > 0) {
          if (is.null(gp_rand_coef_data_pred)) {
            stop("predict.GPModel: the argument ", sQuote("gp_rand_coef_data_pred"), " is missing")
          } else {
            if (is.numeric(gp_rand_coef_data_pred)) {
              gp_rand_coef_data_pred <- as.matrix(gp_rand_coef_data_pred)
            }
            if (is.matrix(gp_rand_coef_data_pred)) {
              if (storage.mode(gp_rand_coef_data_pred) != "double") {
                storage.mode(gp_rand_coef_data_pred) <- "double"
              }
            } else {
              stop("predict.GPModel: Can only use ", sQuote("matrix"), " as ", sQuote("gp_rand_coef_data_pred"))
            }
            if (dim(gp_rand_coef_data_pred)[1] != num_data_pred) {
              stop("predict.GPModel: Number of data points in ", sQuote("gp_rand_coef_data_pred"), " does not match number of data points")
            }
            if (dim(gp_rand_coef_data_pred)[2] != private$num_gp_rand_coef) {
              stop("predict.GPModel: Number of covariates in ", sQuote("gp_rand_coef_data_pred"), " is not correct")
            }
            gp_rand_coef_data_pred <- as.vector(matrix(gp_rand_coef_data_pred))
          }
        } # End set data for GP random coefficients
        # Set data for linear fixed-effects
        if (private$has_covariates) {
          if (dim(X_pred)[1] != num_data_pred) {
            stop("predict.GPModel: Number of data points in ", sQuote("X_pred"), " is not correct")
          }
          if (dim(X_pred)[2] != private$num_covariates_original) {
            stop("predict.GPModel: Number of covariates in ", sQuote("X_pred"), " is not correct")
          }
          if (private$fidelity_specific_mean) {
            if (is.null(private$gp_coords_pred)) {
              stop("predict.GPModel: 'gp_coords_pred' is required for an AR1 multifidelity model with fidelity-specific means")
            }
            X_pred <- private$expand_fidelity_specific_covariates(
              X_pred, private$gp_coords_pred[, private$dim_coords], "predict.GPModel")
          }
          X_pred <- as.vector(matrix(X_pred))
        }
        # Set cluster_ids_pred for independent processes
        if (!is.null(cluster_ids_pred)) {
          cluster_ids_pred <- private$convert_cluster_ids_pred(cluster_ids_pred, private$cluster_ids_map_to_int,
                                                               num_data_pred, "predict.GPModel")
        }
      } else { # use_saved_data
        cluster_ids_pred <- NULL
        group_data_pred_c_str <- NULL
        group_rand_coef_data_pred <- NULL
        gp_coords_pred <- NULL
        gp_rand_coef_data_pred <- NULL
        X_pred <- NULL
        num_data_pred <- private$num_data_pred
        if (is.null(private$num_data_pred)) {
          stop("predict.GPModel: No data has been set for making predictions. 
               Call set_prediction_data first")
        }
      }
      if (storage.mode(predict_cov_mat) != "logical") {
        stop("predict.GPModel: Can only use ", sQuote("logical"), " as ", sQuote("predict_cov_mat"))
      }
      if (storage.mode(predict_var) != "logical") {
        stop("predict.GPModel: Can only use ", sQuote("logical"), " as ", sQuote("predict_var"))
      }
      if (storage.mode(sample_posterior) != "logical") {
        stop("predict.GPModel: Can only use ", sQuote("logical"), " as ", sQuote("sample_posterior"))
      }
      if (storage.mode(sample_prior) != "logical") {
        stop("predict.GPModel: Can only use ", sQuote("logical"), " as ", sQuote("sample_prior"))
      }
      if (storage.mode(predict_response) != "logical") {
        stop("predict.GPModel: Can only use ", sQuote("logical"), " as ", sQuote("predict_response"))
      }
      if (!is.null(offset)) {
        self$check_format_offset_data(offset)
        if (storage.mode(offset) != "double") {
          storage.mode(offset) <- "double"
        }
        offset <- as.vector(offset)
      }# end offset
      if (!is.null(offset_pred)) {
        if (is.vector(offset_pred)) {
          if (storage.mode(offset_pred) != "double") {
            storage.mode(offset_pred) <- "double"
          }
          offset_pred <- as.vector(offset_pred)
        } else {
          stop("predict.GPModel: Can only use ", sQuote("vector"), " as ", sQuote("offset_pred"))
        }
        if (length(offset_pred) != (num_data_pred * private$num_sets_fe)) {
          stop("predict.GPModel: Length of ", sQuote("offset_pred"), " is incorrect. Expected ",
               num_data_pred * private$num_sets_fe, " (= ", num_data_pred,
               " prediction data point(s) * ", private$num_sets_fe,
               " fixed-effect set(s)), but got ", length(offset_pred), ". ",
               "For GPBoost predictions, this often means that the random-effect prediction data ",
               "(e.g., ", sQuote("group_data_pred"), " or ", sQuote("gp_coords_pred"),
               ") has a different number of rows than ", sQuote("data"),
               " used for the tree ensemble.")
        }
      }# end offset_pred
      if (sample_posterior) {
        num_post_samples <- gpb.check.num.samples(num_post_samples, "num_post_samples")
      }
      if (sample_prior) {
        num_prior_samples <- gpb.check.num.samples(num_prior_samples, "num_prior_samples")
      }
      # The numbers of simulated vectors are checked before the memory for the output is allocated
      .Call(
        GPB_CheckNumSimulatedVectorsPred_R
        , private$handle
        , num_data_pred
        , predict_cov_mat
        , predict_var
        , predict_response
        , sample_posterior
        , as.integer(num_post_samples)
        , cluster_ids_pred
        , use_saved_data
      )
      # Number of location parameter blocks with predictive means and variances on the output
      num_blocks <- 1L
      if (!predict_response) {
        num_blocks <- private$num_sets_fe
      }
      # Pre-allocate empty vector. Its length and the positions in it are calculated with doubles, since they can
      # exceed the largest integer
      num_data_pred <- as.double(num_data_pred)
      num_post_samples <- as.double(num_post_samples)
      num_prior_samples <- as.double(num_prior_samples)
      size_allocate <- 0
      if (!sample_prior) {
        size_allocate <- size_allocate + num_data_pred * num_blocks
      }
      if (predict_var) {
        size_allocate <- size_allocate + num_data_pred * num_blocks
      } else if (predict_cov_mat) {
        size_allocate <- size_allocate + num_data_pred * num_data_pred
      }
      if (sample_posterior) {
        size_allocate <- size_allocate + num_data_pred * num_post_samples
      }
      if (sample_prior) {
        size_allocate <- size_allocate + private$num_data * num_prior_samples
      }
      preds <- numeric(size_allocate)
      .Call(
        GPB_PredictREModel_R
        , private$handle
        , y
        , num_data_pred
        , predict_cov_mat
        , predict_var
        , predict_response
        , sample_posterior
        , sample_prior
        , as.integer(num_post_samples)
        , as.integer(num_prior_samples)
        , cluster_ids_pred
        , group_data_pred_c_str
        , group_rand_coef_data_pred
        , gp_coords_pred
        , gp_rand_coef_data_pred
        , cov_pars
        , X_pred
        , use_saved_data
        , offset
        , offset_pred
        , preds
      )
      # Process C++ output: the means of all blocks, followed by the covariance matrix of the first
      #   block or the variances of all blocks, and the samples
      pred_mean <- NA
      pred_cov_mat <- NA
      pred_var <- NA
      posterior_samples <- NA
      prior_samples <- NA
      num_extra_blocks <- length(private$extra_fe_block_suffixes)
      pred_mean_extra <- rep(list(NA), num_extra_blocks)
      pred_var_extra <- rep(list(NA), num_extra_blocks)
      idx_start_post_sample <- 0
      if (!sample_prior) {
        pred_mean <- preds[1:num_data_pred]
        for (k in seq_len(num_blocks - 1L)) {
          pred_mean_extra[[k]] <- preds[1:num_data_pred + num_data_pred * k]
        }
        idx_start_post_sample <- idx_start_post_sample + num_data_pred * num_blocks
      }
      if (predict_var) {
        pred_var <- preds[1:num_data_pred + idx_start_post_sample]
        for (k in seq_len(num_blocks - 1L)) {
          pred_var_extra[[k]] <- preds[1:num_data_pred + idx_start_post_sample + num_data_pred * k]
        }
        idx_start_post_sample <- idx_start_post_sample + num_data_pred * num_blocks
      } else if (predict_cov_mat) {
        pred_cov_mat <- matrix(preds[1:(num_data_pred^2) + idx_start_post_sample],ncol=num_data_pred)
        idx_start_post_sample <- idx_start_post_sample + num_data_pred^2
      }
      if (sample_posterior) {
        posterior_samples <- matrix(preds[1:(num_data_pred*num_post_samples) + idx_start_post_sample], ncol=num_post_samples)
        idx_start_post_sample <- idx_start_post_sample + num_data_pred*num_post_samples
      }
      if (sample_prior) {
        prior_samples <- matrix(preds[1:(private$num_data*num_prior_samples) + idx_start_post_sample], ncol=num_prior_samples)
      }
      result <- list(mu=pred_mean,cov=pred_cov_mat,var=pred_var,posterior_samples=posterior_samples,prior_samples=prior_samples)
      for (k in seq_len(num_extra_blocks)) {
        result[[paste0("mu", private$extra_fe_block_suffixes[k])]] <- pred_mean_extra[[k]]
        result[[paste0("var", private$extra_fe_block_suffixes[k])]] <- pred_var_extra[[k]]
      }
      return(result)
    },
    
    predict_training_data_random_effects = function(predict_var = FALSE,
                                                    offset = NULL) {
      if(isTRUE(private$model_has_been_loaded_from_saved_file)){
        stop("GPModel: 'predict_training_data_random_effects' is currently not implemented for models that have been loaded from a saved file. Use the 'predict' function instead ")
      }
      if (isTRUE(private$used_in_gpboost_algorithm) && is.null(offset)) {
        stop("predict_training_data_random_effects.GPModel: This GPModel is used in a GPBoost model. ",
             "Call ", sQuote("predict_training_data_random_effects"), " on the ", sQuote("gpb.Booster"),
             " object instead, e.g. ", sQuote("predict_training_data_random_effects(bst)"), ". ",
             "The Booster is needed to provide the training tree fixed effects as an offset.")
      }
      num_re_comps = (private$num_group_re + private$num_group_rand_coef + 
                        private$num_gp + private$num_gp_rand_coef) * private$num_sets_re
      if (!is.null(private$drop_intercept_group_rand_effect)) {
        num_re_comps <- num_re_comps - sum(private$drop_intercept_group_rand_effect)
      }
      if (storage.mode(predict_var) != "logical") {
        stop("predict_training_data_random_effects.GPModel: Can only use ", 
             sQuote("logical"), " as ", sQuote("predict_var"))
      }
      if (!is.null(offset)) {
        if (!is.vector(offset)) {
          if (is.matrix(offset)) {
            if (dim(offset)[2] != 1) {
              stop("predict_training_data_random_effects.GPModel: Can only use ",
                   sQuote("vector"), " as ", sQuote("offset"))
            }
          } else {
            stop("predict_training_data_random_effects.GPModel: Can only use ",
                 sQuote("vector"), " as ", sQuote("offset"))
          }
        }
        if (storage.mode(offset) != "double") {
          storage.mode(offset) <- "double"
        }
        offset <- as.vector(offset)
        if (length(offset) != private$num_data * private$num_sets_fe) {
          stop("predict_training_data_random_effects.GPModel: Length of ",
               sQuote("offset"), " must be equal to the number of training data points times the number of fixed-effect sets")
        }
      }
      if (predict_var) {
        re_preds <- numeric(private$num_data * num_re_comps * 2)
      } else {
        re_preds <- numeric(private$num_data * num_re_comps)
      }
      
      .Call(
        GPB_PredictREModelTrainingDataRandomEffects_R
        , private$handle
        , NULL
        , NULL
        , offset
        , predict_var
        , re_preds
      )
      if (predict_var) {
        re_preds <- matrix(re_preds, ncol = 2 * num_re_comps, 
                           dimnames = list(NULL, c(private$re_comp_names,
                                                   paste0(private$re_comp_names, "_var"))))
      } else {
        re_preds <- matrix(re_preds, ncol = num_re_comps, 
                           dimnames = list(NULL, private$re_comp_names))
      }
      return(re_preds)
    },
    
    set_conditioning_data = function(y,
                                     group_data = NULL,
                                     group_rand_coef_data = NULL,
                                     gp_coords = NULL,
                                     gp_rand_coef_data = NULL,
                                     cluster_ids = NULL,
                                     X = NULL,
                                     offset = NULL,
                                     weights = NULL,
                                     additional_likelihood_data = NULL) {
      if (isTRUE(private$used_in_gpboost_algorithm)) {
        stop("set_conditioning_data.GPModel: This GPModel is used in a GPBoost model. ",
             "Call ", sQuote("set_conditioning_data"), " on the ", sQuote("gpb.Booster"),
             " object instead, since the fixed effects of the tree ensemble are needed")
      }
      private$replace_conditioning_data(y = y, group_data = group_data, group_rand_coef_data = group_rand_coef_data,
                                        gp_coords = gp_coords, gp_rand_coef_data = gp_rand_coef_data,
                                        cluster_ids = cluster_ids, X = X, offset = offset, weights = weights,
                                        additional_likelihood_data = additional_likelihood_data)
      return(invisible(self))
    },

    get_group_data = function() {##TODO: get all this data from C++ and don't double save this here in R
      if(isTRUE(private$free_raw_data)){
        stop("GPModel: cannot return ", sQuote("group_data"), ",
          please set ", sQuote("free_raw_data = FALSE"), " when you create the ", sQuote("GPModel"))
      }
      return(private$group_data)
    },
    
    get_group_rand_coef_data = function() {
      if(isTRUE(private$free_raw_data)){
        stop("GPModel: cannot return ", sQuote("group_rand_coef_data"), ",
          please set ", sQuote("free_raw_data = FALSE"), " when you create the ", sQuote("GPModel"))
      }
      return(private$group_rand_coef_data)
    },
    
    get_gp_coords = function() {
      if(isTRUE(private$free_raw_data)){
        stop("GPModel: cannot return ", sQuote("gp_coords"), ",
          please set ", sQuote("free_raw_data = FALSE"), " when you create the ", sQuote("GPModel"))
      }
      return(private$gp_coords)
    },
    
    get_gp_rand_coef_data = function() {
      if(isTRUE(private$free_raw_data)){
        stop("GPModel: cannot return ", sQuote("gp_rand_coef_data"), ",
          please set ", sQuote("free_raw_data = FALSE"), " when you create the ", sQuote("GPModel"))
      }
      return(private$gp_rand_coef_data)
    },
    
    get_cluster_ids = function() {
      if(isTRUE(private$free_raw_data)){
        stop("GPModel: cannot return ", sQuote("cluster_ids"), ",
             please set ", sQuote("free_raw_data = FALSE"), " when you create the ", sQuote("GPModel"))
      }
      return(private$cluster_ids)
    },
    
    get_weights = function() {
      if(isTRUE(private$free_raw_data)){
        stop("GPModel: cannot return ", sQuote("weights"), ",
             please set ", sQuote("free_raw_data = FALSE"), " when you create the ", sQuote("GPModel"))
      }
      return(private$weights)
    },

    get_additional_likelihood_data = function() {
      if(isTRUE(private$free_raw_data)){
        stop("GPModel: cannot return ", sQuote("additional_likelihood_data"), ",
             please set ", sQuote("free_raw_data = FALSE"), " when you create the ", sQuote("GPModel"))
      }
      return(private$additional_likelihood_data)
    },
    
    get_response_data = function() {
      response_data <- numeric(private$num_data)
      .Call(
        GPB_GetResponseData_R
        , private$handle
        , response_data
      )
      return(response_data)
    },
    
    get_covariate_data = function() {
      if (!private$has_covariates) {
        stop("GPModel: Model has no covariate data for linear predictor")
      }
      covariate_data <- numeric(private$num_data * private$num_covariates)
      .Call(
        GPB_GetCovariateData_R
        , private$handle
        , covariate_data
      )
      covariate_data <- matrix(covariate_data,ncol=private$num_covariates)
      return(covariate_data)
    },
    
    check_format_offset_data = function(offset, num_data = private$num_data) {
      if (!is.vector(offset)) {
        if (is.matrix(offset)) {
          if (dim(offset)[2] != 1) {
            stop("GPModel: Can only use ", sQuote("vector"), " as ", sQuote("offset"))
          }
        } else{
          stop("GPModel: Can only use ", sQuote("vector"), " as ", sQuote("offset"))
        }
      }
      offset <- as.vector(offset)
      if (length(offset) != (num_data *  private$num_sets_fe)) {
        stop("GPModel: Length of ", sQuote("offset"), " is incorrect. Expected ",
             num_data * private$num_sets_fe, " (= ", num_data,
             " training data point(s) * ", private$num_sets_fe,
             " fixed-effect set(s)), but got ", length(offset), ".")
      }
    },

    get_offset_data = function() {
      if (!private$has_offset) {
        stop("GPModel: Model has no offset ")
      }
      offset <- numeric(private$num_data * private$num_sets_fe)
      .Call(
        GPB_GetOffsetData_R
        , private$handle
        , offset
      )
      return(offset)
    },
    
    set_offset_data = function(offset) {
      private$has_offset <- TRUE
      self$check_format_offset_data(offset)
      if (storage.mode(offset) != "double") {
        storage.mode(offset) <- "double"
      }
      offset <- as.vector(offset)
      .Call(
        GPB_SetOffsetData_R
        , private$handle
        , offset
      )
    },
    
    get_num_data = function() {
      return(private$num_data)
    },
    
    get_num_optim_iter = function() {
      num_it <- integer(1)
      .Call(
        GPB_GetNumIt_R
        , private$handle
        , num_it
      )
      return(num_it)
    },
    
    get_num_cg_steps = function() {
      num_it <- integer(1)
      .Call(
        GPB_GetNumCGSteps_R
        , private$handle
        , num_it
      )
      return(num_it)
    },
    
    get_num_cg_steps_tridiag = function() {
      num_it <- integer(1)
      .Call(
        GPB_GetNumCGStepsTridiag_R
        , private$handle
        , num_it
      )
      return(num_it)
    },
    
    get_num_mode_finding_steps = function() {
      num_it <- integer(1)
      .Call(
        GPB_GetNumModeFindingSteps_R
        , private$handle
        , num_it
      )
      return(num_it)
    },
    
    can_calculate_standard_errors_cov_pars = function() {
      if (self$get_likelihood_name() == "asymmetric_laplace") {
        return(FALSE)# no standard errors for quantile regression, see 'can_calculate_standard_errors_coef'
      }
      out <- integer(1)
      .Call(
        GPB_CanCalculateStandardErrorsCovPars_R
        , private$handle
        , out
      )
      return(as.logical(out))
    },

    can_calculate_standard_errors_aux_pars = function() {
      if (self$get_likelihood_name() == "asymmetric_laplace") {
        return(FALSE)# no standard errors for quantile regression, see 'can_calculate_standard_errors_coef'
      }
      out <- integer(1)
      .Call(
        GPB_CanCalculateStandardErrorsAuxPars_R
        , private$handle
        , out
      )
      return(as.logical(out))
    },

    # For quantile regression ('asymmetric_laplace'), no standard errors are calculated: the (approximate)
    #   marginal likelihood is a pseudo-likelihood which is not smooth, and standard errors obtained from its
    #   (approximated) Hessian are not valid. Standard errors also depend on the data used for estimating the
    #   parameters, which is not in the model anymore after 'set_conditioning_data'
    can_calculate_standard_errors_coef = function() {
      return(self$get_likelihood_name() != "asymmetric_laplace" && !private$conditioning_data_has_been_set)
    },

    set_used_in_gpboost_algorithm = function() {
      # Standard errors of covariance and auxiliary parameters cannot be calculated for a model that is used
      #   in the GPBoost algorithm since they require the fixed effects given by the tree ensemble
      private$used_in_gpboost_algorithm <- TRUE
      .Call(
        GPB_SetUsedInGPBoostAlgorithm_R
        , private$handle
      )
      return(invisible(NULL))
    },

    get_num_aux_pars = function() {
      num_aux_pars <- integer(1)
      .Call(
        GPB_GetNumAuxPars_R
        , private$handle
        , num_aux_pars
      )
      return(num_aux_pars)
    },
    
    get_current_neg_log_likelihood = function() {
      if (private$model_has_been_loaded_from_saved_file) {
        negll <- private$current_neg_log_likelihood_loaded_from_file
      } else {
        negll <- numeric(1L)
        .Call(
          GPB_GetCurrentNegLogLikelihood_R
          , private$handle
          , negll
        )
      }
      return(negll + 0.) # add 0. to avoid undesired copy override issues
    },
    
    get_likelihood_name = function() {
      ll_name <- .Call(
        GPB_GetLikelihoodName_R
        , private$handle
      )
      return(ll_name)
    },
    
    set_likelihood = function(likelihood) {
      if (!is.character(likelihood)) {
        stop("set_likelihood: Can only use ", sQuote("character"), " as ", sQuote("likelihood"))
      }
      private$update_cov_par_names(likelihood)
      .Call(
        GPB_SetLikelihood_R
        , private$handle
        , likelihood
      )
      return(invisible(self))
    },
    
    has_fidelity_specific_mean = function() {
      private$fidelity_specific_mean
    },

    get_fidelity_indicator = function(prediction = FALSE) {
      coords <- if (prediction) private$gp_coords_pred else private$gp_coords
      if (is.null(coords)) return(NULL)
      as.vector(coords[, private$dim_coords])
    },

    model_to_list = function(include_response_data=TRUE) {
      if (isTRUE(private$free_raw_data)) {
        stop("model_to_list: cannot convert to json when free_raw_data=TRUE has been set")
      }
      model_list <- list()
      # Parameters
      model_list[["params"]] <- self$get_optim_params()
      model_list[["likelihood"]] <- self$get_likelihood_name()
      model_list[["likelihood_additional_param"]] <- private$likelihood_additional_param
      if (private$model_has_been_loaded_from_saved_file) {
        model_list[["cov_pars"]] <- private$loaded_cov_pars()
      } else {
        model_list[["cov_pars"]] <- self$get_cov_pars()
      }
      model_list[["params"]][["init_cov_pars"]] <- model_list[["cov_pars"]]
      # Response data
      if (include_response_data) {
        model_list[["y"]] <- self$get_response_data()
      }
      # Offset
      model_list[["has_offset"]] <- private$has_offset
      if (private$has_offset) {
        model_list[["offset"]] <- self$get_offset_data()
      }
      # Random effects / GP data
      model_list[["group_data"]] <- self$get_group_data()
      model_list[["nb_groups"]] <- private$nb_groups
      model_list[["group_rand_coef_data"]] <- self$get_group_rand_coef_data()
      model_list[["gp_coords"]] <- self$get_gp_coords()
      model_list[["gp_rand_coef_data"]] <- self$get_gp_rand_coef_data()
      model_list[["ind_effect_group_rand_coef"]] <- private$ind_effect_group_rand_coef
      model_list[["drop_intercept_group_rand_effect"]] <- private$drop_intercept_group_rand_effect
      model_list[["cluster_ids"]] <- self$get_cluster_ids()
      model_list[["num_neighbors"]] <- private$num_neighbors
      model_list[["vecchia_ordering"]] <- private$vecchia_ordering
      model_list[["cov_function"]] <- private$cov_function
      model_list[["fidelity_specific_mean"]] <- private$fidelity_specific_mean
      model_list[["cov_fct_shape"]] <- private$cov_fct_shape
      model_list[["cov_fct_order"]] <- private$cov_fct_order
      model_list[["gp_approx"]] <- private$gp_approx
      model_list[["matrix_inversion_method"]] <- private$matrix_inversion_method
      model_list[["weights"]] <- private$weights
      model_list[["additional_likelihood_data"]] <- private$additional_likelihood_data
      model_list[["likelihood_learning_rate"]] <- private$likelihood_learning_rate
      model_list[["cov_fct_taper_range"]] <- private$cov_fct_taper_range
      model_list[["cov_fct_taper_shape"]] <- private$cov_fct_taper_shape
      model_list[["num_ind_points"]] <- private$num_ind_points
      model_list[["cover_tree_radius"]] <- private$cover_tree_radius
      model_list[["ind_points_selection"]] <- private$ind_points_selection
      model_list[["seed"]] <- private$seed
      model_list[["num_parallel_threads"]] <- private$num_parallel_threads
      model_list[["GPU_use"]] <- private$GPU_use
      model_list[["num_sets_re"]] <- private$num_sets_re
      model_list[["num_sets_fe"]] <- private$num_sets_fe
      # Covariate data
      model_list[["has_covariates"]] <- private$has_covariates
      if (private$has_covariates) {
        model_list[["coefs"]] <- self$get_coef()
        model_list[["params"]][["init_coef"]] <- model_list[["coefs"]]
        model_list[["num_covariates"]] <- private$num_covariates
        model_list[["num_covariates_original"]] <- private$num_covariates_original
        model_list[["num_coef"]] <- private$num_coef
        model_list[["X"]] <- self$get_covariate_data()
      }
      # Additional likelihood parameters (e.g., shape parameter for a gamma or negative_binomial likelihood)
      model_list[["params"]][["init_aux_pars"]] <- self$get_aux_pars()
      # Note: for simplicity, this is put into 'init_aux_pars'. When loading the model, 'init_aux_pars' are correctly set
      model_list[["model_fitted"]] <- private$model_fitted
      if (private$model_fitted) {
        model_list[["current_neg_log_likelihood"]] <- self$get_current_neg_log_likelihood()
      }
      model_list[["conditioning_data_has_been_set"]] <- private$conditioning_data_has_been_set
      # Make sure that data is saved in correct format by RJSONIO::toJSON
      MAYBE_CONVERT_TO_VECTOR <- c("cov_pars", "group_data", "group_rand_coef_data",
                                   "gp_coords", "gp_rand_coef_data",
                                   "ind_effect_group_rand_coef",
                                   "drop_intercept_group_rand_effect",
                                   "cluster_ids", "coefs", "X", "nb_groups", "aux_pars", 
                                   "weights", "offset", "additional_likelihood_data")
      for (feature in MAYBE_CONVERT_TO_VECTOR) {
        if (!is.null(model_list[[feature]])) {
          if (is.vector(model_list[[feature]])) {
            model_list[[feature]] <- as.vector(model_list[[feature]])
          }
          if (is.matrix(model_list[[feature]])) {
            if (dim(model_list[[feature]])[2] == 1) {
              model_list[[feature]] <- as.vector(model_list[[feature]])
            }
          }
        }
      }
      return(model_list)
    },
    
    save = function(filename) {
      if (!(is.character(filename) && length(filename) == 1L)) {
        stop("save.GPModel: filename should be a string")
      }
      if (isTRUE(private$free_raw_data)) {
        stop("save.GPModel: cannot save when free_raw_data=TRUE has been set")
      }
      # Use RJSONIO R package since jsonlite and rjson omit the last digit of a double
      save_data_json <- RJSONIO::toJSON(self$model_to_list(include_response_data=TRUE), digits=17)
      write(save_data_json, file=filename)
      return(invisible(self))
    },
    
    summary = function(std_err = TRUE) {
      # First, perform all calculations (some of which, e.g. standard deviation calculations,
      # can trigger warning messages) before printing anything, so that warnings are
      # not interleaved with the output below
      cov_pars <- self$get_cov_pars(std_err = std_err)
      has_covariates <- private$has_covariates
      # standard errors of the regression coefficients cannot be calculated for all likelihoods (e.g., not for
      #   'asymmetric_laplace'). 'get_coef' then returns only the estimates
      std_err_coef <- std_err && self$can_calculate_standard_errors_coef()
      if (has_covariates) {
        coefs <- self$get_coef(std_err = std_err_coef)
        if (std_err_coef) {
          z_values <- coefs[1,] / coefs[2,]
          p_values <- 2 * exp(pnorm(-abs(z_values), log.p = TRUE))
        }
      }
      num_aux_pars <- self$get_num_aux_pars()
      if (num_aux_pars > 0) {
        aux_pars <- self$get_aux_pars(std_err = std_err)
      }
      model_fitted <- private$model_fitted
      if (model_fitted) {
        ll <- -self$get_current_neg_log_likelihood()
        npar <- private$num_cov_pars
        if (has_covariates) npar <- npar + private$num_coef
        if (private$iid_model) npar <- npar - 1 # do not count variance component
        aic <- 2*npar - 2*ll
        bic <- npar*log(self$get_num_data()) - 2*ll
      }
      # 0 = converged, 1 = the maximal number of iterations has been reached, 2 = no convergence since the
      #   line search of an lbfgs optimizer has not been successful and it could not be verified that nothing
      #   more can be gained (i.e., restarts have either not been done or they still improved the log-likelihood
      #   when the last one was done). Note: the number of iterations cannot be used for determining this since
      #   it is the sum over all restarts if 'max_num_restarts_lbfgs' > 0
      convergence_status <- 0L
      if (!private$model_has_been_loaded_from_saved_file && model_fitted) {
        convergence_status <- private$get_convergence_status()
      }

      # Now print everything
      cat("=====================================================\n")
      cat("Model summary:\n")
      cat(paste0("Nb. observations: ", self$get_num_data(),"\n"))
      if (!private$iid_model && (private$num_group_re + private$num_group_rand_coef) > 0) {
        outstr <- "Nb. groups: "
        for (i in 1:private$num_group_re) {
          if (i > 1) {
            outstr <- paste0(outstr,", ")
          }
          outstr <- paste0(outstr,private$nb_groups[i]," (",
                           private$re_comp_names[i],")")
        }
        outstr <- paste0(outstr,"\n")
        cat(outstr)
      }
      if (model_fitted) {
        print(round(c("Log-lik"=ll, "AIC"=aic, "BIC"=bic),digits=2))
        cat("-----------------------------------------------------\n")
      }
      if(!private$iid_model) {
        cat("Covariance parameters (random effects):\n")
        if (is.matrix(cov_pars)) {
          print(round(t(cov_pars),4))
        } else {
          cov_pars <- t(t(cov_pars))
          colnames(cov_pars) <- "Param."
          print(round(cov_pars,4))
        }
      } else if (private$iid_model & self$get_likelihood_name() == "gaussian") {
        if (is.matrix(cov_pars)) {
          cov_pars_print <- t(cov_pars)
        }
        if (!is.matrix(cov_pars)) {
          cov_pars_print <- t(t(cov_pars))
          colnames(cov_pars_print) <- "Param."
        }
        cov_pars_print <- cov_pars_print[1, , drop = FALSE]
        rownames(cov_pars_print) <- "Error_var"
        print(round(cov_pars_print,4))
      }
      if (has_covariates) {
        cat("-----------------------------------------------------\n")
        cat("Linear regression coefficients (fixed effects):\n")
        if (std_err_coef) {
          coefs_summary <- cbind(t(coefs),"z value"=z_values,"P(>|z|)"=p_values)
          print(round(coefs_summary,4))
        } else {
          coefs <- t(t(coefs))
          colnames(coefs) <- "Param."
          print(round(coefs,4))
        }
      }
      if (num_aux_pars > 0) {
        cat("-----------------------------------------------------\n")
        cat("Additional parameters:\n")
        if (is.matrix(aux_pars)) {
          print(round(t(aux_pars),4))
        } else {
          aux_pars <- t(t(aux_pars))
          colnames(aux_pars) <- "Param."
          print(round(aux_pars,4))
        }
      }
      if (convergence_status == 1L) {
        cat("-----------------------------------------------------\n")
        cat("Note: no convergence after the maximal number of iterations\n")
      } else if (convergence_status == 2L) {
        cat("-----------------------------------------------------\n")
        if (is.null(private$params$max_num_restarts_lbfgs) || private$params$max_num_restarts_lbfgs <= 0) {
          cat("Note: the line search of the optimizer has not been successful. The parameters can be a\n")
          cat("      (local) optimum, but the optimizer can also have stopped prematurely. Set\n")
          cat("      'max_num_restarts_lbfgs' to a value larger than 0 to check this\n")
        } else {# restarts have been done and they still improved the objective function
          cat("Note: no convergence, the restarts of the optimizer still improved the log-likelihood\n")
          cat("      when the maximal number of restarts was reached. Consider increasing\n")
          cat("      'max_num_restarts_lbfgs'\n")
        }
      }
      cat("=====================================================\n")
    }
    
  ), # end public
  
  private = list(
    # Convergence status of the last parameter estimation: 0 = converged, 1 = the maximal number of
    #   iterations has been reached, 2 = no convergence since the line search of an lbfgs optimizer has
    #   not been successful and it could not be verified that nothing more can be gained (i.e., restarts
    #   have either not been done or they still improved the log-likelihood when the last one was done)
    get_convergence_status = function() {
      convergence_status <- integer(1)
      .Call(
        GPB_GetConvergenceStatus_R
        , private$handle
        , convergence_status
      )
      return(convergence_status)
    },
    handle = NULL,
    likelihood_additional_param = -999, # default is set in C++
    num_data = NULL,
    num_group_re = 0L,
    num_group_rand_coef = 0L,
    num_cov_pars = 0L,
    num_gp = 0L,
    dim_coords = 2L,
    num_gp_rand_coef = 0L,
    has_covariates = FALSE,
    has_offset = FALSE,
    num_covariates = 0,
    num_covariates_original = 0,
    num_coef = 0,
    group_data = NULL,
    nb_groups = NULL,
    group_rand_coef_data = NULL,
    ind_effect_group_rand_coef = NULL,
    drop_intercept_group_rand_effect = NULL,
    gp_coords = NULL,
    gp_coords_pred = NULL,
    gp_rand_coef_data = NULL,
    cov_function = "matern",
    is_ar1_multifidelity = FALSE,
    fidelity_specific_mean = FALSE,
    cov_fct_shape = 1.5,
    cov_fct_order = 1L,
    gp_approx = "none",
    matrix_inversion_method = "default",
    has_weights = FALSE,
    weights = NULL,
    additional_likelihood_data = NULL,
    likelihood_learning_rate = 1.,
    num_parallel_threads = -1L,
    GPU_use = FALSE,
    cov_fct_taper_range = 1.,
    cov_fct_taper_shape = 1.,
    num_neighbors = -1L, # default is set in C++
    vecchia_ordering = "random",
    vecchia_pred_type = NULL,
    num_neighbors_pred = -1,
    cg_delta_conv_pred = -1,
    cg_convergence_criterion_pred = NULL, # default: inherit the rule used for the parameter estimation
    cg_rel_tol_pred = -1,
    cg_abs_tol_pred = -1,
    nsim_var_pred = -1,
    rank_pred_approx_matrix_lanczos = -1,
    num_ind_points = -1L, # default is set in C++
    cover_tree_radius = 1.,
    ind_points_selection = "kmeans++",
    seed = 0L,
    cluster_ids = NULL,
    cluster_ids_map_to_int = NULL,
    # Labels given as 'cluster_ids_pred' to 'set_prediction_data', encoded anew when the conditioning data is replaced
    cluster_ids_pred = NULL,
    free_raw_data = FALSE,
    cov_par_names = NULL,
    re_comp_names = NULL,
    coef_names = NULL,
    num_data_pred = NULL,
    model_has_been_loaded_from_saved_file = FALSE,
    used_in_gpboost_algorithm = FALSE,
    y_loaded_from_file = NULL,
    cov_pars_loaded_from_file = NULL,
    X_loaded_from_file = NULL,
    model_fitted = FALSE,
    # TRUE if the data has been replaced with 'set_conditioning_data' since the parameters have been estimated
    conditioning_data_has_been_set = FALSE,
    current_neg_log_likelihood_loaded_from_file = NULL,

    # Group labels (column-major) as one string per label, the format for C++
    group_data_to_c_str = function(group_data) {
      group_data <- as.vector(group_data)
      group_data_unique <- unique(group_data)
      group_data_unique_c_str <- lapply(group_data_unique, gpb.c_str)
      return(unlist(group_data_unique_c_str[match(group_data, group_data_unique)]))
    },

    num_groups = function(group_data) {
      return(apply(group_data, 2, function(x) length(unique(x))))
    },

    # Cluster IDs as integers for C++. Labels that are not integers are mapped to 1, 2, ..., and the map is
    #   returned for converting the cluster IDs of predictions
    convert_cluster_ids = function(cluster_ids, num_data) {
      if (!is.vector(cluster_ids)) {
        stop("GPModel: Can only use ", sQuote("vector"), " as ", sQuote("cluster_ids"))
      }
      if (length(cluster_ids) != num_data) {
        stop("GPModel: Length of ", sQuote("cluster_ids"), " does not match number of data points")
      }
      map_to_int <- NULL
      if (storage.mode(cluster_ids) != "integer") {
        create_map <- TRUE
        if (storage.mode(cluster_ids) == "double") {
          if (all(cluster_ids == floor(cluster_ids))) {
            create_map <- FALSE
            cluster_ids <- as.integer(cluster_ids)
          }
        }
        if (create_map) {
          map_to_int <- structure(1:length(unique(cluster_ids)), names = c(unique(cluster_ids)))
          cluster_ids <- map_to_int[cluster_ids]
        }
      }
      return(list(cluster_ids = as.vector(cluster_ids), map_to_int = map_to_int))
    },

    # Covariance parameters with which a model that has been loaded from a file makes predictions. A booster sets them
    #   to those of the iteration whose trees are used
    loaded_cov_pars = function() {
      # Older versions could save the standard errors in a second row
      if (is.matrix(private$cov_pars_loaded_from_file)) {
        return(private$cov_pars_loaded_from_file[1, ])
      }
      return(private$cov_pars_loaded_from_file)
    },

    # Cluster IDs of predictions as integers for C++, encoded with the map of the cluster IDs of the data returned by
    #   'convert_cluster_ids'. Labels that are not in the map are mapped to integers that the data does not use
    convert_cluster_ids_pred = function(cluster_ids_pred, map_to_int, num_data_pred, context) {
      if (!is.vector(cluster_ids_pred)) {
        stop(context, ": Can only use ", sQuote("vector"), " as ", sQuote("cluster_ids_pred"))
      }
      if (is.null(map_to_int)) {
        if (storage.mode(cluster_ids_pred) != "integer") {
          if (storage.mode(cluster_ids_pred) == "double" && all(cluster_ids_pred == floor(cluster_ids_pred))) {
            cluster_ids_pred <- as.integer(cluster_ids_pred)
          } else {
            stop(context, ": cluster_ids_pred needs to be of type int as the data provided in cluster_ids when initializing the model was also int (or cluster_ids was not provided)")
          }
        }
      } else {
        cluster_ids_pred_unique <- unique(cluster_ids_pred)
        cluster_ids_pred_map_to_int <- structure(1:length(cluster_ids_pred_unique), names = c(cluster_ids_pred_unique))
        for (key in names(cluster_ids_pred_map_to_int)) {
          if (key %in% names(map_to_int)) {
            cluster_ids_pred_map_to_int[key] <- map_to_int[key]
          } else {
            cluster_ids_pred_map_to_int[key] <- cluster_ids_pred_map_to_int[key] + length(map_to_int)
          }
        }
        cluster_ids_pred <- cluster_ids_pred_map_to_int[cluster_ids_pred]
      }
      if (length(cluster_ids_pred) != num_data_pred) {
        stop(context, ": Length of ", sQuote("cluster_ids_pred"), " does not match number of predicted data points")
      }
      return(as.vector(cluster_ids_pred))
    },

    convert_weights = function(weights, num_data) {
      if (!is.vector(weights)) {
        stop("GPModel: Can only use ", sQuote("vector"), " as ", sQuote("weights"))
      }
      if (length(weights) != num_data) {
        stop("GPModel: Length of ", sQuote("weights"), " does not match number of data points")
      }
      if (storage.mode(weights) != "double") {
        storage.mode(weights) <- "double"
      }
      return(weights)
    },

    # Additional likelihood data as a matrix with one row per data point
    convert_additional_likelihood_data = function(additional_likelihood_data, num_data) {
      if (is.data.frame(additional_likelihood_data)) {
        additional_likelihood_data <- as.matrix(additional_likelihood_data)
      }
      # a list is also a vector in R, but it cannot be converted to a numeric matrix
      if (is.list(additional_likelihood_data)) {
        stop("GPModel: Can only use ", sQuote("vector"), " or ", sQuote("matrix"), " as ", sQuote("additional_likelihood_data"),
             ", but a ", sQuote("list"), " was provided")
      }
      if (!is.numeric(additional_likelihood_data) && !is.logical(additional_likelihood_data)) {
        stop("GPModel: ", sQuote("additional_likelihood_data"), " must be numeric")
      }
      if (is.vector(additional_likelihood_data)) {
        additional_likelihood_data <- matrix(additional_likelihood_data, ncol = 1)
      }
      if (!is.matrix(additional_likelihood_data)) {
        stop("GPModel: Can only use ", sQuote("vector"), " or ", sQuote("matrix"), " as ", sQuote("additional_likelihood_data"))
      }
      if (dim(additional_likelihood_data)[1] != num_data) {
        stop("GPModel: Number of rows of ", sQuote("additional_likelihood_data"), " does not match number of data points")
      }
      if (storage.mode(additional_likelihood_data) != "double") {
        storage.mode(additional_likelihood_data) <- "double"
      }
      return(additional_likelihood_data)
    },

    # Numeric data matrix of 'set_conditioning_data' with 'num_data' rows and 'num_cols' columns
    conditioning_data_matrix = function(data, name, num_data, num_cols) {
      if (is.null(data)) {
        stop("set_conditioning_data: ", sQuote(name), " is missing")
      }
      if (is.data.frame(data) || is.numeric(data)) {
        data <- as.matrix(data)
      }
      if (!is.matrix(data)) {
        stop("set_conditioning_data: Can only use ", sQuote("matrix"), " as ", sQuote(name))
      }
      if (dim(data)[1] != num_data) {
        stop("set_conditioning_data: Number of rows of ", sQuote(name), " does not match the length of ", sQuote("y"))
      }
      if (dim(data)[2] != num_cols) {
        stop("set_conditioning_data: Number of columns of ", sQuote(name), " is not correct")
      }
      if (storage.mode(data) != "double") {
        storage.mode(data) <- "double"
      }
      return(data)
    },

    # Replace the data on which predictions are conditioned, see 'set_conditioning_data'. Also used by a
    #   'gpb.Booster' with this model
    replace_conditioning_data = function(y, group_data, group_rand_coef_data, gp_coords, gp_rand_coef_data,
                                         cluster_ids, X, offset, weights, additional_likelihood_data) {
      if (gpb.is.null.handle(private$handle)) {
        stop("set_conditioning_data: Gaussian process model has not been initialized")
      }
      if (!(is.vector(y) || (is.matrix(y) && dim(y)[2] == 1))) {
        stop("set_conditioning_data: Can only use ", sQuote("vector"), " as ", sQuote("y"))
      }
      y <- as.vector(y)
      if (storage.mode(y) != "double") {
        storage.mode(y) <- "double"
      }
      num_data <- length(y)
      if (private$iid_model) {
        group_data <- rep(-999, num_data)
      }
      group_data_c_str <- NULL
      if (private$num_group_re > 0) {
        if (is.null(group_data)) {
          stop("set_conditioning_data: ", sQuote("group_data"), " is missing")
        }
        group_data <- as.matrix(group_data)
        if (dim(group_data)[1] != num_data) {
          stop("set_conditioning_data: Number of rows of ", sQuote("group_data"), " does not match the length of ", sQuote("y"))
        }
        if (dim(group_data)[2] != private$num_group_re) {
          stop("set_conditioning_data: Number of grouped random effects in ", sQuote("group_data"), " is not correct")
        }
        group_data_c_str <- private$group_data_to_c_str(group_data)
      }
      group_rand_coef_data_c <- NULL
      if (private$num_group_rand_coef > 0) {
        group_rand_coef_data <- private$conditioning_data_matrix(group_rand_coef_data, "group_rand_coef_data",
                                                                 num_data, private$num_group_rand_coef)
        group_rand_coef_data_c <- as.vector(group_rand_coef_data)
      }
      gp_coords_c <- NULL
      if (private$num_gp > 0) {
        gp_coords <- private$conditioning_data_matrix(gp_coords, "gp_coords", num_data, private$dim_coords)
        gp_coords_c <- as.vector(gp_coords)
      }
      gp_rand_coef_data_c <- NULL
      if (private$num_gp_rand_coef > 0) {
        gp_rand_coef_data <- private$conditioning_data_matrix(gp_rand_coef_data, "gp_rand_coef_data",
                                                              num_data, private$num_gp_rand_coef)
        gp_rand_coef_data_c <- as.vector(gp_rand_coef_data)
      }
      X_c <- NULL
      if (private$has_covariates) {
        X <- private$conditioning_data_matrix(X, "X", num_data, private$num_covariates_original)
        if (private$fidelity_specific_mean) {
          X <- private$expand_fidelity_specific_covariates(X, gp_coords[, private$dim_coords], "set_conditioning_data")
        }
        X_c <- as.vector(X)
      } else if (!is.null(X)) {
        stop("set_conditioning_data: Covariate data provided in ", sQuote("X"), " but model has no linear predictor")
      }
      cluster_ids_int <- list(cluster_ids = NULL, map_to_int = NULL)
      if (!is.null(cluster_ids)) {
        cluster_ids_int <- private$convert_cluster_ids(cluster_ids, num_data)
      }
      # The map of the labels of the cluster IDs to integers can change, and the cluster IDs of the data for predictions
      #   are thus encoded anew
      cluster_ids_pred_int <- NULL
      if (!is.null(private$cluster_ids_pred)) {
        cluster_ids_pred_int <- private$convert_cluster_ids_pred(
          private$cluster_ids_pred, cluster_ids_int$map_to_int, length(private$cluster_ids_pred), "set_conditioning_data")
      }
      if (!is.null(offset)) {
        self$check_format_offset_data(offset, num_data = num_data)
        offset <- as.vector(offset)
        if (storage.mode(offset) != "double") {
          storage.mode(offset) <- "double"
        }
      }
      if (!is.null(weights)) {
        weights <- private$convert_weights(weights, num_data)
      }
      num_additional_likelihood_data <- 0L
      if (!is.null(additional_likelihood_data)) {
        additional_likelihood_data <- private$convert_additional_likelihood_data(additional_likelihood_data, num_data)
        num_additional_likelihood_data <- as.integer(dim(additional_likelihood_data)[2])
      }
      .Call(
        GPB_SetConditioningData_R
        , private$handle
        , num_data
        , cluster_ids_int$cluster_ids
        , group_data_c_str
        , group_rand_coef_data_c
        , gp_coords_c
        , gp_rand_coef_data_c
        , weights
        , num_additional_likelihood_data
        , additional_likelihood_data
        , y
        , X_c
        , offset
      )
      if (!is.null(cluster_ids_pred_int)) {
        # Only the cluster IDs are replaced: NULL and -1 leave the other data and the settings unchanged
        .Call(
          GPB_SetPredictionData_R
          , private$handle
          , length(cluster_ids_pred_int)
          , cluster_ids_pred_int
          , NULL, NULL, NULL, NULL, NULL, NULL
          , -1L, -1, -1L, -1L, NULL, -1, -1
        )
      }
      private$num_data <- num_data
      private$cluster_ids_map_to_int <- cluster_ids_int$map_to_int
      if (private$num_group_re > 0) {
        private$nb_groups <- private$num_groups(group_data)
      }
      if (!isTRUE(private$free_raw_data)) {
        private$group_data <- group_data
        private$group_rand_coef_data <- group_rand_coef_data
        private$gp_coords <- gp_coords
        private$gp_rand_coef_data <- gp_rand_coef_data
        private$cluster_ids <- cluster_ids
        private$weights <- weights
        private$additional_likelihood_data <- additional_likelihood_data
      }
      private$has_offset <- !is.null(offset)
      if (private$model_has_been_loaded_from_saved_file) {
        private$y_loaded_from_file <- y
      }
      # Statistics of the estimation such as the log-likelihood refer to the data used for estimating the parameters
      private$model_fitted <- FALSE
      private$conditioning_data_has_been_set <- TRUE
      return(invisible(NULL))
    },

    expand_fidelity_specific_covariates = function(X, fidelity, context) {
      fidelity <- as.vector(fidelity)
      if (length(fidelity) != nrow(X)) {
        stop(context, ": Number of fidelity indicators does not match the number of rows in covariate data")
      }
      if (any(!is.finite(fidelity)) || any(!(fidelity %in% c(0, 1)))) {
        stop(context, ": The last column of GP coordinates (the fidelity indicator) must contain only 0 and 1")
      }
      cov_names <- colnames(X)
      if (is.null(cov_names)) {
        cov_names <- paste0("Covariate_", seq_len(ncol(X)))
      }
      X_expanded <- cbind(X * (1 - fidelity), X * fidelity)
      colnames(X_expanded) <- c(paste0(cov_names, "_low"), paste0(cov_names, "_high"))
      X_expanded
    },
        params = list(maxit = -999L, # default value is set in C++
          delta_rel_conv = -999., # default value is set in C++
          init_coef = NULL,
          lr_coef = -999., # default value is set in C++
          lr_cov = -999., # default value is set in C++
          use_nesterov_acc = TRUE,
          acc_rate_coef = -999., # default value is set in C++
          acc_rate_cov = -999., # default value is set in C++
          nesterov_schedule_version = -999L, # default value is set in C++
          momentum_offset = -999L, # default value is set in C++
          trace = FALSE,
          convergence_criterion = "default", # default value is set in C++
          cg_max_num_it = -999L, # default value is set in C++
          cg_max_num_it_tridiag = -999L, # default value is set in C++
          cg_delta_conv = -999., # default value is set in C++
          cg_convergence_criterion = "absolute",
          cg_rel_tol = -999.,
          cg_abs_tol = -999.,
          cg_multi_rhs_convergence = "average",
          num_rand_vec_trace = -999L, # default value is set in C++
          reuse_rand_vec_trace = TRUE,
          seed_rand_vec_trace = 1L,
          fitc_piv_chol_preconditioner_rank = -999L, # default value is set in C++
          estimate_aux_pars = TRUE,
          init_coef_aux_pars_from_iid_model = TRUE,
          estimate_cov_par_index = -1L,
          m_lbfgs = -999L, # default value is set in C++
          max_num_restarts_lbfgs = -999L, # default value is set in C++
          cold_restart_lbfgs = TRUE,
          reset_modes_line_search_lbfgs = FALSE,
          delta_conv_mode_finding = -999 # default value is set in C++
    ),
    num_sets_re = 1,
    num_sets_fe = 1,
    # Suffixes of the coefficient names of the additional fixed-effects-only predictors (blocks 2, 3, ...),
    # in the order of the location parameter blocks. Length = num_sets_fe - 1
    extra_fe_block_suffixes = character(0),
    iid_model = FALSE,

    # Append the coefficient names of the additional fixed-effects-only predictors to the base names
    append_extra_fe_block_suffixes = function(base_names) {
      for (block_suffix in private$extra_fe_block_suffixes) {
        base_names <- c(base_names, paste0(base_names[1:private$num_covariates], block_suffix))
      }
      return(base_names)
    },

    # Finalize will free up the handles
    finalize = function() {
      .Call(
        GPB_REModelFree_R
        , private$handle
      )
      private$handle <- NULL
      return(invisible(NULL))
    },
    
    determine_num_cov_pars = function(likelihood) {
      if (startsWith(private$cov_function, "ar1_mf_")) {
        base_cov_function <- substring(private$cov_function, nchar("ar1_mf_") + 1L)
        dim_spatial <- private$dim_coords - 1L
        if (base_cov_function %in% c("space_time_gneiting", "space_time_gneiting_powered_exponential")) {
          num_par_base <- 7L
        } else if (base_cov_function == "matern_space_time" | base_cov_function == "exponential_space_time" |
                   base_cov_function == "matern_estimate_shape") {
          num_par_base <- 3L
        } else if (base_cov_function == "matern_ard" | base_cov_function == "gaussian_ard" |
                   base_cov_function == "exponential_ard" | base_cov_function == "hurst_ard") {
          num_par_base <- 1L + dim_spatial
        } else if (base_cov_function == "matern_ard_estimate_shape") {
          num_par_base <- 2L + dim_spatial
        } else if (base_cov_function == "matern_space_time_estimate_shape") {
          num_par_base <- 4L
        } else if (base_cov_function == "linear") {
          num_par_base <- 1L
        } else {
          num_par_base <- 2L
        }
        num_par_per_GP <- 2L * num_par_base + 1L
      } else if (private$cov_function %in% c("space_time_gneiting", "space_time_gneiting_powered_exponential")) {
        num_par_per_GP <- 7L
      } else if (private$cov_function == "matern_space_time" | private$cov_function == "exponential_space_time" | 
                 private$cov_function == "matern_estimate_shape") {
        num_par_per_GP <- 3L
      } else if (private$cov_function == "matern_ard" | private$cov_function == "gaussian_ard" | 
                 private$cov_function == "exponential_ard" | private$cov_function == "hurst_ard") {
        num_par_per_GP <- 1L + private$dim_coords
      } else if (private$cov_function == "matern_ard_estimate_shape") {
        num_par_per_GP <- 2L + private$dim_coords
      } else if (private$cov_function == "matern_space_time_estimate_shape") {
        num_par_per_GP <- 4L
      } else if (private$cov_function == "wendland" | private$cov_function == "linear" | 
                 private$cov_function == "linear_no_woodbury") {
        num_par_per_GP <- 1L
      } else {
        num_par_per_GP <- 2L
      }
      private$num_cov_pars <- private$num_group_re + private$num_group_rand_coef + 
        num_par_per_GP * (private$num_gp + private$num_gp_rand_coef)
      if (!is.null(private$drop_intercept_group_rand_effect)) {
        private$num_cov_pars <- private$num_cov_pars - sum(private$drop_intercept_group_rand_effect)
      }
      if (likelihood == "gaussian" & private$gp_approx != "vecchia_latent"){
        private$num_cov_pars <- private$num_cov_pars + 1L
      }
      if (private$num_sets_re > 1) {
        private$num_cov_pars <- private$num_cov_pars * private$num_sets_re
      }
      storage.mode(private$num_cov_pars) <- "integer"
    },
    
    update_params = function(params) {
      if (!is.null(params[["piv_chol_rank"]])) {
        stop("GPModel: The argument 'piv_chol_rank' is discontinued. Use the argument 'fitc_piv_chol_preconditioner_rank' instead ")
      }
      if (!is.null(params[["std_dev"]])) {
        stop("GPModel: The argument 'std_dev' is discontinued. Standard errors are calculated directly in the 'summary()' and 'get_cov_pars()' & 'get_coef()' functions. See the 'std_err' argument of these functions ")
      }
      ## Check format of parameters
      numeric_params <- c("lr_cov", "acc_rate_cov", "delta_rel_conv",
                          "lr_coef", "acc_rate_coef", "cg_delta_conv", "cg_rel_tol", "cg_abs_tol",
                          "delta_conv_mode_finding")
      integer_params <- c("maxit", "nesterov_schedule_version",
                          "momentum_offset", "cg_max_num_it", "cg_max_num_it_tridiag",
                          "num_rand_vec_trace", "seed_rand_vec_trace",
                          "fitc_piv_chol_preconditioner_rank", "estimate_cov_par_index", 
                          "m_lbfgs", "max_num_restarts_lbfgs")
      character_params <- c("optimizer_cov", "convergence_criterion",
                            "optimizer_coef", "cg_preconditioner_type",
                            "cg_convergence_criterion", "cg_multi_rhs_convergence")
      allowed_values_params <- list(cg_convergence_criterion = c("absolute", "relative"),
                                    cg_multi_rhs_convergence = c("average", "max", "per_rhs"))
      logical_params <- c("use_nesterov_acc", "trace",  
                          "reuse_rand_vec_trace", "estimate_aux_pars", "init_coef_aux_pars_from_iid_model",
                          "cold_restart_lbfgs", "reset_modes_line_search_lbfgs")
      if (!is.null(params[["init_cov_pars"]])) {
        if (is.vector(params[["init_cov_pars"]])) {
          if (storage.mode(params[["init_cov_pars"]]) != "double") {
            storage.mode(params[["init_cov_pars"]]) <- "double"
          }
          params[["init_cov_pars"]] <- as.vector(params[["init_cov_pars"]])
        } else {
          stop("GPModel: Can only use ", sQuote("vector"), " as ", sQuote("params$init_cov_pars"))
        }
        if (length(params[["init_cov_pars"]]) != private$num_cov_pars) {
          stop("GPModel: Number of parameters in ", sQuote("params$init_cov_pars"), 
               " is not correct")
        }
      }
      if (!is.null(params[["init_coef"]])) {
        if (is.vector(params[["init_coef"]])) {
          if (storage.mode(params[["init_coef"]]) != "double") {
            storage.mode(params[["init_coef"]]) <- "double"
          }
          params[["init_coef"]] <- as.vector(params[["init_coef"]])
          if (is.null(private$num_covariates) | private$num_covariates==0) {
            # 'init_coef' contains one coefficient per covariate and per fixed effects predictor
            num_coef <- as.integer(length(params[["init_coef"]]))
            if (num_coef %% private$num_sets_fe != 0) {
              stop("GPModel: Number of parameters in ", sQuote("init_coef"),
                   " is not a multiple of the number of fixed effects predictors (", private$num_sets_fe, ")")
            }
            private$num_covariates <- as.integer(num_coef / private$num_sets_fe)
            private$num_coef <- num_coef
          }
        } else {
          stop("GPModel: Can only use ", sQuote("vector"), " as ", sQuote("init_coef"))
        }
        if (length(params[["init_coef"]]) != private$num_coef) {
          stop("GPModel: Number of parameters in ", sQuote("init_coef"), 
               " does not correspond to numbers of covariates in ", sQuote("X"))
        }
      }
      if (!is.null(params[["init_aux_pars"]])) {
        if (is.vector(params[["init_aux_pars"]])) {
          if (storage.mode(params[["init_aux_pars"]]) != "double") {
            storage.mode(params[["init_aux_pars"]]) <- "double"
          }
          params[["init_aux_pars"]] <- as.vector(params[["init_aux_pars"]])
        } else {
          stop("GPModel: Can only use ", sQuote("vector"), " as ", sQuote("params$init_aux_pars"))
        }
        if (length(params[["init_aux_pars"]]) != self$get_num_aux_pars()) {
          stop("GPModel: Number of parameters in ", sQuote("params$init_aux_pars"), 
               " is not correct")
        }
      }
      ## Update private$params
      for (param in names(params)) {
        if (param == "estimate_cov_par_index") {
          if (params[["estimate_cov_par_index"]][[1]] >= 0 & 
              length(params[["estimate_cov_par_index"]]) != private$num_cov_pars) {
            stop(paste0("GPModel: params['estimate_cov_par_index'] is no equal to the number of covariance parameters (", private$num_cov_pars,")"))
          }
        }
        if (param %in% numeric_params & !is.null(params[[param]])) {
          params[[param]] <- as.numeric(params[[param]])
        }
        if (param %in% integer_params & !is.null(params[[param]])) {
          params[[param]] <- as.integer(params[[param]])
        }
        if (param %in% character_params & !is.null(params[[param]])) {
          if (!is.character(params[[param]])) {
            stop("GPModel: Can only use ", sQuote("character"), " as ", param)
          }
          if (param %in% names(allowed_values_params) &&
              !(params[[param]] %in% allowed_values_params[[param]])) {
            stop("GPModel: ", sQuote(param), " must be one of ",
                 paste0(sQuote(allowed_values_params[[param]]), collapse = ", "),
                 ", found ", sQuote(params[[param]]))
          }
        }
        if (param %in% logical_params & !is.null(params[[param]])) {
          if (!is.logical(params[[param]])) {
            stop("GPModel: Can only use ", sQuote("logical"), " as ", param)
          }
        }
        if (param %in% names(private$params)) {
          if (is.null(params[[param]])) {
            private$params[param] <- list(NULL)
          }else{
            private$params[[param]] <- params[[param]]
          }
        }
        else if (!(param %in% c("optimizer_cov", "optimizer_coef", "cg_preconditioner_type", 
                                "init_cov_pars", "init_aux_pars"))){
          stop(paste0("GPModel: Unknown parameter: ", param))
        }
      }
    },
    
    update_cov_par_names = function(likelihood) {
      if (!is.character(likelihood)) {
        stop("set_likelihood: Can only use ", sQuote("character"), " as ", sQuote("likelihood"))
      }
      private$determine_num_cov_pars(likelihood)
      if (likelihood != "gaussian" && "Error_var" %in% private$cov_par_names){
        private$cov_par_names <- private$cov_par_names["Error_var" != private$cov_par_names]
      }
      if (likelihood == "gaussian" & private$gp_approx != "vecchia_latent" && !("Error_var" %in% private$cov_par_names)){
        private$cov_par_names <- c("Error_var",private$cov_par_names)
      }
    },
    
    # Get handle
    get_handle = function() {
      if (gpb.is.null.handle(private$handle)) {
        stop("GPModel: model has not been initialized")
      }
      private$handle
    }
  )# end private
)

#' Create a \code{GPModel} object
#'
#' Create a \code{GPModel} which contains a Gaussian process and / or mixed effects model with grouped random effects
#'
#' @inheritParams GPModel_shared_params 
#' @param num_neighbors_pred an \code{integer} specifying the number of neighbors for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#' @param vecchia_pred_type A \code{string} specifying the type of Vecchia approximation used for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#'
#' @return A \code{GPModel} containing ontains a Gaussian process and / or mixed effects model with grouped random effects
#'
#' @examples
#' # See https://github.com/fabsig/GPBoost/tree/master/R-package for more examples
#' 
#' data(GPBoost_data, package = "gpboost")
#' 
#' #--------------------Grouped random effects model: single-level random effect----------------
#' gp_model <- GPModel(group_data = group_data[,1], likelihood="gaussian")
#' 
#' #--------------------Gaussian process model----------------
#' gp_model <- GPModel(gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                     likelihood="gaussian")
#'
#' #--------------------Combine Gaussian process with grouped random effects----------------
#' gp_model <- GPModel(group_data = group_data,
#'                     gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                     likelihood="gaussian")
#' @author Fabio Sigrist
#' @export
GPModel <- function(likelihood = "gaussian",
                    group_data = NULL,
                    group_rand_coef_data = NULL,
                    ind_effect_group_rand_coef = NULL,
                    drop_intercept_group_rand_effect = NULL,
                    gp_coords = NULL,
                    gp_rand_coef_data = NULL,
                    cov_function = "matern",
                    cov_fct_shape = 1.5,
                    gp_approx = "none",
                    num_parallel_threads = NULL,
                    GPU_use = FALSE,
                    matrix_inversion_method = "default",
                    weights = NULL,
                    additional_likelihood_data = NULL,
                    likelihood_learning_rate = 1.,
                    cov_fct_taper_range = 1.,
                    cov_fct_taper_shape = 1.,
                    num_neighbors = NULL,
                    vecchia_ordering = "random",
                    ind_points_selection = "kmeans++",
                    num_ind_points = NULL,
                    cover_tree_radius = 1.,
                    seed = 0L,
                    cluster_ids = NULL,
                    likelihood_additional_param = NULL,
                    fidelity_specific_mean = TRUE,
                    cov_fct_order = 1L,
                    num_data = NULL,
                    free_raw_data = FALSE,
                    vecchia_approx = NULL,
                    vecchia_pred_type = NULL,
                    num_neighbors_pred = NULL) {
  
  # Create new GPModel
  invisible(gpb.GPModel$new(likelihood = likelihood
                            , group_data = group_data
                            , group_rand_coef_data = group_rand_coef_data
                            , ind_effect_group_rand_coef = ind_effect_group_rand_coef
                            , drop_intercept_group_rand_effect = drop_intercept_group_rand_effect
                            , gp_coords = gp_coords
                            , gp_rand_coef_data = gp_rand_coef_data
                            , cov_function = cov_function
                            , fidelity_specific_mean = fidelity_specific_mean
                            , cov_fct_shape = cov_fct_shape
                            , cov_fct_order = cov_fct_order
                            , gp_approx = gp_approx
                            , num_parallel_threads = num_parallel_threads
                            , GPU_use = GPU_use
                            , matrix_inversion_method = matrix_inversion_method
                            , weights = weights
                            , additional_likelihood_data = additional_likelihood_data
                            , likelihood_learning_rate = likelihood_learning_rate
                            , cov_fct_taper_range = cov_fct_taper_range
                            , cov_fct_taper_shape = cov_fct_taper_shape
                            , num_neighbors = num_neighbors
                            , vecchia_ordering = vecchia_ordering
                            , ind_points_selection = ind_points_selection
                            , num_ind_points = num_ind_points
                            , cover_tree_radius = cover_tree_radius
                            , seed = seed
                            , cluster_ids = cluster_ids
                            , num_data = num_data
                            , free_raw_data = free_raw_data
                            , vecchia_approx = vecchia_approx
                            , vecchia_pred_type = vecchia_pred_type
                            , num_neighbors_pred = num_neighbors_pred
                            , likelihood_additional_param = likelihood_additional_param))
  
}

#' Generic 'fit' method for a \code{GPModel}
#'
#' Generic 'fit' method for a \code{GPModel}
#' 
#' @param gp_model a \code{GPModel}
#' @inheritParams GPModel_shared_params
#' 
#' @author Fabio Sigrist
#' @export 
fit <- function(gp_model, y, X, params, offset = NULL, fixed_effects = NULL) UseMethod("fit")

#' Fits a \code{GPModel}
#'
#' Estimates the parameters of a \code{GPModel} by maximizing the marginal likelihood
#'
#' @param gp_model a \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @return A fitted \code{GPModel}
#'
#' @examples
#' # See https://github.com/fabsig/GPBoost/tree/master/R-package for more examples
#' 
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#' 
#' #--------------------Grouped random effects model: single-level random effect----------------
#' gp_model <- GPModel(group_data = group_data[,1], likelihood="gaussian")
#' fit(gp_model, y = y, X = X1)
#' summary(gp_model)
#' # Make predictions
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_var = TRUE)
#' pred$mu # Predicted mean
#' pred$var # Predicted variances
#' # Also predict covariance matrix
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_cov_mat = TRUE)
#' pred$mu # Predicted mean
#' pred$cov # Predicted covariance
#'  
#' #--------------------Gaussian process model----------------
#' gp_model <- GPModel(gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                     likelihood="gaussian")
#' fit(gp_model, y = y, X = X1)
#' summary(gp_model)
#' # Make predictions
#' pred <- predict(gp_model, gp_coords_pred = coords_test, 
#'                 X_pred = X_test1, predict_cov_mat = TRUE)
#' pred$mu # Predicted (posterior) mean of GP
#' pred$cov # Predicted (posterior) covariance matrix of GP
#' }
#' 
#' @method fit GPModel 
#' @rdname fit.GPModel
#' @author Fabio Sigrist
#' @export
fit.GPModel <- function(gp_model,
                        y,
                        X = NULL,
                        params = list(),
                        offset = NULL,
                        fixed_effects = NULL) {
  
  # Fit model
  invisible(gp_model$fit(y = y,
                         X = X,
                         params = params,
                         offset = offset,
                         fixed_effects = fixed_effects))
  
}

#' Fits a \code{GPModel}
#'
#' Estimates the parameters of a \code{GPModel} by maximizing the marginal likelihood
#'
#' @inheritParams GPModel_shared_params 
#' @param num_neighbors_pred an \code{integer} specifying the number of neighbors for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#' @param vecchia_pred_type A \code{string} specifying the type of Vecchia approximation used for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#'
#' @return A fitted \code{GPModel}
#'
#' @examples
#' # See https://github.com/fabsig/GPBoost/tree/master/R-package for more examples
#' 
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#' 
#' #--------------------Grouped random effects model: single-level random effect----------------
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1,
#'                        likelihood="gaussian")
#' summary(gp_model)
#' # Make predictions
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_var = TRUE)
#' pred$mu # Predicted mean
#' pred$var # Predicted variances
#' # Also predict covariance matrix
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_cov_mat = TRUE)
#' pred$mu # Predicted mean
#' pred$cov # Predicted covariance
#'
#' #--------------------Two crossed random effects and a random slope----------------
#' gp_model <- fitGPModel(group_data = group_data, likelihood="gaussian",
#'                        group_rand_coef_data = X[,2],
#'                        ind_effect_group_rand_coef = 1,
#'                        y = y, X = X1)
#' summary(gp_model)
#'
#' #--------------------Gaussian process model----------------
#' gp_model <- fitGPModel(gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                        likelihood="gaussian", y = y, X = X1)
#' summary(gp_model)
#' # Make predictions
#' pred <- predict(gp_model, gp_coords_pred = coords_test, 
#'                 X_pred = X_test1, predict_cov_mat = TRUE)
#' pred$mu # Predicted (posterior) mean of GP
#' pred$cov # Predicted (posterior) covariance matrix of GP
#'
#' #--------------------Gaussian process model with Vecchia approximation----------------
#' gp_model <- fitGPModel(gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                        gp_approx = "vecchia", num_neighbors = 20,
#'                        likelihood="gaussian", y = y)
#' summary(gp_model)
#'
#' #--------------------Gaussian process model with random coefficients----------------
#' gp_model <- fitGPModel(gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                        gp_rand_coef_data = X[,2], y=y,
#'                        likelihood = "gaussian")
#' summary(gp_model)
#'
#' #--------------------Combine Gaussian process with grouped random effects----------------
#' gp_model <- fitGPModel(group_data = group_data,
#'                        gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                        likelihood = "gaussian", y = y, X = X1)
#' summary(gp_model)
#'
#' #--------------------Continuous-time RW2 prior for a time series----------------
#' # The prior is anchored at time t = 0, i.e., b(0) = b'(0) = 0
#' time <- seq(0, 1, length.out = 100)
#' y_time <- sin(2 * pi * time) + rnorm(100, sd = 0.2)
#' X_time <- cbind(Intercept = 1, trend = time) # unpenalized intercept and linear trend
#' # The covariance parameters are (error variance, GP variance, H), and H = 1.5 is not estimated
#' gp_model <- fitGPModel(gp_coords = time, cov_function = "hurst", cov_fct_order = 2,
#'                        likelihood = "gaussian", y = y_time, X = X_time,
#'                        params = list(init_cov_pars = c(0.1, 1, 1.5),
#'                                      estimate_cov_par_index = c(1, 1, 0)))
#' summary(gp_model)
#' # Continuous-time RW1 prior: cov_fct_order = 1, H fixed to 0.5, and only an intercept
#' }
#'
#' @rdname fitGPModel
#' @author Fabio Sigrist
#' @export fitGPModel
fitGPModel <- function(likelihood = "gaussian",
                       group_data = NULL,
                       group_rand_coef_data = NULL,
                       ind_effect_group_rand_coef = NULL,
                       drop_intercept_group_rand_effect = NULL,
                       gp_coords = NULL,
                       gp_rand_coef_data = NULL,
                       cov_function = "matern",
                       cov_fct_shape = 1.5,
                       gp_approx = "none",
                       num_parallel_threads = NULL,
                       GPU_use = FALSE,
                       matrix_inversion_method = "default",
                       weights = NULL,
                       additional_likelihood_data = NULL,
                       likelihood_learning_rate = 1.,
                       cov_fct_taper_range = 1.,
                       cov_fct_taper_shape = 1.,
                       num_neighbors = NULL,
                       vecchia_ordering = "random",
                       ind_points_selection = "kmeans++",
                       num_ind_points = NULL,
                       cover_tree_radius = 1.,
                       seed = 0L,
                       cluster_ids = NULL,
                       fidelity_specific_mean = TRUE,
                       cov_fct_order = 1L,
                       free_raw_data = FALSE,
                       y,
                       X = NULL,
                       params = list(),
                       vecchia_approx = NULL,
                       vecchia_pred_type = NULL,
                       num_neighbors_pred = NULL,
                       offset = NULL,
                       fixed_effects = NULL,
                       likelihood_additional_param = NULL) {
  #Create model
  gpmodel <- gpb.GPModel$new(likelihood = likelihood
                             , group_data = group_data
                             , group_rand_coef_data = group_rand_coef_data
                             , ind_effect_group_rand_coef = ind_effect_group_rand_coef
                             , drop_intercept_group_rand_effect = drop_intercept_group_rand_effect
                             , gp_coords = gp_coords
                             , gp_rand_coef_data = gp_rand_coef_data
                             , cov_function = cov_function
                             , fidelity_specific_mean = fidelity_specific_mean
                             , cov_fct_shape = cov_fct_shape
                             , cov_fct_order = cov_fct_order
                             , gp_approx = gp_approx
                             , num_parallel_threads = num_parallel_threads
                             , GPU_use = GPU_use
                             , matrix_inversion_method = matrix_inversion_method
                             , weights = weights
                             , additional_likelihood_data = additional_likelihood_data
                             , likelihood_learning_rate = likelihood_learning_rate
                             , cov_fct_taper_range = cov_fct_taper_range
                             , cov_fct_taper_shape = cov_fct_taper_shape
                             , num_neighbors = num_neighbors
                             , vecchia_ordering = vecchia_ordering
                             , ind_points_selection = ind_points_selection
                             , num_ind_points = num_ind_points
                             , cover_tree_radius = cover_tree_radius
                             , seed = seed
                             , cluster_ids = cluster_ids
                             , num_data = length(y)
                             , free_raw_data = free_raw_data
                             , vecchia_approx = vecchia_approx
                             , vecchia_pred_type = vecchia_pred_type
                             , num_neighbors_pred = num_neighbors_pred
                             , likelihood_additional_param = likelihood_additional_param)
  # Fit model
  gpmodel$fit(y = y,
              X = X,
              params = params,
              offset = offset,
              fixed_effects = fixed_effects)
  return(gpmodel)
  
}

#' Summary for a \code{GPModel}
#'
#' Summary for a \code{GPModel}
#'
#' @param object a \code{GPModel}
#' @param ... (not used, ignore this, simply here that there is no CRAN warning)
#' @inheritParams GPModel_shared_params
#'
#' @return Summary of a (fitted) \code{GPModel}
#'
#' @examples
#' # See https://github.com/fabsig/GPBoost/tree/master/R-package for more examples
#' 
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#' 
#' #--------------------Grouped random effects model: single-level random effect----------------
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1,
#'                        likelihood="gaussian")
#' summary(gp_model)
#'
#'
#' \donttest{
#' #--------------------Gaussian process model----------------
#' gp_model <- fitGPModel(gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                        likelihood="gaussian", y = y, X = X1)
#' summary(gp_model)
#' }
#' 
#' @method summary GPModel 
#' @rdname summary.GPModel
#' @author Fabio Sigrist
#' @export
summary.GPModel <- function(object, std_err = TRUE, ...){
  object$summary(std_err = std_err)
  return(invisible(object))
}

#' Make predictions for a \code{GPModel}
#'
#' Make predictions for a \code{GPModel}
#'
#' @param object a \code{GPModel}
#' @param y Observed data (can be NULL, e.g. when the model has been estimated 
#' already and the same data is used for making predictions)
#' @param cov_pars A \code{vector} containing covariance parameters which are used if the 
#' \code{GPModel} has not been trained or if predictions should be made for other 
#' parameters than the trained ones
#' @param use_saved_data A \code{boolean}. If TRUE, predictions are done using 
#' a priory set data via the function '$set_prediction_data' (this option is not used by users directly)
#' @param predict_response A \code{boolean}. If TRUE, the response variable (label) 
#' is predicted, otherwise the latent random effects
#' @param offset_pred A \code{numeric} \code{vector} with 
#' additional fixed effects contributions that are added to the linear predictor for the prediction points (= offset). 
#' The length of this vector needs to equal the number of prediction points times the number of fixed-effect sets.
#' @param fixed_effects_pred This is discontinued. Use the renamed equivalent argument \code{offset_pred} instead
#' @param ... (not used, ignore this, simply here that there is no CRAN warning)
#' @inheritParams GPModel_shared_params 
#' @param num_neighbors_pred an \code{integer} specifying the number of neighbors for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#' @param vecchia_pred_type A \code{string} specifying the type of Vecchia approximation used for making predictions.
#' This is discontinued here. Use the function 'set_prediction_data' to specify this
#'
#' @return Predictions from a \code{GPModel}. A list with the following entries is returned:
#' \itemize{
#' \item{ "mu": predictive (=posterior) mean. For (generalized) linear mixed
#' effects models, i.e., models with a linear regression term, this consists of the sum of
#' fixed effects and random effects predictions. This is NA if 'sample_prior=TRUE' }
#' \item{ "cov": predictive (=posterior) covariance matrix.
#' This is NA if 'predict_cov_mat=FALSE'  }
#' \item{ "var": predictive (=posterior) variances.
#' This is NA if 'predict_var=FALSE'  }
#' \item{ "posterior_samples": a matrix with samples from the posterior in its columns.
#' This is NA if 'sample_posterior=FALSE'  }
#' \item{ "prior_samples": a matrix with samples from the prior at the training data locations in its columns.
#' This is NA if 'sample_prior=FALSE'  }
#' \item{ "mu_scale", "var_scale" (and analogously with the suffixes "_zero", "_shape", and "_dispersion"): only for likelihoods
#' with several parameters that are modeled with a predictor, e.g., the log-error variance for "gaussian_heteroscedastic".
#' The suffixes are those of the names of the corresponding regression coefficients. If 'predict_response=FALSE',
#' these are the predictive means and variances of the latent predictors of these additional parameters,
#' and "mu", "cov", "var", and "posterior_samples" refer to the first parameter (e.g., the mean). Otherwise, they are NA.
#' "var_scale" etc. are NA if 'predict_var=FALSE'. The variances are zero for parameters with fixed effects only
#' (all of these likelihoods except "gaussian_heteroscedastic_fixed_and_random"), as "var" also does not include
#' the uncertainty in the fixed effects }
#' }
#'
#' @examples
#' # See https://github.com/fabsig/GPBoost/tree/master/R-package for more examples
#' 
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#' 
#' #--------------------Grouped random effects model: single-level random effect----------------
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1,
#'                        likelihood="gaussian")
#' summary(gp_model)
#' # Make predictions
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_var = TRUE)
#' pred$mu # Predicted mean
#' pred$var # Predicted variances
#' # Also predict covariance matrix
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_cov_mat = TRUE)
#' pred$mu # Predicted mean
#' pred$cov # Predicted covariance
#'
#'
#' #--------------------Gaussian process model----------------
#' gp_model <- fitGPModel(gp_coords = coords, cov_function = "matern", cov_fct_shape = 1.5,
#'                        likelihood="gaussian", y = y, X = X1)
#' summary(gp_model)
#' # Make predictions
#' pred <- predict(gp_model, gp_coords_pred = coords_test, 
#'                 X_pred = X_test1, predict_cov_mat = TRUE)
#' pred$mu # Predicted (posterior) mean of GP
#' pred$cov # Predicted (posterior) covariance matrix of GP
#' }
#' 
#' @rdname predict.GPModel
#' @author Fabio Sigrist
#' @export
predict.GPModel <- function(object,
                            predict_response = TRUE,
                            predict_var = FALSE,
                            predict_cov_mat = FALSE,
                            sample_posterior = FALSE,
                            sample_prior = FALSE,
                            num_post_samples = 100,
                            num_prior_samples = 100,
                            y = NULL,
                            cov_pars = NULL,
                            group_data_pred = NULL,
                            group_rand_coef_data_pred = NULL,
                            gp_coords_pred = NULL,
                            gp_rand_coef_data_pred = NULL,
                            cluster_ids_pred = NULL,
                            X_pred = NULL,
                            use_saved_data = FALSE,
                            offset = NULL,
                            offset_pred = NULL, 
                            fixed_effects = NULL,
                            fixed_effects_pred = NULL, 
                            vecchia_pred_type = NULL,
                            num_neighbors_pred = NULL,...){
  return(object$predict( y = y
                         , group_data_pred = group_data_pred
                         , group_rand_coef_data_pred = group_rand_coef_data_pred
                         , gp_coords_pred = gp_coords_pred
                         , gp_rand_coef_data_pred = gp_rand_coef_data_pred
                         , cluster_ids_pred = cluster_ids_pred
                         , predict_cov_mat = predict_cov_mat
                         , predict_var = predict_var
                         , sample_posterior = sample_posterior
                         , sample_prior = sample_prior
                         , num_post_samples = num_post_samples
                         , num_prior_samples = num_prior_samples
                         , cov_pars = cov_pars
                         , X_pred = X_pred
                         , use_saved_data = use_saved_data
                         , predict_response = predict_response
                         , offset = offset
                         , offset_pred = offset_pred
                         , fixed_effects = fixed_effects
                         , fixed_effects_pred = fixed_effects_pred
                         , vecchia_pred_type = vecchia_pred_type
                         , num_neighbors_pred = num_neighbors_pred
                         , ... ))
}

#' @name saveGPModel
#' @title Save a \code{GPModel}
#' @description Save a \code{GPModel}
#' @param gp_model a \code{GPModel}
#' @param filename filename for saving
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#' 
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_var = TRUE)
#' # Save model to file
#' filename <- tempfile(fileext = ".json")
#' saveGPModel(gp_model,filename = filename)
#' # Load from file and make predictions again
#' gp_model_loaded <- loadGPModel(filename = filename)
#' pred_loaded <- predict(gp_model_loaded, group_data_pred = group_data_test[,1], 
#'                        X_pred = X_test1, predict_var = TRUE)
#' # Check equality
#' pred$mu - pred_loaded$mu
#' pred$var - pred_loaded$var
#' }
#' @rdname saveGPModel
#' @importFrom RJSONIO toJSON
#' @author Fabio Sigrist
#' @export
#' 
saveGPModel <- function(gp_model, filename) {
  
  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("saveGPModel: gp_model needs to be a ", sQuote("GPModel"))
  }
  
  if (!(is.character(filename) && length(filename) == 1L)) {
    stop("saveGPModel: filename should be a string")
  }
  
  # Save GPModel
  return(invisible(gp_model$save(filename = filename)))
  
}

#' @name loadGPModel
#' @title Load a \code{GPModel} from a file
#' @description Load a \code{GPModel} from a file
#' @param filename filename for loading
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#' 
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' pred <- predict(gp_model, group_data_pred = group_data_test[,1], 
#'                 X_pred = X_test1, predict_var = TRUE)
#' # Save model to file
#' filename <- tempfile(fileext = ".json")
#' saveGPModel(gp_model,filename = filename)
#' # Load from file and make predictions again
#' gp_model_loaded <- loadGPModel(filename = filename)
#' pred_loaded <- predict(gp_model_loaded, group_data_pred = group_data_test[,1], 
#'                        X_pred = X_test1, predict_var = TRUE)
#' # Check equality
#' pred$mu - pred_loaded$mu
#' pred$var - pred_loaded$var
#' }
#' @rdname loadGPModel
#' @importFrom RJSONIO fromJSON
#' @author Fabio Sigrist
#' @export
loadGPModel <- function(filename){
  
  if (!(is.character(filename) && length(filename) == 1L)) {
    stop("loadGPModel: filename should be a string")
  }
  if (!file.exists(filename)) {
    stop(sprintf("loadGPModel: file '%s' passed to filename does not exist", filename))
  }
  
  return(invisible(gpb.GPModel$new(modelfile = filename)))
  
}

#' Set parameters for estimation of the covariance parameters
#' 
#' Set parameters for optimization of the covariance parameters of a \code{GPModel}
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' gp_model <- GPModel(group_data = group_data, likelihood="gaussian")
#' set_optim_params(gp_model, params=list(optimizer_cov="nelder_mead"))
#' }
#' 
#' @author Fabio Sigrist
#' @export 
#' 
set_optim_params <- function(gp_model,
                             params = list()) UseMethod("set_optim_params")

#' Set parameters for estimation of the covariance parameters
#' 
#' Set parameters for optimization of the covariance parameters of a \code{GPModel}
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' gp_model <- GPModel(group_data = group_data, likelihood="gaussian")
#' set_optim_params(gp_model, params=list(optimizer_cov="nelder_mead"))
#' }
#' @method set_optim_params GPModel
#' @rdname set_optim_params.GPModel
#' @author Fabio Sigrist
#' @export 
#' 
set_optim_params.GPModel <- function(gp_model
                                     , params = list()) {
  
  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("set_optim_params.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }
  
  invisible(gp_model$set_optim_params(params = params))
}

#' Set prediction data for a \code{GPModel}
#' 
#' Set the data required for making predictions with a \code{GPModel} 
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' set.seed(1)
#' train_ind <- sample.int(length(y),size=250)
#' gp_model <- GPModel(group_data = group_data[train_ind,1], likelihood="gaussian")
#' set_prediction_data(gp_model, group_data_pred = group_data[-train_ind,1])
#' }
#' 
#' @author Fabio Sigrist
#' @export 
#' 
set_prediction_data <- function(gp_model,
                                vecchia_pred_type = NULL,
                                num_neighbors_pred = NULL,
                                cg_delta_conv_pred = NULL,
                                cg_convergence_criterion_pred = NULL,
                                cg_rel_tol_pred = NULL,
                                cg_abs_tol_pred = NULL,
                                nsim_var_pred = NULL,
                                rank_pred_approx_matrix_lanczos = NULL,
                                group_data_pred = NULL,
                                group_rand_coef_data_pred = NULL,
                                gp_coords_pred = NULL,
                                gp_rand_coef_data_pred = NULL,
                                cluster_ids_pred = NULL,
                                X_pred = NULL) UseMethod("set_prediction_data")

#' Set prediction data for a \code{GPModel}
#' 
#' Set the data required for making predictions with a \code{GPModel} 
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' set.seed(1)
#' train_ind <- sample.int(length(y),size=250)
#' gp_model <- GPModel(group_data = group_data[train_ind,1], likelihood="gaussian")
#' set_prediction_data(gp_model, group_data_pred = group_data[-train_ind,1])
#' }
#' @method set_prediction_data GPModel
#' @rdname set_prediction_data.GPModel
#' @author Fabio Sigrist
#' @export 
#' 
set_prediction_data.GPModel <- function(gp_model
                                        , vecchia_pred_type = NULL
                                        , num_neighbors_pred = NULL
                                        , cg_delta_conv_pred = NULL
                                        , cg_convergence_criterion_pred = NULL
                                        , cg_rel_tol_pred = NULL
                                        , cg_abs_tol_pred = NULL
                                        , nsim_var_pred = NULL
                                        , rank_pred_approx_matrix_lanczos = NULL
                                        , group_data_pred = NULL
                                        , group_rand_coef_data_pred = NULL
                                        , gp_coords_pred = NULL
                                        , gp_rand_coef_data_pred = NULL
                                        , cluster_ids_pred = NULL
                                        , X_pred = NULL) {
  
  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("set_prediction_data.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }
  
  invisible(gp_model$set_prediction_data(vecchia_pred_type = vecchia_pred_type
                                         , num_neighbors_pred = num_neighbors_pred
                                         , cg_delta_conv_pred = cg_delta_conv_pred
                                         , cg_convergence_criterion_pred = cg_convergence_criterion_pred
                                         , cg_rel_tol_pred = cg_rel_tol_pred
                                         , cg_abs_tol_pred = cg_abs_tol_pred
                                         , nsim_var_pred = nsim_var_pred
                                         , rank_pred_approx_matrix_lanczos = rank_pred_approx_matrix_lanczos
                                         , group_data_pred = group_data_pred
                                         , group_rand_coef_data_pred = group_rand_coef_data_pred
                                         , gp_coords_pred = gp_coords_pred
                                         , gp_rand_coef_data_pred = gp_rand_coef_data_pred
                                         , cluster_ids_pred = cluster_ids_pred
                                         , X_pred = X_pred))
}

#' Evaluate the negative log-likelihood
#' 
#' Evaluate the negative log-likelihood. If there is a linear fixed effects
#' predictor term, this needs to be calculated "manually" prior to calling this 
#' function (see example below)
#' 
#' 
#' @param gp_model A \code{GPModel}
#' @param cov_pars A \code{vector} with \code{numeric} elements. 
#' Covariance parameters of Gaussian process and  random effects
#' @param aux_pars A \code{vector} with \code{numeric} elements. 
#' Additional parameters for non-Gaussian likelihoods (e.g., shape parameter of a gamma or negative_binomial likelihood).
#' They are the current values of the model afterwards (e.g., for predictions), but not initial values for a later estimation
#' @inheritParams GPModel_shared_params
#' @param fixed_effects A \code{numeric} \code{vector} with fixed effects, e.g., containing a linear predictor. 
#' The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' gp_model <- GPModel(group_data = group_data, likelihood="gaussian")
#' X1 <- cbind(rep(1,dim(X)[1]), X)
#' coef <- c(0.1, 0.1, 0.1)
#' fixed_effects <- as.numeric(X1 %*% coef)
#' neg_log_likelihood(gp_model, y = y, cov_pars = c(0.1,1,1), 
#'                    fixed_effects = fixed_effects)
#' }
#' @author Fabio Sigrist
#' @export 
#' 
neg_log_likelihood <- function(gp_model
                               , cov_pars
                               , y
                               , fixed_effects = NULL
                               , aux_pars = NULL) UseMethod("neg_log_likelihood")

#' Evaluate the negative log-likelihood
#' 
#' Evaluate the negative log-likelihood. If there is a linear fixed effects
#' predictor term, this needs to be calculated "manually" prior to calling this 
#' function (see example below)
#' 
#' @param gp_model A \code{GPModel}
#' @param cov_pars A \code{vector} with \code{numeric} elements. 
#' Covariance parameters of Gaussian process and  random effects
#' @param aux_pars A \code{vector} with \code{numeric} elements. 
#' Additional parameters for non-Gaussian likelihoods (e.g., shape parameter of a gamma or negative_binomial likelihood).
#' They are the current values of the model afterwards (e.g., for predictions), but not initial values for a later estimation
#' @inheritParams GPModel_shared_params
#' @param fixed_effects A \code{numeric} \code{vector} with fixed effects, e.g., containing a linear predictor. 
#' The length of this vector needs to equal the number of training data points times the number of fixed-effect sets.
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' gp_model <- GPModel(group_data = group_data, likelihood="gaussian")
#' X1 <- cbind(rep(1,dim(X)[1]), X)
#' coef <- c(0.1, 0.1, 0.1)
#' fixed_effects <- as.numeric(X1 %*% coef)
#' neg_log_likelihood(gp_model, y = y, cov_pars = c(0.1,1,1), 
#'                    fixed_effects = fixed_effects)
#' }
#' @method neg_log_likelihood GPModel 
#' @rdname neg_log_likelihood.GPModel
#' @author Fabio Sigrist
#' @export 
#' 
neg_log_likelihood.GPModel <- function(gp_model
                                       , cov_pars
                                       , y
                                       , fixed_effects = NULL
                                       , aux_pars = NULL) {
  
  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("neg_log_likelihood.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }
  
  gp_model$neg_log_likelihood(cov_pars = cov_pars, 
                              y = y, 
                              fixed_effects = fixed_effects,
                              aux_pars = aux_pars)
}

#' Predict ("estimate") training data random effects for a \code{GPModel}
#' 
#' Predict ("estimate") training data random effects for a \code{GPModel}
#' 
#' @param gp_model A \code{GPModel} or a \code{gpb.Booster} with a \code{GPModel}
#' @inheritParams GPModel_shared_params
#' @param ... Additional arguments passed to methods.
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#'
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' all_training_data_random_effects <- predict_training_data_random_effects(gp_model)
#' first_occurences <- match(unique(group_data[,1]), group_data[,1])
#' unique_training_data_random_effects <- all_training_data_random_effects[first_occurences]
#' head(unique_training_data_random_effects)
#' }
#' @author Fabio Sigrist
#' @export
#'
predict_training_data_random_effects <- function(gp_model,
                                                 predict_var = FALSE,
                                                 ...) UseMethod("predict_training_data_random_effects")

#' Predict ("estimate") training data random effects for a \code{GPModel}
#'
#' Predict ("estimate") training data random effects for a \code{GPModel}
#'
#' @param gp_model A \code{GPModel} or a \code{gpb.Booster} with a \code{GPModel}
#' @inheritParams GPModel_shared_params
#' @param ... Additional arguments passed to methods.
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Add intercept column
#' X1 <- cbind(rep(1,dim(X)[1]),X)
#' X_test1 <- cbind(rep(1,dim(X_test)[1]),X_test)
#'
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' all_training_data_random_effects <- predict_training_data_random_effects(gp_model)
#' first_occurences <- match(unique(group_data[,1]), group_data[,1])
#' unique_training_data_random_effects <- all_training_data_random_effects[first_occurences]
#' head(unique_training_data_random_effects)
#' }
#' @method predict_training_data_random_effects GPModel
#' @rdname predict_training_data_random_effects.GPModel
#' @author Fabio Sigrist
#' @export 
#' 
predict_training_data_random_effects.GPModel <- function(gp_model,
                                                         predict_var = FALSE,
                                                         offset = NULL,
                                                         ...) {
  
  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("predict_training_data_random_effects.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }
  
  return(gp_model$predict_training_data_random_effects(predict_var = predict_var,
                                                       offset = offset))
}

#' @method predict_training_data_random_effects gpb.Booster
#' @rdname predict_training_data_random_effects.GPModel
#' @export
#'
predict_training_data_random_effects.gpb.Booster <- function(gp_model,
                                                             predict_var = FALSE,
                                                             ...) {

  if (!gpb.check.r6.class(gp_model, "gpb.Booster")) {
    stop("predict_training_data_random_effects.gpb.Booster: gp_model needs to be a ", sQuote("gpb.Booster"))
  }

  return(gp_model$predict_training_data_random_effects(predict_var = predict_var,
                                                       ...))
}

#' Set the data on which predictions are conditioned
#'
#' Replace the data on which the predictive distribution of the random effects and Gaussian processes
#' is conditioned without re-estimating any parameter: the covariance parameters, the linear regression
#' coefficients, the auxiliary parameters of the likelihood, and, for a \code{gpb.Booster}, the tree ensemble
#' keep their values. This can be used, e.g., for one-step-ahead predictions with a model whose parameters
#' have been estimated once.
#'
#' All data on which predictions are conditioned is replaced. For an expanding window, all observations up to
#' the current time point are thus given, and for a rolling window, the observations in the window. The random
#' effects are set up for the new data as when a model is created, e.g., the neighbors of a Vecchia
#' approximation and the inducing points are determined anew. The settings of \code{set_optim_params} and
#' \code{set_prediction_data} are kept, including data for predictions set with \code{set_prediction_data}.
#' Predictions are thus calculated as for a new model that is created with the new data and the same arguments
#' and to which the estimated parameters are given.
#'
#' Afterwards, standard errors and statistics of the estimation such as the log-likelihood are not available
#' anymore, since they refer to the data used for estimating the parameters, and a \code{gpb.Booster} cannot be
#' trained or evaluated anymore. For a \code{GPModel} that is used in a \code{gpb.Booster}, the conditioning data
#' has to be set through the \code{gpb.Booster}.
#'
#' @param gp_model A \code{GPModel} or a \code{gpb.Booster} with a \code{GPModel}
#' @param ... Additional arguments passed to methods.
#'
#' @return The \code{GPModel} or \code{gpb.Booster} with the new conditioning data (invisibly)
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' # Estimate the parameters with the first 400 observations
#' gp_model <- fitGPModel(gp_coords = coords[1:400, ], cov_function = "exponential",
#'                        likelihood = "gaussian", y = y[1:400])
#' # Condition the predictions on all 500 observations without re-estimating the parameters
#' set_conditioning_data(gp_model, y = y, gp_coords = coords)
#' pred <- predict(gp_model, gp_coords_pred = coords_test, predict_var = TRUE)
#' }
#' @author Fabio Sigrist
#' @export
#'
set_conditioning_data <- function(gp_model, ...) UseMethod("set_conditioning_data")

#' @param y A \code{vector} with the response variable data on which predictions are conditioned
#' @param group_data A \code{vector} or \code{matrix} whose columns are the grouping variables for grouped
#' random effects of the new data (same format as for \code{GPModel})
#' @param group_rand_coef_data A \code{vector} or \code{matrix} with covariate data for grouped random coefficients
#' @param gp_coords A \code{matrix} with coordinates (= inputs / features) for the Gaussian process
#' @param gp_rand_coef_data A \code{vector} or \code{matrix} with covariate data for Gaussian process random coefficients
#' @param cluster_ids A \code{vector} with elements indicating independent realizations of random effects / Gaussian processes
#' @param X A \code{matrix} with covariate data for the linear predictor (required if and only if the model has one)
#' @param offset A \code{numeric} \code{vector} with additional fixed effects (required if the parameters have been
#' estimated with an offset). Its length is the number of data points times the number of fixed-effect sets
#' @param weights A \code{vector} with sample weights (required if and only if the model has weights)
#' @param additional_likelihood_data A \code{vector} or \code{matrix} with additional likelihood data
#' (required if and only if the model has been created with it)
#' @method set_conditioning_data GPModel
#' @rdname set_conditioning_data
#' @export
#'
set_conditioning_data.GPModel <- function(gp_model,
                                          y,
                                          group_data = NULL,
                                          group_rand_coef_data = NULL,
                                          gp_coords = NULL,
                                          gp_rand_coef_data = NULL,
                                          cluster_ids = NULL,
                                          X = NULL,
                                          offset = NULL,
                                          weights = NULL,
                                          additional_likelihood_data = NULL,
                                          ...) {

  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("set_conditioning_data.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }

  invisible(gp_model$set_conditioning_data(y = y,
                                           group_data = group_data,
                                           group_rand_coef_data = group_rand_coef_data,
                                           gp_coords = gp_coords,
                                           gp_rand_coef_data = gp_rand_coef_data,
                                           cluster_ids = cluster_ids,
                                           X = X,
                                           offset = offset,
                                           weights = weights,
                                           additional_likelihood_data = additional_likelihood_data))
}

#' @param data A \code{matrix} with the features of the tree ensemble for the data on which predictions are conditioned
#' @param label A \code{vector} with the response variable data on which predictions are conditioned
#' @method set_conditioning_data gpb.Booster
#' @rdname set_conditioning_data
#' @export
#'
set_conditioning_data.gpb.Booster <- function(gp_model,
                                              data,
                                              label,
                                              group_data = NULL,
                                              group_rand_coef_data = NULL,
                                              gp_coords = NULL,
                                              gp_rand_coef_data = NULL,
                                              cluster_ids = NULL,
                                              offset = NULL,
                                              weights = NULL,
                                              additional_likelihood_data = NULL,
                                              ...) {

  if (!gpb.check.r6.class(gp_model, "gpb.Booster")) {
    stop("set_conditioning_data.gpb.Booster: gp_model needs to be a ", sQuote("gpb.Booster"))
  }

  invisible(gp_model$set_conditioning_data(data = data,
                                           label = label,
                                           group_data = group_data,
                                           group_rand_coef_data = group_rand_coef_data,
                                           gp_coords = gp_coords,
                                           gp_rand_coef_data = gp_rand_coef_data,
                                           cluster_ids = cluster_ids,
                                           offset = offset,
                                           weights = weights,
                                           additional_likelihood_data = additional_likelihood_data))
}

#' Get (estimated) covariance parameters
#' 
#' Get (estimated) covariance parameters and standard error (if std_err=TRUE)
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' X1 <- cbind(rep(1,dim(X)[1]),X) # Add intercept column
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' get_cov_pars(gp_model)
#' }
#' 
#' @author Fabio Sigrist
#' @export 
#' 
get_cov_pars <- function(gp_model, std_err = FALSE) UseMethod("get_cov_pars")

#' Get (estimated) covariance parameters
#' 
#' Get (estimated) covariance parameters and standard errors (if std_err=TRUE)
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' X1 <- cbind(rep(1,dim(X)[1]),X) # Add intercept column
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' get_cov_pars(gp_model)
#' }
#' @method get_cov_pars GPModel 
#' @rdname get_cov_pars.GPModel
#' @author Fabio Sigrist
#' @export 
#' 
get_cov_pars.GPModel <- function(gp_model, std_err = FALSE) {
  
  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("get_cov_pars.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }
  
  gp_model$get_cov_pars(std_err)
}

#' Get (estimated) linear regression coefficients
#' 
#' Get (estimated) linear regression coefficients and standard errors (if std_err=TRUE)
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' X1 <- cbind(rep(1,dim(X)[1]),X) # Add intercept column
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' get_coef(gp_model)
#' }
#' 
#' @author Fabio Sigrist
#' @export 
#' 
get_coef <- function(gp_model, std_err = FALSE) UseMethod("get_coef")

#' Get (estimated) linear regression coefficients
#' 
#' Get (estimated) linear regression coefficients and standard errors (if std_err=TRUE)
#' 
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' X1 <- cbind(rep(1,dim(X)[1]),X) # Add intercept column
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y, X = X1, likelihood="gaussian")
#' get_coef(gp_model)
#' }
#' @method get_coef GPModel 
#' @rdname get_coef.GPModel
#' @author Fabio Sigrist
#' @export 
#' 
get_coef.GPModel <- function(gp_model, std_err = FALSE) {
  
  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("get_coef.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }
  
  gp_model$get_coef(std_err)
}

#' Get (estimated) auxiliary (additional) parameters of the likelihood
#'
#' Get (estimated) auxiliary (additional) parameters of the likelihood such as the shape parameter of a gamma or
#' a negative binomial distribution. Some likelihoods (e.g., bernoulli_logit or poisson) have no auxiliary parameters
#'
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' X1 <- cbind(rep(1,dim(X)[1]),X) # Add intercept column
#' y_pos <- exp(y)
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y_pos, X = X1, likelihood="gamma")
#' get_aux_pars(gp_model)
#' }
#'
#' @author Fabio Sigrist
#' @export
#'
get_aux_pars <- function(gp_model, std_err = FALSE) UseMethod("get_aux_pars")

#' Get (estimated) auxiliary (additional) parameters of the likelihood
#'
#' Get (estimated) auxiliary (additional) parameters of the likelihood such as the shape parameter of a gamma or
#' a negative binomial distribution. Some likelihoods (e.g., bernoulli_logit or poisson) have no auxiliary parameters
#'
#' @param gp_model A \code{GPModel}
#' @inheritParams GPModel_shared_params
#'
#' @return A \code{GPModel}
#'
#' @examples
#' \donttest{
#' data(GPBoost_data, package = "gpboost")
#' X1 <- cbind(rep(1,dim(X)[1]),X) # Add intercept column
#' y_pos <- exp(y)
#' gp_model <- fitGPModel(group_data = group_data[,1], y = y_pos, X = X1, likelihood="gamma")
#' get_aux_pars(gp_model)
#' }
#' @method get_aux_pars GPModel
#' @rdname get_aux_pars.GPModel
#' @author Fabio Sigrist
#' @export
#'
get_aux_pars.GPModel <- function(gp_model, std_err = FALSE) {

  if (!gpb.check.r6.class(gp_model, "GPModel")) {
    stop("get_aux_pars.GPModel: gp_model needs to be a ", sQuote("GPModel"))
  }

  gp_model$get_aux_pars(std_err)
}

#' Auxiliary function to create categorical variables for nested grouped random effects
#' 
#' Auxiliary function to create categorical variables for nested grouped random effects 
#' 
#' @param outer_var A \code{vector} containing the outer categorical grouping variable
#' within which the \code{inner_var is} nested in. Can be of type integer, double, or character.
#' @param inner_var A \code{vector} containing the inner nested categorical grouping variable
#'
#' @return A \code{vector} containing a categorical variable such that inner_var is nested in outer_var
#'
#' @examples
#' \donttest{
#' # Fit a model with Time as categorical fixed effects variables and Diet and Chick
#' #   as random effects, where Chick is nested in Diet using lme4
#' chick_nested_diet <- get_nested_categories(ChickWeight$Diet, ChickWeight$Chick)
#' fixed_effects_matrix <- model.matrix(weight ~ as.factor(Time), data = ChickWeight)
#' mod_gpb <- fitGPModel(X = fixed_effects_matrix, 
#'                       group_data = cbind(diet=ChickWeight$Diet, chick_nested_diet), 
#'                       y = ChickWeight$weight)
#' summary(mod_gpb)
#' # This does (almost) the same thing as the following code using lme4:
#' # mod_lme4 <-  lmer(weight ~ as.factor(Time) + (1 | Diet/Chick), data = ChickWeight, REML = FALSE)
#' # summary(mod_lme4)
#' }
#' @rdname get_nested_categories
#' @author Fabio Sigrist
#' @export 
#' 
get_nested_categories <- function(outer_var, inner_var) {
  nested_var <- rep(NA, length(outer_var))
  nb_groups <- 0
  for(i in unique(outer_var)) {# loop over outer variable
    aux_var <- as.numeric(inner_var[outer_var == i])
    nested_var[outer_var == i] <- match(aux_var, unique(aux_var)) + nb_groups
    nb_groups <- nb_groups + length(unique(aux_var))
  }
  return(nested_var)
}
