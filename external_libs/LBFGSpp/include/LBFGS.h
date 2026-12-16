// Copyright (C) 2016-2023 Yixuan Qiu <yixuan.qiu@cos.name>
// Modified work Copyright (c) 2024 Fabio Sigrist. All rights reserved.
// Under MIT license

#ifndef LBFGSPP_LBFGS_H
#define LBFGSPP_LBFGS_H

#include <Eigen/Core>
#include "LBFGSpp/Param.h"
#include "LBFGSpp/BFGSMat.h"
#include "LBFGSpp/LineSearchBacktracking.h"
#include "LBFGSpp/LineSearchBracketing.h"
#include "LBFGSpp/LineSearchNocedalWright.h"
#include "LBFGSpp/LineSearchMoreThuente.h"

namespace LBFGSpp {

///
/// L-BFGS solver for unconstrained numerical optimization
///
template <typename Scalar,
          template <class> class LineSearch = LineSearchBacktracking>
class LBFGSSolver
{
private:
    using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using MapVec = Eigen::Map<Vector>;

    const LBFGSParam<Scalar>& m_param;  // Parameters to control the LBFGS algorithm
    BFGSMat<Scalar> m_bfgs;             // Approximation to the Hessian matrix
    Vector m_fx;                        // History of the objective function values
    Vector m_xp;                        // Old x
    Vector m_grad;                      // New gradient
    Scalar m_gnorm;                     // Norm of the gradient
    Vector m_gradp;                     // Old gradient
    Vector m_drt;                       // Moving direction
    // ChangedForGPBoost: true if the last run of 'minimize()' has terminated since the convergence criterion
    //	(norm of the gradient or change in the objective function) was satisfied, false if it has terminated
    //	since the maximal number of iterations was reached. The two cannot be distinguished from the returned
    //	number of iterations, which is the same in both cases when convergence occurs in the last iteration
    bool m_criterion_satisfied = false;
    // ChangedForGPBoost: true if the last run of 'minimize()' has satisfied its convergence criterion in the first
    //	iteration with a step that the line search has shortened. The length of the first step is not based on
    //	curvature information, and a strongly shortened first step can then satisfy the relative-change criterion
    //	far away from the optimum
    bool m_converged_first_iteration_after_backtracking = false;

    // Reset internal variables
    // n: dimension of the vector to be optimized
    // reuse_m_bfgs_from_previous_call: If true, m_bfgs is not initialized
    inline void reset(int n, bool reuse_m_bfgs_from_previous_call)
    {
        const int m = m_param.m;
        if (!reuse_m_bfgs_from_previous_call)
        {
            m_bfgs.reset(n, m);
        }
        m_xp.resize(n);
        m_grad.resize(n);
        m_gradp.resize(n);
        m_drt.resize(n);
        if (m_param.past > 0)
            m_fx.resize(m_param.past);
    }

public:
    ///
    /// Constructor for the L-BFGS solver.
    ///
    /// \param param An object of \ref LBFGSParam to store parameters for the
    ///        algorithm
    ///
    LBFGSSolver(const LBFGSParam<Scalar>& param) :
        m_param(param)
    {
        m_param.check_param();
    }

    ///
    /// Minimizing a multivariate function using the L-BFGS algorithm.
    /// Exceptions will be thrown if error occurs.
    ///
    /// \param f  A function object such that `f(x, grad)` returns the
    ///           objective function value at `x`, and overwrites `grad` with
    ///           the gradient.
    /// \param x  In: An initial guess of the optimal point. Out: The best point
    ///           found.
    /// \param fx Out: The objective function value at `x`.
    /// \param reuse_m_bfgs_from_previous_call If true, a given m_bfgs matrix is used (provided in m_bfgs_out)
    /// \param[out] m_bfgs_given Initial approximation to the Hessian matrix. The final matrix is written on this
    ///
    /// \return Number of iterations used.
    ///
    template <typename Foo>
    inline int minimize(Foo& f,
                        Vector& x,
                        Scalar& fx,
                        bool reuse_m_bfgs_from_previous_call,
                        BFGSMat<Scalar>& m_bfgs_given)
    {
        using std::abs;

        // Dimension of the vector
        const int n = (int)x.size();
        // ChangedForGPBoost: the approximate Hessian of a previous call can only be reused if that call has
        //	stored corrections and if it had the same number of parameters. The decision is made here, before
        //	'reset()', which initializes the matrix of this solver whenever it is not reused
        const bool really_reuse_m_bfgs_from_previous_call = reuse_m_bfgs_from_previous_call &&
            (m_bfgs_given.get_m_ncorr() > 0) && (n == m_bfgs_given.get_dim_param());
        reset(n, really_reuse_m_bfgs_from_previous_call);
        m_converged_first_iteration_after_backtracking = false; // ChangedForGPBoost

        // The length of lag for objective function value to test convergence
        const int fpast = m_param.past;

        // Evaluate function and compute gradient
        fx = f(x, m_grad, true, true);
        f.SetLag1Modes(); // ChangedForGPBoost: save the modes of the initial point, they are reset to these values if the first line search is not successful

        std::string init_coef_str = "";
        if (f.HasCovariates())
        {
            init_coef_str = " and 'init_coef'";
        }
        std::string problem_str = "none";
        if (std::isnan(fx))
        {
            problem_str = "NaN";
        }
        else if (std::isinf(fx))
        {
            problem_str = "Inf";
        }
        std::string ll_str;
        if (f.IsGaussLikelihood())
        {
            ll_str = "negative log-likelihood";
        }
        else
        {
            ll_str = "approximate negative marginal log-likelihood";
        }
        if (problem_str != "none")
        {
            Log::REFatal((problem_str + " occurred in initial " + ll_str + "."
                "Possible solutions: try other initial values ('init_cov_pars'" + init_coef_str + ") "
                "or other tuning parameters in case you apply the GPBoost algorithm (e.g., learning_rate)").c_str());
        }

        if (f.ProfileOutErrorVariance() && f.ProfileOutRegreCoef())
        {
            ll_str += " (after pofiling out the error variance and regression coefficients)";
        }
        else if (f.ProfileOutErrorVariance() && !(f.ProfileOutRegreCoef()))
        {
            ll_str += " (after pofiling out the error variance)";
        }
        else if (!(f.ProfileOutErrorVariance()) && f.ProfileOutRegreCoef())
        {
            ll_str += " ( after pofiling out the regression coefficients)";
        }
        Log::REDebug("Initial %s: %g", ll_str.c_str(), fx);

        m_gnorm = m_grad.norm();
        if (fpast > 0)
            m_fx[0] = fx;

        // Early exit if the initial x is already a minimizer
        bool initial_x_is_minimizer = m_gnorm <= m_param.epsilon || m_gnorm <= m_param.epsilon_rel * x.norm();
        // ChangedForGPBoost: as at the end of the iterations below, the neighbors / inducing points are redetermined for the
        //	returned parameters, and the criterion is checked again for them
        if (initial_x_is_minimizer && f.LearnCovarianceParameters() && f.ShouldRedetermineNearestNeighborsVecchiaInducingPointsFITC(true))
        {
            f.RedetermineNearestNeighborsVecchiaInducingPointsFITC(true);
            fx = f(x, m_grad, true, true);
            f.SetLag1Modes();
            m_gnorm = m_grad.norm();
            if (fpast > 0)
                m_fx[0] = fx;
            initial_x_is_minimizer = m_gnorm <= m_param.epsilon || m_gnorm <= m_param.epsilon_rel * x.norm();
        }
        if (initial_x_is_minimizer)
        {
            m_criterion_satisfied = true; // ChangedForGPBoost
            return 1;
        }

        // Initial step size
        Scalar step;
        if (really_reuse_m_bfgs_from_previous_call)
        {
            CHECK(m_bfgs_given.get_m_ncorr() > 0);
            m_bfgs = m_bfgs_given;
            step = 1.;
            m_bfgs.apply_Hv(m_grad, -Scalar(1), m_drt);
        }
        else
        {
            // Initial direction
            m_drt.noalias() = -m_grad;
            step = Scalar(m_param.initial_step_factor) / m_drt.norm();
        }

        // Tolerance for s'y >= eps * (y'y)
        constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
        // s and y vectors
        Vector vecs(n), vecy(n);

        // Number of iterations used
        int k = 1;
        for (;;)
        {
            // Save the curent x and gradient
            m_xp.noalias() = x;
            m_gradp.noalias() = m_grad;
            Scalar dg = m_grad.dot(m_drt);
            const Scalar step_max = m_param.max_step;

            // Determine maximally allowed learning rate
            Vector neg_mdrt = -m_drt;
            double max_lr = f.GetMaximalLearningRate(x, neg_mdrt);
            if (max_lr < step)
            {
                step = max_lr;
            }
            const Scalar step_before_line_search = step; // ChangedForGPBoost
            // Line search to update x, fx and gradient
            LineSearch<Scalar>::LineSearch(f, m_param, m_xp, m_drt, step_max, step, fx, m_grad, dg, x);
            if (!LineSearch<Scalar>::calculates_gradient) // ChangedForGPBoost
                f(x, m_grad, false, true); // calculate new gradient
            m_gnorm = m_grad.norm(); // new gradient norm for convergence tests

            // convergence tests
            bool has_converged = false, has_converged_maxit = false;
            // Convergence test -- gradient
            if (m_gnorm <= m_param.epsilon || m_gnorm <= m_param.epsilon_rel * x.norm())
            {
                has_converged = true;
            }
            // Convergence test -- objective function value
            if (fpast > 0)
            {
                const Scalar fxd = m_fx[k % fpast];
                if (k >= fpast && (fxd - fx) <= m_param.delta * std::max(abs(fxd), Scalar(1)))
                {
                    has_converged = true;
                }
            }
            // ChangedForGPBoost: the convergence criterion is recorded before the test on the number of
            //	iterations, so that a run which satisfies the criterion in its last allowed iteration is
            //	not mistaken for one that has exhausted its iteration budget
            bool criterion_satisfied = has_converged;
            // Maximum number of iterations
            if (m_param.max_iterations != 0 && k >= m_param.max_iterations)
            {
                has_converged = true;
                has_converged_maxit = true;
            }
            //end convergence tests

            // Potentially redetermine nearest neighbors for Vecchia approximation
            f.SetNumIter(k - 1);
            f.SetLag1ProfiledOutVariables();
            f.SetLag1Modes(); // ChangedForGPBoost: the modes of an accepted iterate, they are reset to these values if the next line search is not successful
            if (f.LearnCovarianceParameters() && f.ShouldRedetermineNearestNeighborsVecchiaInducingPointsFITC(has_converged))
            {
                f.RedetermineNearestNeighborsVecchiaInducingPointsFITC(has_converged); // called only in certain iterations if gp_approx == "vecchia" and neighbors are selected based on correlations and not distances
                m_fx[k % fpast] = f(m_xp, m_gradp, true, true);       // recalculate lag-1 objective and gradient
                fx = f(x, m_grad, true, true); // recalculate new objective and gradient
                // check convergence again
                // ChangedForGPBoost: the criterion is also re-evaluated when the maximal number of iterations has
                //	been reached. The optimizer stops in that case either way, but whether it has converged is decided
                //	by the state after the redetermination, which is the state that is returned
                if (has_converged)
                {
                    criterion_satisfied = false;
                    m_gnorm = m_grad.norm();  // new gradient norm
                    if (m_gnorm <= m_param.epsilon || m_gnorm <= m_param.epsilon_rel * x.norm())
                    {
                        criterion_satisfied = true;
                    }
                    if (fpast > 0)
                    {
                        if (fpast != 1)
                        {
                            Log::REFatal("'fpast' must be 1 for 'RedetermineNearestNeighborsVecchiaInducingPointsFITC' but was %g ", fpast);
                        }
                        const Scalar fxd = m_fx[k % fpast];
                        if (k >= fpast && (fxd - fx) <= m_param.delta * std::max(abs(fxd), Scalar(1)))
                        {
                            criterion_satisfied = true;
                        }
                    }
                    if (!has_converged_maxit)
                    {
                        has_converged = criterion_satisfied; // the stopping rule is unchanged: with 'has_converged_maxit' the optimizer stops regardless
                    }
                }//end check convergence again
            }//end potentially redetermine nearest neighbors for Vecchia approximation or/and inducing points

            if (has_converged)
            {
                m_criterion_satisfied = criterion_satisfied; // ChangedForGPBoost
                // ChangedForGPBoost: a step of zero means that the line search has not been successful, this is reported separately
                m_converged_first_iteration_after_backtracking = criterion_satisfied && k == 1 &&
                    step > Scalar(0) && step < step_before_line_search;
                m_bfgs_given = m_bfgs;
                return k;
            }
            else
            {
                // Update s and y
                // s_{k+1} = x_{k+1} - x_k
                // y_{k+1} = g_{k+1} - g_k
                vecs.noalias() = x - m_xp;
                vecy.noalias() = m_grad - m_gradp;
                if (vecs.dot(vecy) > eps * vecy.squaredNorm())
                    m_bfgs.add_correction(vecs, vecy);

                // Reset step = 1.0 as initial guess for the next line search
                step = Scalar(1);

                // Recursive formula to compute d = -H * g
                m_bfgs.apply_Hv(m_grad, -Scalar(1), m_drt);

                if (fpast > 0)
                {
                    m_fx[k % fpast] = fx;
                }
            }

            if ((k < 10 || (k % 10 == 0 && k < 100) || (k % 100 == 0 && k < 1000) ||
                 (k % 1000 == 0 && k < 10000) || (k % 10000 == 0)))
            {

                f.Logging(x,k,fx);
            }

            k++;
        }

        m_bfgs_given = m_bfgs;
        return k;
    }

    ///
    /// Returning the gradient vector on the last iterate.
    /// Typically used to debug and test convergence.
    /// Should only be called after the `minimize()` function.
    ///
    /// \return A const reference to the gradient vector.
    ///
    const Vector& final_grad() const { return m_grad; }

    ///
    /// Returning the Euclidean norm of the final gradient.
    ///
    Scalar final_grad_norm() const { return m_gnorm; }

    ///
    /// ChangedForGPBoost: Returning whether the last run of `minimize()` has terminated since the
    /// convergence criterion was satisfied and not since the maximal number of iterations was reached.
    ///
    bool CriterionSatisfied() const { return m_criterion_satisfied; }

    ///
    /// ChangedForGPBoost: Returning whether the last run of `minimize()` has satisfied its convergence criterion
    /// in the first iteration with a step that the line search has shortened.
    ///
    bool ConvergedFirstIterationAfterBacktracking() const { return m_converged_first_iteration_after_backtracking; }
};

}  // namespace LBFGSpp

#endif  // LBFGSPP_LBFGS_H
