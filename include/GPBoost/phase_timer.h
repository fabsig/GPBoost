/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_PHASE_TIMER_H_
#define GPB_PHASE_TIMER_H_

/*!
* Wall-clock times of the phases of a computation (e.g., construction of the Vecchia factors, mode finding, conjugate
*	gradient runs) for profiling. They are recorded only if the library is compiled with the definition
*	GPBOOST_PHASE_TIMERS (CMake option USE_PHASE_TIMERS); otherwise, the macros below generate no code.
*
*	GPB_PHASE_TIMER(phase) adds the time of the enclosing scope to 'phase'. Times are recorded only outside of OpenMP
*	parallel regions: a phase that is entered by several threads at once is part of the time of the enclosing phase.
*	Times of nested phases are inclusive.
*
*	GPB_PHASE_REPORT(label) marks a call of the interface (e.g., a fit or a prediction). When the outermost such scope ends,
*	the recorded times are appended as lines 'label,phase,number of calls,seconds' to the CSV file given by the environment
*	variable GPBOOST_PHASE_TIMES_FILE, preceded by the line 'label,total,1,seconds' for the scope itself, and reset.
*
*	In CUDA builds (USE_CUDA_GP), every recorded phase is also an NVTX range and thus appears in the timeline of Nsight
*	Systems.
*/
#ifdef GPBOOST_PHASE_TIMERS

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef USE_CUDA_GP
#include <nvtx3/nvToolsExt.h>
#endif

namespace GPBoost {

	inline bool InOpenMPParallelRegion() {
#ifdef _OPENMP
		return omp_in_parallel() != 0;
#else
		return false;
#endif
	}

	/*! \brief Number of calls and seconds per phase since the last report, shared by all models of the process */
	class PhaseTimes {
	public:
		static PhaseTimes& Get() {
			static PhaseTimes phase_times;
			return phase_times;
		}

		void Add(const char* phase, double seconds) {
			std::pair<long, double>& calls_and_seconds = times_[phase];
			calls_and_seconds.first += 1;
			calls_and_seconds.second += seconds;
		}

		void EnterReportScope() {
			report_depth_++;
		}

		/*! \brief Returns true if the outermost report scope has been left */
		bool LeaveReportScope() {
			report_depth_--;
			return report_depth_ == 0;
		}

		/*! \brief Appends the recorded times to the file GPBOOST_PHASE_TIMES_FILE (if it is set) and resets them */
		void Report(const char* label, double total_seconds) {
			const char* file_name = std::getenv("GPBOOST_PHASE_TIMES_FILE");
			if (file_name != nullptr && file_name[0] != '\0') {
				std::FILE* file = std::fopen(file_name, "a");
				if (file != nullptr) {
					std::fprintf(file, "%s,total,1,%.6f\n", label, total_seconds);
					for (const auto& phase : times_) {
						std::fprintf(file, "%s,%s,%ld,%.6f\n", label, phase.first.c_str(), phase.second.first, phase.second.second);
					}
					std::fclose(file);
				}
			}
			times_.clear();
		}

	private:
		std::map<std::string, std::pair<long, double>> times_;
		int report_depth_ = 0;
	};

	/*! \brief Adds the wall-clock time of its lifetime to a phase, unless it is created in an OpenMP parallel region */
	class PhaseTimer {
	public:
		explicit PhaseTimer(const char* phase) : phase_(phase), record_(!InOpenMPParallelRegion()) {
			if (record_) {
#ifdef USE_CUDA_GP
				nvtxRangePushA(phase_);
#endif
				start_ = std::chrono::steady_clock::now();
			}
		}

		~PhaseTimer() {
			if (record_) {
				const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_;
				PhaseTimes::Get().Add(phase_, elapsed.count());
#ifdef USE_CUDA_GP
				nvtxRangePop();
#endif
			}
		}

		PhaseTimer(const PhaseTimer&) = delete;
		PhaseTimer& operator=(const PhaseTimer&) = delete;

	private:
		const char* phase_;
		bool record_;
		std::chrono::steady_clock::time_point start_;
	};

	/*! \brief Reports the recorded times when the outermost report scope ends */
	class PhaseReport {
	public:
		explicit PhaseReport(const char* label) : label_(label), start_(std::chrono::steady_clock::now()) {
			PhaseTimes::Get().EnterReportScope();
		}

		~PhaseReport() {
			PhaseTimes& phase_times = PhaseTimes::Get();
			if (phase_times.LeaveReportScope()) {
				const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_;
				phase_times.Report(label_, elapsed.count());
			}
		}

		PhaseReport(const PhaseReport&) = delete;
		PhaseReport& operator=(const PhaseReport&) = delete;

	private:
		const char* label_;
		std::chrono::steady_clock::time_point start_;
	};

}  // namespace GPBoost

#define GPB_PHASE_CONCAT_INNER(a, b) a##b
#define GPB_PHASE_CONCAT(a, b) GPB_PHASE_CONCAT_INNER(a, b)
#define GPB_PHASE_TIMER(phase) GPBoost::PhaseTimer GPB_PHASE_CONCAT(gpb_phase_timer_, __LINE__)(phase)
#define GPB_PHASE_REPORT(label) GPBoost::PhaseReport GPB_PHASE_CONCAT(gpb_phase_report_, __LINE__)(label)

#else

#define GPB_PHASE_TIMER(phase) static_cast<void>(0)
#define GPB_PHASE_REPORT(label) static_cast<void>(0)

#endif  // GPBOOST_PHASE_TIMERS

#endif  // GPB_PHASE_TIMER_H_
