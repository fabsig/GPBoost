"""Verdict of the long jobs of a run of the memory checks or of the nightly workflow.

In these workflows, the long jobs do not fail the run themselves (continue-on-error), since GitHub's infrastructure
loses one of them from time to time: a runner that "lost communication with the server", or an installation of R or of
packages that failed on the runner. This script runs in the last job of the run and forms the verdict instead:

* a job that failed in one of its own steps (a test, a check, a report of a sanitizer or of valgrind) is a finding and
  fails the run;
* a job that ended without a failed step (its runner was lost) or that failed only in steps that set up the runner is
  a loss. It is listed as a warning, and the jobs concerned are started once more in a new run of the workflow, whose
  input 'retry_of' names this run. In that run, a loss counts as a finding, so that a problem that persists turns red;
* a job that timed out is cancelled, as before, and only listed.

Usage: python3 judge_jobs.py memory-checks | nightly
Environment: GITHUB_TOKEN with the permission 'actions: write' (to start the repetition), RETRY_OF (the input
'retry_of' of the run), and for the memory checks MATRIX (the matrix of the shards from the job 'select').
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

# Steps that set up the runner or keep a result: a failure in one of them says nothing about the code
INFRASTRUCTURE_STEPS = {
    "Set up job", "Complete job", "Check out repository", "Repair the apt sources of the runner", "Set up R",
    "Install R dependencies", "Set up Python", "Install Python test dependencies", "Install system dependencies",
    "Install system dependencies (Windows)", "Install system dependencies (macOS)", "Set up ccache",
    "Free disk space", "Wait for the crash reports (macOS)",
}
# 'Run the check in ... container' of the memory checks fails only when the check did not start
INFRASTRUCTURE_STEP_PREFIXES = ("Post ", "Upload ", "Run the check in ")

# The jobs of the nightly workflow, by the beginnings of their names
NIGHTLY_JOBS = {
    "Python tests (": "python-tests-other-platforms",
    "R tests including the slow extras": "r-tests-slow",
    "R CMD check --as-cran": "cran-check",
    "R CMD check and R tests on macOS": "r-check-macos",
}

# The numbers of jobs that the inputs of the memory checks offer per container
NUM_JOBS_OPTIONS = [1, 2, 4, 8, 12, 16, 20, 30, 40, 60, 80]
CONTAINER_INPUTS = {"clang-asan-ubsan": "clang_asan_ubsan", "gcc-asan-ubsan": "gcc_asan_ubsan", "valgrind": "valgrind"}

# Only the public repository repeats lost jobs: in a private copy, every minute of a runner is billed
REPOSITORY_THAT_REPEATS = "fabsig/GPBoost"


def request(method, url, body=None):
    """Body and 'Link' header of a response of the GitHub API. A server error is repeated, since the jobs endpoint has
    answered 502 for runs with many jobs"""
    data = None if body is None else json.dumps(body).encode()
    headers = {"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"], "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method),
                                        timeout=60) as response:
                return response.read(), response.headers.get("Link", "")
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == 3:
                raise
        except urllib.error.URLError:
            if attempt == 3:
                raise
        time.sleep(30 * (attempt + 1))


def jobs_of_this_run():
    """The latest attempts of all jobs of this run"""
    url = (f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/"
           f"{os.environ['GITHUB_RUN_ID']}/jobs?filter=latest&per_page=30")
    jobs = []
    while url:
        content, link = request("GET", url)
        jobs += json.loads(content)["jobs"]
        next_page = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = next_page.group(1) if next_page else None
    return jobs


def failed_steps(job):
    return [step["name"] for step in job.get("steps") or [] if step.get("conclusion") == "failure"]


def is_infrastructure_step(name):
    return name in INFRASTRUCTURE_STEPS or name.startswith(INFRASTRUCTURE_STEP_PREFIXES)


def result_of(job):
    """'ok', 'cancelled' (also a timeout), 'lost' (by the runner infrastructure), or 'finding'"""
    if job["status"] != "completed":
        return "lost"
    if job["conclusion"] in ("success", "skipped", "neutral"):
        return "ok"
    if job["conclusion"] in ("cancelled", "timed_out"):
        return "cancelled"
    if all(is_infrastructure_step(name) for name in failed_steps(job)):
        return "lost"
    return "finding"


def nightly_job_id(name):
    for beginning, job_id in NIGHTLY_JOBS.items():
        if name.startswith(beginning):
            return job_id
    return None


def start_run(inputs):
    """Starts a run of this workflow on the same branch"""
    workflow = re.search(r"/([^/@]+)@", os.environ["GITHUB_WORKFLOW_REF"]).group(1)
    url = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/{workflow}/dispatches"
    request("POST", url, {"ref": os.environ["GITHUB_REF"], "inputs": inputs})
    print(f"started a run of {workflow} with the inputs {inputs}")


def repeat_memory_checks(lost, shards):
    """One run per container, with the test files of its lost shards"""
    by_container = {}
    for name in lost:
        by_container.setdefault(name.split(" (shard ")[0], []).append(shards[name])
    for container, entries in by_container.items():
        if len(entries) == 1:
            test_filter = entries[0]["test_filter"]
        else:
            # several shards of a container have filters of the form '^(a|b|c)$', see the job 'select'
            names = []
            for entry in entries:
                names += re.fullmatch(r"\^\((.*)\)\$", entry["test_filter"]).group(1).split("|")
            test_filter = "^(" + "|".join(names) + ")$"
        num_jobs = next((n for n in NUM_JOBS_OPTIONS if n >= len(entries)), NUM_JOBS_OPTIONS[-1])
        inputs = {container_input: "off" for container_input in CONTAINER_INPUTS.values()}
        inputs.update({CONTAINER_INPUTS[container]: str(num_jobs), "rchk": "false", "clang_warnings": "false",
                       "all_tests": entries[0]["all_tests"], "test_filter": test_filter,
                       "valgrind_opts": entries[0]["valgrind_opts"], "retry_of": os.environ["GITHUB_RUN_ID"]})
        start_run(inputs)


def main():
    mode = sys.argv[1]
    retry_of = os.environ.get("RETRY_OF", "")
    if mode == "memory-checks":
        shards = {entry["name"]: entry for entry in json.loads(os.environ["MATRIX"])["include"]}
        judged = [job for job in jobs_of_this_run() if job["name"] in shards]
    elif mode == "nightly":
        judged = [job for job in jobs_of_this_run() if nightly_job_id(job["name"])]
    else:
        raise SystemExit(f"unknown mode '{mode}'")

    results = {job["name"]: result_of(job) for job in judged}
    lines = ["### Verdict", "", "| job | result | failed steps |", "| --- | --- | --- |"]
    for job in judged:
        lines.append(f"| {job['name']} | {results[job['name']]} | {', '.join(failed_steps(job))} |")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as handle:
        handle.write("\n".join(lines) + "\n\n")
    print("\n".join(lines))

    findings = [name for name, result in results.items() if result == "finding"]
    lost = [name for name, result in results.items() if result == "lost"]
    for name in findings:
        print(f"::error title={name}::a finding (see the failed steps of the job)")
    for name, result in results.items():
        if result == "cancelled":
            print(f"::notice title={name}::cancelled, e.g., after its time limit")
    if lost and retry_of:
        for name in lost:
            print(f"::error title={name}::lost by the runner infrastructure again, as in run {retry_of}")
        findings += lost
    elif lost:
        if os.environ["GITHUB_REPOSITORY"] == REPOSITORY_THAT_REPEATS:
            for name in lost:
                print(f"::warning title={name}::lost by the runner infrastructure, repeated in a new run")
            if mode == "memory-checks":
                repeat_memory_checks(lost, shards)
            else:
                job_ids = sorted({nightly_job_id(name) for name in lost})
                start_run({"jobs": ",".join(job_ids), "retry_of": os.environ["GITHUB_RUN_ID"]})
        else:
            for name in lost:
                print(f"::warning title={name}::lost by the runner infrastructure, not repeated in this repository")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
