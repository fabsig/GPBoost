import logging
import struct
import subprocess
import sys
import sysconfig
from os import chdir, cpu_count, environ
from pathlib import Path
from platform import system
from shutil import copyfile, copytree, rmtree
from typing import List, Optional, Union

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.egg_info import egg_info
from setuptools.command.install_lib import install_lib
from setuptools.command.sdist import sdist
try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # pragma: no cover - compatibility with older setuptools
    from wheel.bdist_wheel import bdist_wheel

from setuptools import Distribution

class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True

GPBOOST_OPTIONS = [
    ('mingw', 'm', 'Compile with MinGW'),
    ('integrated-opencl', None, 'Compile integrated OpenCL version'),
    ('gpu', 'g', 'Compile GPU version'),
    ('cuda', None, 'Compile CUDA version'),
    ('cudagp', None, 'Compile CUDA version for GP'),
    ('cudss', None, 'Use NVIDIA cuDSS for sparse Cholesky factorizations in the CUDA version for GP'),
    ('mpi', None, 'Compile MPI version'),
    ('nomp', None, 'Compile version without OpenMP support'),
    ('hdfs', 'h', 'Compile HDFS version'),
    ('bit32', None, 'Compile 32-bit version'),
    ('precompile', 'p', 'Use precompiled library'),
    ('boost-root=', None, 'Boost preferred installation prefix'),
    ('boost-dir=', None, 'Directory with Boost package configuration file'),
    ('boost-include-dir=', None, 'Directory containing Boost headers'),
    ('boost-librarydir=', None, 'Preferred Boost library directory'),
    ('opencl-include-dir=', None, 'OpenCL include directory'),
    ('opencl-library=', None, 'Path to OpenCL library')
]

def option_to_attr(option_name: str) -> str:
    return option_name.rstrip('=').replace('-', '_')


def option_to_env_var(option_name: str) -> str:
    return 'GPBOOST_' + option_to_attr(option_name).upper()


def apply_env_options(command) -> None:
    """Set build options from environment variables.

    Command line options of ``setup.py`` cannot be passed through ``pip install``
    anymore (``--install-option`` was removed in pip 23.1 and ``setup.py install``
    in setuptools 80), so every option in ``GPBOOST_OPTIONS`` can alternatively be
    set via an environment variable, e.g. ``GPBOOST_CUDAGP=1`` for ``--cudagp``.
    """
    for option_name, _, _ in GPBOOST_OPTIONS:
        value = environ.get(option_to_env_var(option_name))
        if value is None:
            continue
        attr = option_to_attr(option_name)
        if option_name.endswith('='):  # option taking a value
            setattr(command, attr, value)
        else:  # boolean flag
            setattr(command, attr, value.strip().lower() in {'1', 'on', 'true', 'yes'})


def find_lib() -> List[str]:
    libpath_py = CURRENT_DIR / 'gpboost' / 'libpath.py'
    libpath = {'__file__': libpath_py}
    exec(compile(libpath_py.read_bytes(), libpath_py, 'exec'), libpath, libpath)

    LIB_PATH = libpath['find_lib_path']()  # type: ignore
    logger.info(f"Installing lib_gpboost from: {LIB_PATH}")
    return LIB_PATH


def copy_files(integrated_opencl: bool = False, use_gpu: bool = False) -> None:

    def copy_files_helper(folder_name: Union[str, Path]) -> None:
        src = CURRENT_DIR.parent / folder_name
        if src.is_dir():
            dst = CURRENT_DIR / 'compile' / folder_name
            if dst.is_dir():
                rmtree(dst)
            copytree(src, dst)
        else:
            raise Exception(f'Cannot copy {src} folder')

    if not IS_SOURCE_FLAG_PATH.is_file():
        copy_files_helper('include')
        copy_files_helper('src')
        for submodule in (CURRENT_DIR.parent / 'external_libs').iterdir():
            submodule_stem = submodule.stem
            if submodule_stem == 'compute' and not use_gpu:
                continue
            copy_files_helper(Path('external_libs') / submodule_stem)
        (CURRENT_DIR / "compile" / "windows").mkdir(parents=True, exist_ok=True)
        ## Installion using VS solution currently not supported
        # copyfile(CURRENT_DIR.parent / "windows" / "GPBoost.sln",
        #          CURRENT_DIR / "compile" / "windows" / "GPBoost.sln")
        # copyfile(CURRENT_DIR.parent / "windows" / "GPBoost.vcxproj",
        #          CURRENT_DIR / "compile" / "windows" / "GPBoost.vcxproj")
        copyfile(CURRENT_DIR.parent / "LICENSE",
                 CURRENT_DIR / "LICENSE")
        copyfile(CURRENT_DIR.parent / "CMakeLists.txt",
                 CURRENT_DIR / "compile" / "CMakeLists.txt")
        if integrated_opencl:
            copyfile(CURRENT_DIR.parent / "CMakeIntegratedOpenCL.cmake",
                     CURRENT_DIR / "compile" / "CMakeIntegratedOpenCL.cmake")


def clear_path(path: Path) -> None:
    if path.is_dir():
        for file_name in path.iterdir():
            if file_name.is_dir():
                rmtree(file_name)
            else:
                file_name.unlink()


def silent_call(cmd: List[str], raise_error: bool = False, error_msg: str = '') -> int:
    try:
        with open(LOG_PATH, "ab") as log:
            subprocess.check_call(cmd, stderr=log, stdout=log)
        return 0
    except Exception as err:
        if raise_error:
            raise Exception("\n".join((error_msg, LOG_NOTICE)))
        return 1


def get_parallel_build_jobs() -> str:
    env_jobs = environ.get("CMAKE_BUILD_PARALLEL_LEVEL")
    if env_jobs is not None and env_jobs.isdigit() and int(env_jobs) > 0:
        return env_jobs

    detected_cores = cpu_count()
    if detected_cores is None:
        return "1"

    return str(max(1, detected_cores - 1))


def compile_cpp(
    use_mingw: bool = False,
    use_gpu: bool = False,
    use_cuda: bool = False,
    use_cudagp: bool = False,
    use_cudss: bool = False,
    use_mpi: bool = False,
    use_hdfs: bool = False,
    boost_root: Optional[str] = None,
    boost_dir: Optional[str] = None,
    boost_include_dir: Optional[str] = None,
    boost_librarydir: Optional[str] = None,
    opencl_include_dir: Optional[str] = None,
    opencl_library: Optional[str] = None,
    nomp: bool = False,
    bit32: bool = False,
    integrated_opencl: bool = False
) -> None:
    build_dir = CURRENT_DIR / "build_cpp"
    rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir(parents=True)
    original_dir = Path.cwd()
    chdir(build_dir)
    parallel_jobs = get_parallel_build_jobs()

    logger.info("Starting to compile the library.")

    if use_cudss and not use_cudagp:
        raise Exception("The option cudss requires the option cudagp")
    cmake_cmd = ["cmake", str(CURRENT_DIR / "compile")]
    if integrated_opencl:
        use_gpu = False
        cmake_cmd.append("-D__INTEGRATE_OPENCL=ON")
    if use_gpu:
        cmake_cmd.append("-DUSE_GPU=ON")
        if boost_root:
            cmake_cmd.append(f"-DBOOST_ROOT={boost_root}")
        if boost_dir:
            cmake_cmd.append(f"-DBoost_DIR={boost_dir}")
        if boost_include_dir:
            cmake_cmd.append(f"-DBoost_INCLUDE_DIR={boost_include_dir}")
        if boost_librarydir:
            cmake_cmd.append(f"-DBOOST_LIBRARYDIR={boost_librarydir}")
        if opencl_include_dir:
            cmake_cmd.append(f"-DOpenCL_INCLUDE_DIR={opencl_include_dir}")
        if opencl_library:
            cmake_cmd.append(f"-DOpenCL_LIBRARY={opencl_library}")
    elif use_cuda:
        cmake_cmd.append("-DUSE_CUDA=ON")
    # The GPU support for Gaussian processes is independent of the GPU versions of the tree learner
    if use_cudagp:
        cmake_cmd.append("-DUSE_CUDA_GP=ON")
        if use_cudss:
            cmake_cmd.append("-DUSE_CUDSS=ON")
    if use_mpi:
        cmake_cmd.append("-DUSE_MPI=ON")
    if nomp:
        cmake_cmd.append("-DUSE_OPENMP=OFF")
    if use_hdfs:
        cmake_cmd.append("-DUSE_HDFS=ON")

    if system() in {'Windows', 'Microsoft'}:
        if use_mingw:
            if use_mpi:
                raise Exception('MPI version cannot be compiled by MinGW due to the miss of MPI library in it')
            logger.info("Starting to compile with CMake and MinGW.")
            silent_call(cmake_cmd + ["-G", "MinGW Makefiles"], raise_error=True,
                        error_msg='Please install CMake and all required dependencies first')
            silent_call(["mingw32-make.exe", "_gpboost", f"-I{build_dir}", f"-j{parallel_jobs}"], raise_error=True,
                        error_msg='Please install MinGW first')
        else:
            status = 1
            lib_path = CURRENT_DIR / "compile" / "windows" / "x64" / "DLL" / "lib_gpboost.dll"
            ## Installion using VS solution currently not supported
            # if not any((use_gpu, use_cuda, use_cudagp, use_mpi, use_hdfs, nomp, bit32, integrated_opencl)):
            #     logger.info("Starting to compile with MSBuild from existing solution file.")
            #     platform_toolsets = ("v143", "v142", "v141", "v140")
            #     for pt in platform_toolsets:
            #         status = silent_call(["MSBuild",
            #                               str(CURRENT_DIR / "compile" / "windows" / "GPBoost.sln"),
            #                               "/p:Configuration=DLL",
            #                               "/p:Platform=x64",
            #                               f"/p:PlatformToolset={pt}"])
            #         if status == 0 and lib_path.is_file():
            #             break
            #         else:
            #             clear_path(CURRENT_DIR / "compile" / "windows" / "x64")
            #     if status != 0 or not lib_path.is_file():
            #         logger.warning("Compilation with MSBuild from existing solution file failed.")
            if status != 0 or not lib_path.is_file():
                # the architecture of the Python interpreter, which can differ from the one of the machine
                # (e.g., x64 Python on ARM64 Windows)
                if bit32:
                    arch = "Win32"
                elif sysconfig.get_platform() == "win-arm64":
                    arch = "ARM64"
                else:
                    arch = "x64"
                vs_versions = (
                    "Visual Studio 18 2026",
                    "Visual Studio 17 2022",
                    "Visual Studio 16 2019",
                    "Visual Studio 15 2017",
                    "Visual Studio 14 2015"
                )
                for vs in vs_versions:
                    logger.info(f"Starting to compile with {vs} ({arch}).")
                    status = silent_call(cmake_cmd + ["-G", vs, "-A", arch])
                    if status == 0:
                        break
                    else:
                        clear_path(build_dir)
                if status != 0:
                    raise Exception("\n".join(('Please install Visual Studio or MS Build and all required dependencies first',
                                    LOG_NOTICE)))
                silent_call(["cmake", "--build", str(build_dir), "--target", "_gpboost", "--config", "Release",
                             "--parallel", parallel_jobs], raise_error=True,
                            error_msg='Please install CMake first')
    else:  # Linux, Darwin (macOS), etc.
        logger.info("Starting to compile with CMake.")
        silent_call(cmake_cmd, raise_error=True, error_msg='Please install CMake and all required dependencies first')
        silent_call(["make", "_gpboost", f"-I{build_dir}", f"-j{parallel_jobs}"], raise_error=True,
                    error_msg='An error has occurred while building gpboost library file')
    chdir(original_dir)


class CustomInstallLib(install_lib):

    def install(self) -> List[str]:
        outfiles = install_lib.install(self)
        src = find_lib()[0]
        dst = Path(self.install_dir) / 'gpboost'
        dst, _ = self.copy_file(src, str(dst))
        outfiles.append(dst)
        return outfiles


class CustomEggInfo(egg_info):

    def run(self) -> None:
        if not IS_SOURCE_FLAG_PATH.is_file():
            copy_files(integrated_opencl=True, use_gpu=True)
        egg_info.run(self)


class CustomBuildPy(build_py):

    user_options = build_py.user_options + GPBOOST_OPTIONS

    def initialize_options(self) -> None:
        build_py.initialize_options(self)
        self.mingw = False
        self.integrated_opencl = False
        self.gpu = False
        self.cuda = False
        self.cudagp = False
        self.cudss = False
        self.boost_root = None
        self.boost_dir = None
        self.boost_include_dir = None
        self.boost_librarydir = None
        self.opencl_include_dir = None
        self.opencl_library = None
        self.mpi = False
        self.hdfs = False
        self.precompile = False
        self.nomp = False
        self.bit32 = False
        apply_env_options(self)

    def run(self) -> None:
        if (8 * struct.calcsize("P")) != 64:
            if self.bit32:
                logger.warning("You're installing 32-bit version. "
                               "This version is slow and untested, so use it on your own risk.")
            else:
                raise Exception("Cannot install GPBoost in 32-bit Python, "
                                "please use 64-bit Python instead.")
        LOG_PATH.touch()
        if not self.precompile:
            copy_files(integrated_opencl=self.integrated_opencl, use_gpu=self.gpu)
            compile_cpp(use_mingw=self.mingw, use_gpu=self.gpu, use_cuda=self.cuda, use_cudagp=self.cudagp,
                        use_cudss=self.cudss, use_mpi=self.mpi, use_hdfs=self.hdfs, boost_root=self.boost_root, boost_dir=self.boost_dir,
                        boost_include_dir=self.boost_include_dir, boost_librarydir=self.boost_librarydir,
                        opencl_include_dir=self.opencl_include_dir, opencl_library=self.opencl_library,
                        nomp=self.nomp, bit32=self.bit32, integrated_opencl=self.integrated_opencl)
        build_py.run(self)
        if LOG_PATH.is_file():
            LOG_PATH.unlink()


class CustomBdistWheel(bdist_wheel):

    user_options = bdist_wheel.user_options + GPBOOST_OPTIONS

    def initialize_options(self) -> None:
        bdist_wheel.initialize_options(self)
        self.mingw = False
        self.integrated_opencl = False
        self.gpu = False
        self.cuda = False
        self.cudagp = False
        self.cudss = False
        self.boost_root = None
        self.boost_dir = None
        self.boost_include_dir = None
        self.boost_librarydir = None
        self.opencl_include_dir = None
        self.opencl_library = None
        self.mpi = False
        self.hdfs = False
        self.precompile = False
        self.nomp = False
        self.bit32 = False
        apply_env_options(self)

    def finalize_options(self) -> None:
        bdist_wheel.finalize_options(self)

        build_py = self.reinitialize_command('build_py')

        build_py.mingw = self.mingw
        build_py.integrated_opencl = self.integrated_opencl
        build_py.gpu = self.gpu
        build_py.cuda = self.cuda
        build_py.cudagp = self.cudagp
        build_py.cudss = self.cudss
        build_py.boost_root = self.boost_root
        build_py.boost_dir = self.boost_dir
        build_py.boost_include_dir = self.boost_include_dir
        build_py.boost_librarydir = self.boost_librarydir
        build_py.opencl_include_dir = self.opencl_include_dir
        build_py.opencl_library = self.opencl_library
        build_py.mpi = self.mpi
        build_py.hdfs = self.hdfs
        build_py.precompile = self.precompile
        build_py.nomp = self.nomp
        build_py.bit32 = self.bit32

        self.root_is_pure = False
        self.python_tag = 'py3'

    def get_tag(self):
        # Force a Python-version-independent, platform-specific wheel:
        # (py3, none, <platform>)
        _, _, plat = super().get_tag()
        return ('py3', 'none', plat)


class CustomSdist(sdist):

    def run(self) -> None:
        copy_files(integrated_opencl=True, use_gpu=True)
        IS_SOURCE_FLAG_PATH.touch()
        rmtree(CURRENT_DIR / 'gpboost' / 'Release', ignore_errors=True)
        rmtree(CURRENT_DIR / 'gpboost' / 'windows' / 'x64', ignore_errors=True)
        lib_file = CURRENT_DIR / 'gpboost' / 'lib_gpboost.so'
        if lib_file.is_file():
            lib_file.unlink()
        sdist.run(self)
        if IS_SOURCE_FLAG_PATH.is_file():
            IS_SOURCE_FLAG_PATH.unlink()

    def make_distribution(self) -> None:
        # The flag file exists only while this command runs, so it is not listed in MANIFEST.in
        self.filelist.append(IS_SOURCE_FLAG_PATH.name)
        sdist.make_distribution(self)


if __name__ == "__main__":
    CURRENT_DIR = Path(__file__).absolute().parent
    LOG_PATH = Path.home() / 'GPBoost_compilation.log'
    LOG_NOTICE = f"The full version of error log was saved into {LOG_PATH}"
    IS_SOURCE_FLAG_PATH = CURRENT_DIR / '_IS_SOURCE_PACKAGE.txt'
    _version_src = CURRENT_DIR.parent / 'VERSION.txt'
    _version_dst = CURRENT_DIR / 'gpboost' / 'VERSION.txt'
    if _version_src.is_file():
        copyfile(_version_src, _version_dst)
    version = _version_dst.read_text(encoding='utf-8').strip()
    readme = (CURRENT_DIR / 'README.md').read_text(encoding='utf-8')

    sys.path.insert(0, str(CURRENT_DIR))

    logger = logging.getLogger('GPBoost')

    setup(name='gpboost',
          version=version,
          description='GPBoost Python Package',
          long_description=readme,
          long_description_content_type='text/markdown',
          python_requires=">=3.7",
          install_requires=[
              'numpy',
              'pandas',
              'scipy',
              'scikit-learn!=0.22.0',
              'threadpoolctl',
              'optuna'
          ],
          extras_require={
              'smac': [
                  'smac',
              ],
              'dask': [
                  'dask[array]>=2.0.0',
                  'dask[dataframe]>=2.0.0',
                  'dask[distributed]>=2.0.0',
                  'pandas',
              ],
          },
          maintainer='Fabio Sigrist',
          maintainer_email='fabiosigrist@gmail.com',
          zip_safe=False,
          distclass=BinaryDistribution,
          cmdclass={
              'build_py': CustomBuildPy,
              'egg_info': CustomEggInfo,
              'install_lib': CustomInstallLib,
              'bdist_wheel': CustomBdistWheel,
              'sdist': CustomSdist,
          },
          packages=find_packages(),
          include_package_data=True,
          package_data={'gpboost': ['*.so', '*.dll', '*.dylib']},
          license='Apache-2.0',
          url='https://github.com/fabsig/GPBoost',
          classifiers=['Development Status :: 5 - Production/Stable',
                       'Intended Audience :: Science/Research',
                       'Natural Language :: English',
                       'Operating System :: MacOS',
                       'Operating System :: Microsoft :: Windows',
                       'Operating System :: POSIX',
                       'Operating System :: Unix',
                       'Programming Language :: Python :: 3',
                       'Programming Language :: Python :: 3.7',
                       'Programming Language :: Python :: 3.8',
                       'Programming Language :: Python :: 3.9',
                       'Programming Language :: Python :: 3.10',
                       'Programming Language :: Python :: 3.11',
                       'Programming Language :: Python :: 3.12',
                       'Programming Language :: Python :: 3.13',
                       'Programming Language :: Python :: 3.14',
                       'Topic :: Scientific/Engineering :: Artificial Intelligence'])
