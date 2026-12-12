from setuptools import find_packages, setup
import versioneer

setup(
    name="bayes_hfs",
    version=versioneer.get_version(),
    cmdclass=versioneer.get_cmdclass(),
    description="Bayesian Hyperfine Spectroscopy Models",
    author="Trey V. Wenger",
    author_email="tvwenger@gmail.com",
    packages=find_packages(),
    python_requires=">=3.12, <3.15",
    url="https://github.com/tvwenger/bayes_hfs",
)
