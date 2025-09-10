from setuptools import setup, find_packages

setup(
    name="crmip",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A Python package for Capacitance-Resistance Modeling with Stepwise Fitting and Gentil Fractional Flow",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/crmip",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "scipy>=1.7.0",
        "joblib>=1.0.0",
        "xlsxwriter>=3.0.0"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)