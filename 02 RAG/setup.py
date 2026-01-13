from setuptools import setup, find_packages

setup(
	name="TuEmpresa_chabot",
	version="0.0.1",
	description="Formalización de empresas",
	package_dir={"": "src"},
	packages=find_packages(where="src"),
	include_package_data=True,
)
