import setuptools

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setuptools.setup(
    name="t-care",
    version="1.0.0",
    description="T-CARE: Temporal Chain-Aware Routing and Expansion for Medical Consultation LLMs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    package_dir={"": "src"},
    packages=setuptools.find_packages("src"),
    python_requires=">=3.10",
    package_data={"hipporag": ["prompts/dspy_prompts/*.json"]},
    include_package_data=True,
)
