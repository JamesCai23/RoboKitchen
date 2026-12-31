"""Install the root task directory as package data, including in wheels."""
from setuptools import find_packages, setup

setup(packages=find_packages("src") + ["robokitchen.tasks"])
