# Pastikan PySpark worker pakai interpreter venv yang sama (Python 3.12 via uv).
# Tanpa ini, worker fork pakai `python3` system (3.13) lalu meledak dengan
# PYTHON_VERSION_MISMATCH. Set di conftest supaya berlaku sebelum SparkSession
# manapun di-build oleh fixture.

import os
import sys

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
