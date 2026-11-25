"""Las pruebas usan un estado temporal: no leen ni modifican datos/estado.json."""

import os
import tempfile
from pathlib import Path

os.environ["DENNARIA_ESTADO"] = str(Path(tempfile.mkdtemp(prefix="dennaria_test_")) / "estado.json")
