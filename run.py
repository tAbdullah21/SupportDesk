"""Run this file in VS Code to install the project locally and open SupportDesk."""

import os
from pathlib import Path
import subprocess
import sys
import venv

if __name__ == "__main__":
    project = Path(__file__).resolve().parent
    os.chdir(project)
    environment = project / ".supportdesk-env"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(environment)
    subprocess.run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check",
         "--prefer-binary", "-r", str(project / "requirements.txt")],
        check=True,
    )
    os.execv(str(python), [str(python), "-m", "streamlit", "run", "app.py"])
