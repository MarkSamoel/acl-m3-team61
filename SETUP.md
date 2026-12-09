# Setup in 2 steps (Windows), ACL M3 Member 1

1. **Unzip** the folder anywhere (preferably not on a nearly full C: drive; it needs about 2 GB with PyTorch).
2. **Double-click `setup.bat`.** It takes 5–15 minutes the first time. Wait for **`SETUP OK - all tests passed`**.

Then, in a terminal opened in this folder:
```
.\run.bat try      type F1 questions and see how they are understood
.\run.bat test     run the tests
.\run.bat tune     tune the embedding thresholds (Phase 3)
```

**If setup says "No suitable Python found"**, install one of these, close the window, and double-click `setup.bat` again:
- **uv** (recommended; it downloads Python 3.12 by itself). Paste into PowerShell:
  `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- or **Python 3.12** from python.org, ticking *Add python.exe to PATH*.

**Other problems:** send the whole setup window text to Amr.

What setup does: creates `.venv` and `.cache` **inside this folder** (nothing is installed globally), installs `requirements-member1.txt`, downloads the small embedding model (~90 MB), and runs the tests. Delete the folder and everything is gone.
