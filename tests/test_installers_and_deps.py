import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _extract_here_string(ps_text: str, var_name: str) -> str:
    m = re.search(rf"\${re.escape(var_name)}\s*=\s*@'\r?\n(.*?)\r?\n'@", ps_text, re.S)
    assert m is not None, f"Could not find here-string ${var_name}"
    return m.group(1)


def test_requirements_includes_httpx_socks_extra():
    req_lines = [
        line.split("#", 1)[0].strip().lower()
        for line in _read("requirements.txt").splitlines()
        if line.split("#", 1)[0].strip()
    ]
    assert any(line.startswith("httpx[socks]") for line in req_lines)


def test_install_ps1_multi_gpu_blackwell_cu128_and_manual_choice():
    ps = _read("install.ps1")

    # Multi-GPU array wrapping via @(& nvidia-smi ...)
    assert "@(& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader" in ps
    assert "@(& nvidia-smi --query-gpu=compute_cap --format=csv,noheader" in ps
    assert "InvariantCulture" in ps
    assert "$maxCc -ge 12.0" in ps
    assert '$CudaVer = "cu128"' in ps

    # Manual cu128 option offered in both NVIDIA-detected and no-GPU branches
    assert "CUDA 12.8 (NVIDIA RTX 50xx / Blackwell)" in ps
    assert ps.count("CUDA 12.8 (NVIDIA RTX 50xx / Blackwell)") >= 2

    # Post-install torch CUDA variant verification + mismatch force-reinstall
    assert "function Test-TorchVariantMatch" in ps
    assert "--force-reinstall torch torchaudio --index-url $TargetTorchIndex" in ps
    assert "import torch; print(torch.__version__)" in ps
    assert "Test-TorchVariantMatch $VerifiedTorch $TargetTorchVariant" in ps


def test_build_release_ps1_multi_gpu_blackwell_cu128_and_torch_verification():
    ps = _read("build_release.ps1")
    bootstrap = _extract_here_string(ps, "Bootstrap")
    start_bat = _extract_here_string(ps, "StartBat")

    # Multi-GPU array wrapping & Blackwell cu128 detection in portable bootstrap
    assert "@(& nvidia-smi --query-gpu=compute_cap --format=csv,noheader" in bootstrap
    assert "InvariantCulture" in bootstrap
    assert "$maxCap -ge 12.0" in bootstrap
    assert '$TargetVariant = "cu128"' in bootstrap
    assert "https://download.pytorch.org/whl/cu128" in bootstrap

    # Torch variant verification and reinstall on mismatch
    assert "function Test-TorchVariantMatch" in bootstrap
    assert "--reinstall torch torchaudio --index-url $Index" in bootstrap
    assert "import torch; print(torch.__version__)" in bootstrap
    assert "Test-TorchVariantMatch $VerifiedTorch $TargetVariant" in bootstrap

    # Generated files written with -Encoding ASCII must contain only ASCII chars
    assert all(ord(ch) < 128 for ch in bootstrap)
    assert all(ord(ch) < 128 for ch in start_bat)


def test_update_bat_ready_marker_guard_and_ascii_safety():
    bat = _read("update.bat")
    bat_lower = bat.lower()

    assert all(ord(ch) < 128 for ch in bat)
    assert 'if not exist ".venv\\.livetranslate-ready"' in bat_lower
    assert "goto run_install" in bat_lower
    assert "import sys, torch, torchaudio" in bat_lower

    # Ready marker check happens before pip install, marker removed before update,
    # and rewritten only after pip check passes.
    guard_pos = bat_lower.index('if not exist ".venv\\.livetranslate-ready"')
    del_pos = bat_lower.index('del /q ".venv\\.livetranslate-ready"')
    req_pos = bat_lower.index("install -r requirements.txt")
    check_pos = bat_lower.index("-m pip check")
    write_pos = bat_lower.rindex('> ".venv\\.livetranslate-ready" echo')
    assert guard_pos < del_pos < req_pos < check_pos < write_pos


def test_installers_handle_powershell_51_stderr_warnings_and_surface_torch_errors():
    """Windows PowerShell 5.1 treats redirected native stderr as terminating errors under Stop."""
    install_ps1 = _read("install.ps1")
    bootstrap = _extract_here_string(_read("build_release.ps1"), "Bootstrap")

    for script in (install_ps1, bootstrap):
        assert "function Invoke-TorchVerify" in script
        assert '$ErrorActionPreference = "Continue"' in script
        assert "System.Management.Automation.ErrorRecord" in script
        assert "vc_redist.x64.exe" in script
        # Must check dist metadata right after torch install and run import torch AFTER requirements.txt
        assert script.index("Get-InstalledDistVersion") < script.index("-r requirements.txt")
        assert script.rindex("Invoke-TorchVerify") > script.index("-r requirements.txt")
