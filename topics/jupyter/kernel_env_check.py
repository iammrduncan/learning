# kernel_env_check.py
# Isolates why `!pip install` targets shell PATH and triggers ModuleNotFoundError
# inside an active Jupyter kernel, why `%pip install` succeeds via sys.executable,
# and why upgrading an already-imported package still requires a Kernel Restart.
import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def make_env_tree(root: Path, name: str) -> dict[str, Path]:
    """Create a realistic minimal bin/ + site-packages/ environment layout."""
    env_dir = root / name
    bin_dir = env_dir / "bin"
    site_dir = env_dir / "site-packages"
    bin_dir.mkdir(parents=True)
    site_dir.mkdir(parents=True)
    for exe in ("python", "pip"):
        p = bin_dir / exe
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        os.chmod(p, 0o755)
    return {"env": env_dir, "bin": bin_dir, "site": site_dir, "python": bin_dir / "python", "pip": bin_dir / "pip"}


def install_demo_pkg(site_dir: Path, version: str) -> Path:
    """Write a real importable Python module into a target site-packages folder."""
    pkg = site_dir / "demo_pkg.py"
    pkg.write_text(f'VERSION = "{version}"\n', encoding="utf-8")
    return pkg


def kernel_import(mod_name: str, kernel_sys_path: list[str], kernel_sys_modules: dict):
    """Simulate Python's real import lookup: check sys.modules first, then sys.path."""
    if mod_name in kernel_sys_modules:
        return kernel_sys_modules[mod_name], "cache(sys.modules)"
    importlib.invalidate_caches()
    spec = importlib.machinery.PathFinder.find_spec(mod_name, kernel_sys_path)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"No module named '{mod_name}'")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kernel_sys_modules[mod_name] = mod
    return mod, "disk(site-packages)"


def redact(path_obj: Path | str, root: Path) -> str:
    return str(path_obj).replace(str(root), "<SANDBOX>")


if __name__ == "__main__":
    print("=== HOST PYTHON INTERPRETER (THIS MACHINE) ===")
    print(f"python_version : {sys.version.split()[0]}")
    print(f"sys.executable : {sys.executable}")
    print(f"sys.prefix     : {sys.prefix}")

    with tempfile.TemporaryDirectory(prefix="jupyter_env_") as tmp:
        root = Path(tmp)
        sys_env = make_env_tree(root, "system_env")
        proj_env = make_env_tree(root, "project_venv")

        # Kernelspec pins Jupyter to project_venv's Python binary
        kernelspec = {
            "argv": [
                redact(proj_env["python"], root),
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "Python 3 (project_venv)",
            "language": "python",
        }
        # Shell PATH puts system_env ahead of project_venv (common when jupyter starts globally)
        shell_path = f"{sys_env['bin']}{os.pathsep}{proj_env['bin']}"
        kernel_sys_path = [str(proj_env["site"])]
        kernel_sys_modules: dict = {}

        print("\n=== PART 1: KERNELSPEC (kernel.json) VS SHELL PATH ===")
        print(json.dumps(kernelspec, indent=2))
        print(f"Active kernel sys.executable : {redact(proj_env['python'], root)}")
        print(f"Shell PATH order             : {redact(shell_path, root)}")

        print("\n=== PART 2: !pip (SHELL PATH) VS %pip (KERNEL sys.executable) ===")
        bang_pip = shutil.which("pip", path=shell_path)
        assert bang_pip is not None
        bang_site = Path(bang_pip).parent.parent / "site-packages"
        installed_bang = install_demo_pkg(bang_site, "1.0.0")
        print(f"!pip resolved via PATH       : {redact(bang_pip, root)}")
        print(f"  wrote package to           : {redact(installed_bang, root)}")
        try:
            kernel_import("demo_pkg", kernel_sys_path, kernel_sys_modules)
        except ModuleNotFoundError as exc:
            print(f"  kernel import demo_pkg     : FAILED -> ModuleNotFoundError: {exc}")

        magic_target = proj_env["python"]
        magic_site = proj_env["site"]
        installed_magic = install_demo_pkg(magic_site, "1.0.0")
        print(f"%pip targets sys.executable  : {redact(magic_target, root)} -m pip")
        print(f"  wrote package to           : {redact(installed_magic, root)}")
        mod, src = kernel_import("demo_pkg", kernel_sys_path, kernel_sys_modules)
        print(f"  kernel import demo_pkg     : OK -> VERSION={mod.VERSION} (from {src})")

        print("\n=== PART 3: UPGRADE IN PLACE & STALE sys.modules CACHE ===")
        install_demo_pkg(magic_site, "2.0.0")
        mod_stale, src_stale = kernel_import("demo_pkg", kernel_sys_path, kernel_sys_modules)
        print(f"Disk upgraded to 2.0.0, same kernel import : VERSION={mod_stale.VERSION} (from {src_stale})")
        kernel_sys_modules.clear()  # Restart Kernel wipes live RAM & sys.modules
        mod_fresh, src_fresh = kernel_import("demo_pkg", kernel_sys_path, kernel_sys_modules)
        print(f"After Restart Kernel, fresh import         : VERSION={mod_fresh.VERSION} (from {src_fresh})")
