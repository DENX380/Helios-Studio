import math
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(ROOT, "assets")
ICO_PATH = os.path.join(ASSETS_DIR, "helios.ico")
PNG_PATH = os.path.join(ASSETS_DIR, "helios_256.png")


def generate_atom_icon() -> str:
    from PIL import Image, ImageDraw, ImageFilter

    os.makedirs(ASSETS_DIR, exist_ok=True)
    sz = 512
    cx = cy = sz // 2
    base = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)

    draw.rounded_rectangle([20, 20, sz - 20, sz - 20], radius=112, fill=(6, 11, 24, 255), outline=(56, 189, 248, 120), width=6)

    glow = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([cx - 120, cy - 120, cx + 120, cy + 120], fill=(56, 189, 248, 65))
    gd.ellipse([cx - 75, cy - 75, cx + 75, cy + 75], fill=(129, 140, 248, 95))
    glow = glow.filter(ImageFilter.GaussianBlur(36))
    base = Image.alpha_composite(base, glow)

    orbits = [
        (30, (56, 189, 248, 235), (34, 211, 238, 255), 0.35),
        (-30, (129, 140, 248, 235), (167, 139, 250, 255), 2.45),
        (90, (34, 211, 238, 220), (52, 211, 153, 255), 4.2),
    ]
    rx, ry = 186, 72
    for deg, col, e_col, phase in orbits:
        layer = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=col, width=13)
        ex = cx + int(rx * math.cos(phase))
        ey = cy + int(ry * math.sin(phase))
        ld.ellipse([ex - 18, ey - 18, ex + 18, ey + 18], fill=e_col)
        ld.ellipse([ex - 8, ey - 8, ex + 8, ey + 8], fill=(240, 249, 255, 255))
        rotated = layer.rotate(deg, resample=Image.Resampling.BICUBIC, center=(cx, cy))
        halo = rotated.filter(ImageFilter.GaussianBlur(8))
        base = Image.alpha_composite(base, halo)
        base = Image.alpha_composite(base, rotated)

    core = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    cd = ImageDraw.Draw(core)
    cd.ellipse([cx - 56, cy - 56, cx + 56, cy + 56], fill=(56, 189, 248, 230))
    cd.ellipse([cx - 38, cy - 38, cx + 38, cy + 38], fill=(125, 211, 252, 255))
    cd.ellipse([cx - 21, cy - 21, cx + 21, cy + 21], fill=(240, 249, 255, 255))
    core_halo = core.filter(ImageFilter.GaussianBlur(14))
    base = Image.alpha_composite(base, core_halo)
    base = Image.alpha_composite(base, core)

    base.resize((256, 256), Image.Resampling.LANCZOS).save(PNG_PATH)
    base.save(ICO_PATH, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return ICO_PATH


def build_exe() -> None:
    ico = generate_atom_icon()
    print("ICON_READY:", ico)

    excludes = [
        "torch",
        "torchvision",
        "torchaudio",
        "transformers",
        "peft",
        "bitsandbytes",
        "accelerate",
        "datasets",
        "safetensors",
        "tokenizers",
        "huggingface_hub",
        "scipy",
        "numpy",
        "pandas",
        "matplotlib",
        "sklearn",
        "cv2",
        "PIL",
        "sympy",
        "triton",
        "onnx",
        "onnxruntime",
        "gradio",
        "tensorboard",
        "nltk",
        "spacy",
        "jupyter",
        "IPython",
        "pytest",
        "tkinter",
        "matplotlib.tests",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DExtras",
        "PySide6.QtCharts",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtSql",
        "PySide6.QtBluetooth",
        "PySide6.QtSensors",
        "PySide6.QtVirtualKeyboard",
        "PySide6.QtDataVisualization",
        "PySide6.QtGraphs",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
    ]

    hidden = [
        "server",
        "backend",
        "backend.access_policy",
        "backend.agent_engine",
        "backend.auto_optimizer",
        "backend.big_models_engine",
        "backend.config",
        "backend.dataset_studio",
        "backend.docker_manager",
        "backend.eval_matrix",
        "backend.event_bus",
        "backend.hardware_advisor",
        "backend.imatrix_manager",
        "backend.lab_bridge",
        "backend.mcp_manager",
        "backend.media_hub",
        "backend.model_topology",
        "backend.providers",
        "backend.storage",
        "backend.unlearn_engine",
        "backend.workspace_tools",
        "uvicorn.logging",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.loops.asyncio",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.protocols.websockets",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan",
        "uvicorn.lifespan.on",
        "uvicorn.lifespan.off",
        "anyio._backends._asyncio",
        "multipart",
        "python_multipart",
        "httpx",
        "httpcore",
        "h11",
        "psutil",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebChannel",
        "PySide6.QtNetwork",
        "PySide6.QtPrintSupport",
    ]

    dist_dir = os.path.join(ROOT, "dist")
    dist_exe = os.path.join(dist_dir, "HELIOS_Studio.exe")
    if os.path.isfile(dist_exe):
        try:
            with open(dist_exe, "ab"):
                pass
        except PermissionError:
            dist_dir = os.path.join(ROOT, "dist_stage")
            os.makedirs(dist_dir, exist_ok=True)
            dist_exe = os.path.join(dist_dir, "HELIOS_Studio.exe")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--windowed",
        "--distpath",
        dist_dir,
        "--name",
        "HELIOS_Studio",
        "--icon",
        ico,
        "--add-data",
        f"{os.path.join(ROOT, 'frontend')};frontend",
        "--add-data",
        f"{ASSETS_DIR};assets",
        "--add-data",
        f"{os.path.join(ROOT, 'backend', 'optimizer_worker.py')};backend",
        "--add-data",
        f"{os.path.join(ROOT, 'backend', 'unlearn_worker.py')};backend",
    ]
    if "--clean" in sys.argv:
        cmd.append("--clean")
    for ex in excludes:
        cmd += ["--exclude-module", ex]
    for hi in hidden:
        cmd += ["--hidden-import", hi]
    cmd.append(os.path.join(ROOT, "desktop_app.py"))

    print("BUILDING_EXE...")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    root_exe = os.path.join(ROOT, "HELIOS_Studio.exe")
    if os.path.isfile(dist_exe):
        size_mb = round(os.path.getsize(dist_exe) / (1024 * 1024), 1)
        try:
            shutil.copy2(dist_exe, root_exe)
            print(f"BUILD_SUCCESS: {root_exe} ({size_mb} MB)")
        except PermissionError:
            print(f"BUILD_SUCCESS_DIST_ONLY: {dist_exe} ({size_mb} MB)")


if __name__ == "__main__":
    if "--icon-only" in sys.argv:
        print(generate_atom_icon())
    else:
        build_exe()
