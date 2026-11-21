# @title

from pathlib import Path
import subprocess
import base64
import os

def setup_mvp():
    print("Starting setup ...")

    # 2. Configure repository
    repo_dir = Path("/content/drive/MyDrive/MVP-Project")

    # 5. Change working directory
    os.chdir(repo_dir)
    print(f"Working directory: {repo_dir}")

    # 6. Install dependencies
    print("\nInstalling Python dependencies...")
    subprocess.run(
        ["python", "-m", "pip", "install", "-r", "requirements.txt"],
        check=True
    )
    subprocess.run(
      ["python", "-m", "pip", "install", "torch-geometric"],
      check=True
    )
    # Fix SuperFlex compilation flags for newer PyTorch
    backend = repo_dir / "third_party/superflex/superflex/functional/backend.py"

    source = backend.read_text()

    if "-std=c++17" in source:
        backend.write_text(source.replace("-std=c++17", "-std=c++20"))
        print("✓ Patched SuperFlex to use C++20")
    else:
        print("✓ SuperFlex C++ flags already patched")

    # 7. Install third-party dependencies
    print("\nSetting up SuperFlex and other dependencies...")
    subprocess.run(
        ["bash", "scripts/setup_third_party.sh"],
        check=True
    )


    checkpoint_dir = Path(
        "/content/drive/MyDrive/MVP-Project/checkpoints/superflex"
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    required_files = ["config.yaml", "ckpt.pt"]

    if all((checkpoint_dir / name).exists() for name in required_files):
        print("✓ SuperFlex checkpoint already downloaded")
        print("\n✓ Setup complete!")
        return repo_dir

    print("Downloading SuperFlex checkpoint...")

    subprocess.run(
        ["pip", "install", "-q", "gdown"],
        check=True
    )

    subprocess.run(
        [
            "gdown",
            "--folder",
            "https://drive.google.com/drive/folders/1Ospu8mFz4kEQf5a6pnOOx87z-xWR6kQe",
            "-O",
            str(checkpoint_dir),
        ],
        check=True,
    )

    # Check for required files
    missing = [
        name for name in required_files
        if not (checkpoint_dir / name).exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing checkpoint files: {missing}. "
            f"Check for nested folders in {checkpoint_dir}"
        )

    print("✓ SuperFlex checkpoint downloaded successfully")
    
    print("\n✓ Setup complete!")
    
    return repo_dir

if __name__ == "__main__":
    repo_dir = setup_mvp()

    import torch

    print("\nChecking Colab environment...")
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("✓ Environment setup complete")

print("\n✓ Starting selfcheck ...")

# 8. Run self-check
print("\nRunning self-check...")

env = os.environ.copy()
env["MAX_JOBS"] = "4"

subprocess.run(
    ["python", "scripts/selfcheck.py"],
    cwd=repo_dir,
    env=env,
    check=True
)

print("✓ Self-check passed!")

print("\n✓ Selfcheck complete!")
