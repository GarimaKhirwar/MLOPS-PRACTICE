# extract the zip data file

from pathlib import Path
import zipfile

# Project root
ROOT = Path(__file__).resolve().parents[2]

# ZIP file location
zip_path = ROOT / "data" / "raw" / "bike+sharing+dataset.zip"

# Extraction destination
extract_dir = ROOT / "data" / "raw"

# Check ZIP existence
if not zip_path.exists():
    raise FileNotFoundError(f"ZIP file not found: {zip_path}")

# Extract
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_dir)

print("Extraction completed successfully!")

# Verify extracted files
for file in extract_dir.rglob("*"):
    if file.is_file():
        print(file.relative_to(ROOT))
