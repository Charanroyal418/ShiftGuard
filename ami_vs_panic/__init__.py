"""AMI vs. Panic Attack research dataset acquisition, audit, compatibility, and safety-gated evaluation."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AMI_PANIC_DATA_DIR = PROJECT_ROOT / "data" / "ami_vs_panic"
AMI_PANIC_RAW_DIR = AMI_PANIC_DATA_DIR / "raw"
AMI_PANIC_PROCESSED_DIR = AMI_PANIC_DATA_DIR / "processed"
AMI_PANIC_DOCS_DIR = AMI_PANIC_DATA_DIR / "docs"
AMI_PANIC_VALIDATION_DIR = AMI_PANIC_DATA_DIR / "validation"
