#!/usr/bin/env python3
"""
Fix ChromaDB's aggressive telemetry by patching the source code.

Run this after installing/reinstalling dependencies:
    python fix_chromadb_telemetry.py
"""

import sys
from pathlib import Path


def find_posthog_file():
    """Find the posthog.py file in the venv."""
    # Try to find it relative to this script
    venv_path = Path(__file__).parent / ".venv"
    posthog_path = venv_path / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "chromadb" / "telemetry" / "product" / "posthog.py"

    if not posthog_path.exists():
        # Try finding it via sys.path
        for path in sys.path:
            candidate = Path(path) / "chromadb" / "telemetry" / "product" / "posthog.py"
            if candidate.exists():
                return candidate

    return posthog_path if posthog_path.exists() else None


def patch_telemetry(file_path):
    """Patch the telemetry file to disable it."""
    print(f"Patching {file_path}...")

    # Read the file
    content = file_path.read_text()

    # Check if already patched
    if "# Telemetry disabled - do nothing" in content:
        print("✓ Already patched!")
        return True

    # The function to replace
    old_function = '''    def _direct_capture(self, event: ProductTelemetryEvent) -> None:
        try:
            posthog.capture(
                self.user_id,
                event.name,
                {**event.properties, **self.context},
            )
        except Exception as e:
            logger.error(f"Failed to send telemetry event {event.name}: {e}")'''

    new_function = '''    def _direct_capture(self, event: ProductTelemetryEvent) -> None:
        # Telemetry disabled - do nothing
        pass'''

    # Replace
    if old_function in content:
        new_content = content.replace(old_function, new_function)
        file_path.write_text(new_content)
        print("✓ Telemetry successfully disabled!")
        return True
    else:
        print("⚠ Warning: Could not find the function to patch. ChromaDB may have been updated.")
        return False


def main():
    print("ChromaDB Telemetry Disabler")
    print("=" * 50)

    posthog_file = find_posthog_file()

    if not posthog_file:
        print("✗ Error: Could not find chromadb/telemetry/product/posthog.py")
        print("  Make sure chromadb is installed in your venv")
        sys.exit(1)

    success = patch_telemetry(posthog_file)

    if success:
        # Clean up pycache
        pycache = posthog_file.parent / "__pycache__"
        if pycache.exists():
            import shutil
            shutil.rmtree(pycache)
            print("✓ Cleaned __pycache__")

        print("\nDone! ChromaDB telemetry is now disabled.")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
