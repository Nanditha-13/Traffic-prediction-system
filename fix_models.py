"""
Fix Models Script
Replaces the broken models.py with the fixed version
"""

import shutil
from pathlib import Path

def fix_models():
    """Replace broken models.py with fixed version"""
    print("🔧 FIXING ML MODELS")
    print("="*40)
    
    # Check if fixed version exists
    if not Path("models_fixed.py").exists():
        print("❌ models_fixed.py not found!")
        return False
    
    # Backup original models.py
    if Path("models.py").exists():
        shutil.copy("models.py", "models_backup.py")
        print("✅ Backed up original models.py as models_backup.py")
    
    # Replace with fixed version
    shutil.copy("models_fixed.py", "models.py")
    print("✅ Replaced models.py with fixed version")
    
    print("\n🎉 MODELS FIXED!")
    print("Now run: python diagnose_models.py")
    
    return True

if __name__ == "__main__":
    fix_models()
