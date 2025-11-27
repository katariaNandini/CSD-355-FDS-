"""
Quick test script to verify all dependencies are installed correctly.
"""
import sys

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")
    
    try:
        import numpy
        print(f"✓ numpy {numpy.__version__}")
    except ImportError as e:
        print(f"✗ numpy not found: {e}")
        return False
    
    try:
        import pandas
        print(f"✓ pandas {pandas.__version__}")
    except ImportError as e:
        print(f"✗ pandas not found: {e}")
        return False
    
    try:
        import matplotlib
        print(f"✓ matplotlib {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ matplotlib not found: {e}")
        return False
    
    try:
        import seaborn
        print(f"✓ seaborn {seaborn.__version__}")
    except ImportError as e:
        print(f"✗ seaborn not found: {e}")
        return False
    
    try:
        import sklearn
        print(f"✓ scikit-learn {sklearn.__version__}")
    except ImportError as e:
        print(f"✗ scikit-learn not found: {e}")
        return False
    
    try:
        import scipy
        print(f"✓ scipy {scipy.__version__}")
    except ImportError as e:
        print(f"✗ scipy not found: {e}")
        return False
    
    try:
        import tensorflow as tf
        print(f"✓ tensorflow {tf.__version__}")
        
        # Test Keras import
        try:
            from tensorflow import keras
            print(f"  ✓ keras available via tensorflow")
        except ImportError:
            try:
                import keras
                print(f"  ✓ keras {keras.__version__}")
            except ImportError:
                print(f"  ✗ keras not found")
                return False
    except ImportError as e:
        print(f"✗ tensorflow not found: {e}")
        return False
    
    print("\nAll imports successful!")
    return True

def test_data_files():
    """Test that data files exist."""
    from pathlib import Path
    
    print("\nTesting data files...")
    project_root = Path(__file__).parent
    
    # Check data directory
    data_dir = project_root / "data"
    if not data_dir.exists():
        print(f"✗ Data directory not found: {data_dir}")
        return False
    print(f"✓ Data directory exists: {data_dir}")
    
    # Check numbered CSV files in Dimensionality Reduction folder
    dim_reduction_dir = project_root / "Dimensionality Reduction"
    missing_files = []
    for i in range(1, 9):
        csv_file = dim_reduction_dir / f"{i}.benign.csv"
        if not csv_file.exists():
            missing_files.append(str(csv_file))
    
    if missing_files:
        print(f"✗ Missing CSV files:")
        for f in missing_files:
            print(f"    - {f}")
        print("\n  Run: python prepare_data.py")
        return False
    
    print(f"✓ All required CSV files found in {dim_reduction_dir}")
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("Anomaly Detection Project - Setup Test")
    print("=" * 60)
    
    imports_ok = test_imports()
    data_ok = test_data_files()
    
    print("\n" + "=" * 60)
    if imports_ok and data_ok:
        print("✓ All tests passed! Project is ready to run.")
    else:
        print("✗ Some tests failed. Please fix the issues above.")
        sys.exit(1)
    print("=" * 60)

