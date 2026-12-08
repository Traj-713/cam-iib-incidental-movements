import joblib
import os

def load_decoder_package(file_path):
    """
    Loads the decoder package and returns individual components.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Model file not found: {file_path}")
        
    print(f"Loading decoder from: {file_path}")
    package = joblib.load(file_path)
    
    # Unpack using keys
    model = package["model"]
    scaler_x = package["scaler_x"]
    scaler_y = package["scaler_y"]
    body_mask = package["body_mask"]
    feat_mask = package["feature_mask"]
    
    print(f"Model loaded! (Created on: {package.get('timestamp', 'Unknown')})")
    
    return model, scaler_x, scaler_y, body_mask, feat_mask


import glob

def load_batch_session(session_folder_path):
    """
    Loads ALL decoder models found in a specific session folder.
    Returns a dictionary: { "Head": package, "Arms": package, ... }
    """
    if not os.path.exists(session_folder_path):
        raise FileNotFoundError(f"Session folder not found: {session_folder_path}")

    print(f"--- Loading Batch Session from: {session_folder_path} ---")
    
    # Find all .pkl files in the folder
    search_path = os.path.join(session_folder_path, "*.pkl")
    model_files = glob.glob(search_path)
    
    if not model_files:
        print("WARNING: No models found in this folder!")
        return {}

    loaded_models = {}

    for file_path in model_files:
        try:
            # Load the single package
            package = joblib.load(file_path)
            
            # We saved the name inside the package, so we can use it as the key
            model_name = package.get("name", "Unknown")
            
            loaded_models[model_name] = package
            print(f"   -> Loaded: {model_name}")
            
        except Exception as e:
            print(f"   X Failed to load {file_path}: {e}")

    sorted_models = dict(sorted(loaded_models.items()))

    print(f"--- Successfully loaded {len(sorted_models)} models ---")
    return sorted_models

# --- USAGE EXAMPLE ---
# model, sx, sy, b_mask, f_mask = load_decoder_package("decoders/models/decoder_package_2023-10-27_15-30-00.pkl")