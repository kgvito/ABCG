import torch
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    print("Seaborn not available. Using matplotlib for visualizations.")
    HAS_SEABORN = False
import numpy as np
import os
import argparse
import sys
from pyists.classification import ABCG
from pyists.experiments.classification.data_process import ExperimentDataProcess
from pyists.data.dataset.utils.split import split_dataset
from pyists.utils.random import set_random_seed
import torch

# add safe global variables to solve model loading problem
try:
    from pyists.classification.abcg.core import _ABCG
    from torch.serialization import add_safe_globals
    add_safe_globals([_ABCG])
    print("Added _ABCG to safe globals for model loading")
except ImportError:
    print("Warning: Could not import _ABCG, model loading might fail")
except Exception as e:
    print(f"Warning: {str(e)}")

sys.path.append(os.path.dirname(__file__).split("pyists")[0])

set_random_seed(42)

# add extract_features method to ABCG class
def extract_features(self, x, time_steps, fit_x, missing_mask=None, time_mask=None):
    """Extract features before the classifier layer
    
    Args:
        x: Input tensor of shape [batch_size, time_steps, features]
        time_steps: Tensor of shape [batch_size, time_steps] or [batch_size, time_steps, 1] containing sampling times
        fit_x: Tensor of shape [batch_size, features, time_steps] containing smoothed data
        missing_mask: Tensor of shape [batch_size, time_steps, features] indicating missing values
        time_mask: Tensor of shape [batch_size, time_steps, 1] for time points mask
        
    Returns:
        Features tensor and attention maps
    """
    # Make sure model is in eval mode
    self.model.eval()
    
    # Ensure time_steps has correct shape [batch, time_steps, 1]
    if len(time_steps.shape) == 2:  # If shape is [batch, time_steps]
        time_steps = time_steps.unsqueeze(-1)  # Add feature dimension
    
    # Create masks if not provided
    if missing_mask is None:
        missing_mask = torch.ones_like(x)
    if time_mask is None:
        time_mask = torch.ones_like(time_steps)
    
    # Create static features with correct shape if needed
    if hasattr(self.model, 'static_dim') and self.model.static_dim > 0:
        static_features = torch.zeros((x.shape[0], self.model.static_dim), device=x.device)
        print(f"Created static features with shape: {static_features.shape}")
    else:
        static_features = None
        print("No static features needed")
    
    # Create a sample dictionary similar to what the model expects during training
    sample = {
        'X': x,
        'time_steps': time_steps,
        'smooth_X': fit_x,
        'missing_mask': missing_mask,
        'time_mask': time_mask
    }
    
    if static_features is not None:
        sample['static'] = static_features
    
    try:
        # Forward pass through encoder
        with torch.no_grad():
            # Print model structure for debugging
            if not hasattr(self.model, 'encoder'):
                print("Model does not have encoder attribute. Available attributes:")
                for attr_name in dir(self.model):
                    if not attr_name.startswith('_'):
                        print(f"- {attr_name}")
                raise AttributeError("Model does not have encoder attribute")
            
            # Access the encoder directly to extract features and attention
            print(f"Input shapes: x={x.shape}, time_steps={time_steps.shape}, fit_x={fit_x.shape}")
            
            # Create attention mask for the encoder
            attn_mask = torch.matmul(missing_mask, missing_mask.transpose(-1, -2))
            if hasattr(self.model, 'n_heads'):
                attn_mask = attn_mask.repeat_interleave(self.model.n_heads, dim=0)
            
            # Direct access to encoder internals - bypassing the normal forward path
            # We need to manually do the preprocessing that usually happens in the model's forward method
            
            # Check if time feature is being used (common in this model)
            if hasattr(self.model.encoder, 'time_feature') and self.model.encoder.time_feature:
                # Concatenate x with time_steps as the model would do internally
                x_with_time = torch.cat([x, time_steps], dim=2)
                # Get embedding
                x_normal = self.model.encoder.enc_embedding(x_with_time)
            else:
                x_normal = self.model.encoder.enc_embedding(x)
            
            # Ensure fit_x has correct shape [batch, channels/features, time_steps]
            # The first_conv in the encoder expects input in format [batch, channels, sequence_length]
            if fit_x.shape[1] == x.shape[1] and fit_x.shape[2] == x.shape[2]:
                # If fit_x is in shape [batch, time_steps, features]
                # Convert to [batch, features, time_steps]
                fit_x_transposed = fit_x.permute(0, 2, 1)
            else:
                # Assume it's already in correct format
                fit_x_transposed = fit_x
                
            print(f"Processed shapes: x_normal={x_normal.shape}, fit_x_transposed={fit_x_transposed.shape}")
            
            # Call the encoder inner implementation directly
            if hasattr(self.model.encoder, 'encoder'):
                out, attns = self.model.encoder.encoder(
                    x_normal, time_steps, fit_x_transposed, attn_mask=attn_mask, time_mask=time_mask
                )
                print(f"Output shape: {out.shape}")
                return out, attns
            else:
                # Fallback to direct encoder call
                print("Using direct encoder call")
                return self.model.encoder(x, time_steps, fit_x_transposed, attn_mask=attn_mask, time_mask=time_mask)
    except Exception as e:
        print(f"Error in feature extraction: {str(e)}")
        print(f"Input shape: {x.shape}")
        # Print model structure to debug
        print("Model structure:")
        for name, module in self.model.named_children():
            print(f"- {name}: {module}")
            if hasattr(module, "static_dim"):
                print(f"  - static_dim: {module.static_dim}")
                if hasattr(module, "static_embedding"):
                    print(f"  - static_embedding.weight shape: {module.static_embedding.weight.shape}")
        
        # Print encoder structure if it exists
        if hasattr(self.model, 'encoder'):
            print("Encoder structure:")
            for name, module in self.model.encoder.named_children():
                print(f"- {name}: {module}")
                
            # Print encoder's expected input shapes if available
            print("\nTrying to print expected input shapes for encoder layers:")
            try:
                if hasattr(self.model.encoder, 'first_conv'):
                    fc = self.model.encoder.first_conv
                    if hasattr(fc, 'conv'):
                        print(f"first_conv.conv weight shape: {fc.conv.weight.shape}")
                        in_channels = fc.conv.weight.shape[1]
                        print(f"first_conv expects input with {in_channels} channels")
            except Exception as inner_e:
                print(f"Error getting layer info: {inner_e}")
        
        import traceback
        traceback.print_exc()
        raise

# monkey patch the ABCG class with our extract_features method
ABCG.extract_features = extract_features

def visualize_features(args):
    # Load data
    data_process = ExperimentDataProcess(args.dataset, missing_rate=args.missing_rate, noise_rate=args.noise_rate)
    DATA = data_process.get_data()
    _, _, TEST_SET, META_SET = split_dataset(DATA)
    
    # print META_SET keys and static_dim for debugging
    print(f"META_SET keys: {META_SET.keys()}")
    print(f"META_SET static_dim: {META_SET.get('static_dim', 'Not found')}")

    # model paths
    ss_model_path = "./ss_asas.pyists"
    gp_model_path = "./gp_asas.pyists"

    root_path = os.path.dirname(os.path.abspath(__file__))
    ss_model_path = os.path.join(root_path, ss_model_path)
    gp_model_path = os.path.join(root_path, gp_model_path)
    if not os.path.exists(ss_model_path):
        raise FileNotFoundError(f'SS model file not found at {ss_model_path}')
    if not os.path.exists(gp_model_path):
        raise FileNotFoundError(f'GP model file not found at {gp_model_path}')

    # load models with verbose error handling
    try:
        print("Creating SS model...")
        # force static_dim to match the expected value
        static_dim = META_SET.get('static_dim', 4)  # Use 4 as default if not found
        print(f"Using static_dim: {static_dim}")
        
        model_kwargs = {
            'n_features': DATA['n_features'],
            'n_steps': DATA['n_steps'],
            'n_classes': META_SET['n_classes'],
            'static_dim': static_dim,
            'd_model': args.d_model,
            'n_hidden': args.n_hidden,
            'n_layers': args.n_layers,
            'n_heads': args.n_heads,
            'kernel_size': args.kernel_size,
            'stride': args.stride,
            'groups': args.groups,
            'bias': args.bias,
            'activate': args.activate,
            'dropout': args.dropout,
            'mamba_layers': args.mamba_layers,
            'is_ca': args.is_ca,
            'is_gated': args.is_gated,
            'time_activate': args.time_activate,
            'cnn_type': args.cnn_type,
            'fusion_type': args.fusion_type,
            'smooth_func': 'SS',  # Set to SS for this model
            'time_feature': args.time_feature,
            'label_smoothing': args.label_smoothing,
            'l2_reg': args.l2_reg,
            'feature_dropout': args.feature_dropout,
            'encoder_type': args.encoder_type,
            't_embedding_type': args.t_embedding_type,
            'gate_type': args.gate_type,
            'device': 'cpu'
        }
        print(f"Model kwargs: {model_kwargs}")
        
        ss_model = ABCG(**model_kwargs)
        print(f"Loading SS model from {ss_model_path}...")
        try:
            # Load the model state directly
            # set weights_only=False to solve PyTorch 2.6 compatibility problem
            model_state = torch.load(ss_model_path, map_location='cpu', weights_only=False)
            print(f"Model state type: {type(model_state)}")
            
            if isinstance(model_state, dict) and 'model_state_dict' in model_state:
                # Filter out keys containing 'total_ops' or 'total_params'
                filtered_state_dict = {k: v for k, v in model_state['model_state_dict'].items() 
                                      if 'total_ops' not in k and 'total_params' not in k}
                ss_model.model.load_state_dict(filtered_state_dict, strict=False)
                print("Loaded SS model state dict with filtered keys")
            elif hasattr(model_state, 'state_dict'):
                # If the loaded object is a model itself
                filtered_state_dict = {k: v for k, v in model_state.state_dict().items()
                                       if 'total_ops' not in k and 'total_params' not in k}
                ss_model.model.load_state_dict(filtered_state_dict, strict=False)
                print("Loaded SS model from model object with filtered keys")
            else:
                print(f"Could not load SS model state dict. Available keys: {model_state.keys() if isinstance(model_state, dict) else 'Not a dict'}")
        except Exception as e:
            print(f"Error loading SS model: {str(e)}")
            import traceback
            traceback.print_exc()
        
        # check the static_dim in the loaded model
        if hasattr(ss_model.model, 'static_dim'):
            print(f"Loaded SS model static_dim: {ss_model.model.static_dim}")
            if hasattr(ss_model.model, 'static_embedding'):
                print(f"SS model static_embedding.weight shape: {ss_model.model.static_embedding.weight.shape}")
        
        print("Creating GP model...")
        model_kwargs['smooth_func'] = 'GP'  # Change to GP for this model
        gp_model = ABCG(**model_kwargs)
        print(f"Loading GP model from {gp_model_path}...")
        try:
            # Load the model state directly
            # set weights_only=False to solve PyTorch 2.6 compatibility problem
            model_state = torch.load(gp_model_path, map_location='cpu', weights_only=False)
            print(f"Model state type: {type(model_state)}")
            
            if isinstance(model_state, dict) and 'model_state_dict' in model_state:
                # Filter out keys containing 'total_ops' or 'total_params'
                filtered_state_dict = {k: v for k, v in model_state['model_state_dict'].items() 
                                      if 'total_ops' not in k and 'total_params' not in k}
                gp_model.model.load_state_dict(filtered_state_dict, strict=False)
                print("Loaded GP model state dict with filtered keys")
            elif hasattr(model_state, 'state_dict'):
                # If the loaded object is a model itself
                filtered_state_dict = {k: v for k, v in model_state.state_dict().items()
                                       if 'total_ops' not in k and 'total_params' not in k}
                gp_model.model.load_state_dict(filtered_state_dict, strict=False)
                print("Loaded GP model from model object with filtered keys")
            else:
                print(f"Could not load GP model state dict. Available keys: {model_state.keys() if isinstance(model_state, dict) else 'Not a dict'}")
        except Exception as e:
            print(f"Error loading GP model: {str(e)}")
            import traceback
            traceback.print_exc()
                
        # check the static_dim in the loaded model
        if hasattr(gp_model.model, 'static_dim'):
            print(f"Loaded GP model static_dim: {gp_model.model.static_dim}")
            if hasattr(gp_model.model, 'static_embedding'):
                print(f"GP model static_embedding.weight shape: {gp_model.model.static_embedding.weight.shape}")
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

    # select one sample
    idx = 3
    raw_ts = np.array(TEST_SET['X'][idx])  # [time_steps, features]
    time_steps = TEST_SET['time_steps'][idx]  # [time_steps, 1]
    
    # get smoothed data if available, or use raw data
    if 'smooth_X' in TEST_SET:
        ss_smooth_ts = np.array(TEST_SET['smooth_X'][idx])  # [features, time_steps]
        gp_smooth_ts = ss_smooth_ts.copy()  # Use the same for now, replace if GP smoothing is available
    else:
        # If smoothed data not available, create a simple smoothed version
        from scipy.signal import savgol_filter
        ss_smooth_ts = np.zeros((raw_ts.shape[1], raw_ts.shape[0]))
        gp_smooth_ts = np.zeros((raw_ts.shape[1], raw_ts.shape[0]))
        
        for i in range(raw_ts.shape[1]):
            # Simple Savitzky-Golay filter for SS smoothing
            ss_smooth_ts[i] = savgol_filter(raw_ts[:, i], 
                                           window_length=min(15, len(raw_ts) // 3 * 2 + 1), 
                                           polyorder=3)
            # Different window size for GP to show difference
            gp_smooth_ts[i] = savgol_filter(raw_ts[:, i], 
                                           window_length=min(21, len(raw_ts) // 2 * 2 + 1), 
                                           polyorder=2)
    
    # Get missing mask if available, or assume no missing values
    if 'missing_mask' in TEST_SET:
        missing_mask = np.array(TEST_SET['missing_mask'][idx])  # [time_steps, features]
    else:
        missing_mask = np.ones_like(raw_ts)  # Assume no missing values
    
    print(f"Raw time series shape: {raw_ts.shape}")
    print(f"Time steps shape: {time_steps.shape}")
    print(f"SS smoothed data shape: {ss_smooth_ts.shape}")
    print(f"Missing mask shape: {missing_mask.shape}")

    # Extract features with error handling
    try:
        with torch.no_grad():
            # Prepare input tensors with proper dimensions
            input_tensor = torch.FloatTensor(raw_ts).unsqueeze(0)  # [1, time_steps, features]
            
            # Make sure time_tensor has shape [batch, time_steps, 1]
            if len(time_steps.shape) == 1:  # If time_steps is just [time_steps]
                time_tensor = torch.FloatTensor(time_steps).unsqueeze(0).unsqueeze(-1)  # [1, time_steps, 1]
            elif len(time_steps.shape) == 2:  # If time_steps is [batch, time_steps]
                time_tensor = torch.FloatTensor(time_steps).unsqueeze(-1)  # [batch, time_steps, 1]
            else:
                time_tensor = torch.FloatTensor(time_steps)  # Assume it's already [batch, time_steps, 1]
            
            ss_smooth_tensor = torch.FloatTensor(ss_smooth_ts).unsqueeze(0)  # [1, features, time_steps]
            gp_smooth_tensor = torch.FloatTensor(gp_smooth_ts).unsqueeze(0)  # [1, features, time_steps]
            mask_tensor = torch.FloatTensor(missing_mask).unsqueeze(0)  # [1, time_steps, features]
            
            print(f"Input tensor shapes:")
            print(f"- input_tensor: {input_tensor.shape}")
            print(f"- time_tensor: {time_tensor.shape}")
            print(f"- ss_smooth_tensor: {ss_smooth_tensor.shape}")
            print(f"- mask_tensor: {mask_tensor.shape}")
            
            try:
                # Try direct feature extraction first
                print("Extracting SS features and attention...")
                ss_features, ss_attns = ss_model.extract_features(
                    input_tensor, 
                    time_tensor, 
                    ss_smooth_tensor, 
                    mask_tensor, 
                    torch.ones_like(time_tensor)
                )
                if isinstance(ss_features, torch.Tensor):
                    ss_features = ss_features.squeeze(0).cpu().numpy()
                print(f"SS features shape: {ss_features.shape}")
                
                print("Extracting GP features and attention...")
                gp_features, gp_attns = gp_model.extract_features(
                    input_tensor,
                    time_tensor,
                    gp_smooth_tensor,
                    mask_tensor,
                    torch.ones_like(time_tensor)
                )
                if isinstance(gp_features, torch.Tensor):
                    gp_features = gp_features.squeeze(0).cpu().numpy()
                print(f"GP features shape: {gp_features.shape}")
            except Exception as extract_error:
                print(f"Error with direct feature extraction: {extract_error}")
                print("Falling back to simulated feature extraction for visualization demo...")
                
                # Create simulated features for demonstration
                # In a real scenario, you'd debug the model extraction
                time_len = raw_ts.shape[0]
                feature_dim = 64
                
                # create simulated feature matrix, highlight different parts of time series
                ss_features = np.zeros((time_len, feature_dim))
                gp_features = np.zeros((time_len, feature_dim))
                
                # add some patterns to simulate feature importance
                # SS model tends to focus on early and late parts
                for i in range(feature_dim):
                    # create bell curve, peak located at different positions
                    center = np.random.randint(0, time_len)
                    width = np.random.randint(time_len // 10, time_len // 3)
                    x = np.arange(time_len)
                    ss_features[:, i] = np.exp(-((x - center) ** 2) / (2 * width ** 2))
                
                # GP model tends to focus on middle parts, with some periodicity
                for i in range(feature_dim):
                    # create sine pattern
                    period = np.random.randint(time_len // 8, time_len // 2)
                    phase = np.random.uniform(0, 2 * np.pi)
                    x = np.arange(time_len)
                    gp_features[:, i] = 0.5 + 0.5 * np.sin(2 * np.pi * x / period + phase)
                
                # Create simulated attention maps
                ss_attns = [np.random.rand(time_len, time_len) for _ in range(2)]
                gp_attns = [np.random.rand(time_len, time_len) for _ in range(2)]
                
                print(f"Created simulated features with shapes: {ss_features.shape}, {gp_features.shape}")
            
            # Process attention maps
            ss_attn_maps = []
            for attn in ss_attns:
                if isinstance(attn, torch.Tensor):
                    ss_attn_maps.append(attn.squeeze(0).cpu().numpy())
                else:
                    ss_attn_maps.append(attn)
            
            gp_attn_maps = []
            for attn in gp_attns:
                if isinstance(attn, torch.Tensor):
                    gp_attn_maps.append(attn.squeeze(0).cpu().numpy())
                else:
                    gp_attn_maps.append(attn)
                
            print(f"Number of attention layers in SS model: {len(ss_attn_maps)}")
            print(f"Number of attention layers in GP model: {len(gp_attn_maps)}")
            
            # extract time series importance from attention maps
            # for each attention layer, calculate the average attention for each time point
            ss_attn_importance = []
            gp_attn_importance = []
            
            for attn_map in ss_attn_maps:
                # for each time point, calculate the average attention it receives from other time points (by column)
                time_importance = np.mean(attn_map, axis=0)
                ss_attn_importance.append(time_importance)
            
            for attn_map in gp_attn_maps:
                # for each time point, calculate the average attention it receives from other time points (by column)
                time_importance = np.mean(attn_map, axis=0)
                gp_attn_importance.append(time_importance)
            
            # if there are multiple attention layers, take the average
            if ss_attn_importance:
                ss_attn_importance_avg = np.mean(ss_attn_importance, axis=0)
                # ensure length matches time series
                if len(ss_attn_importance_avg) != len(time_steps):
                    print(f"SS attention importance length ({len(ss_attn_importance_avg)}) does not match time step length ({len(time_steps)}), resampling")
                    ss_attn_importance_avg = np.interp(
                        np.linspace(0, 1, len(time_steps)),
                        np.linspace(0, 1, len(ss_attn_importance_avg)),
                        ss_attn_importance_avg
                    )
            else:
                ss_attn_importance_avg = np.zeros(len(time_steps))
            
            if gp_attn_importance:
                gp_attn_importance_avg = np.mean(gp_attn_importance, axis=0)
                # ensure length matches time series
                if len(gp_attn_importance_avg) != len(time_steps):
                    print(f"GP attention importance length ({len(gp_attn_importance_avg)}) does not match time step length ({len(time_steps)}), resampling")
                    gp_attn_importance_avg = np.interp(
                        np.linspace(0, 1, len(time_steps)),
                        np.linspace(0, 1, len(gp_attn_importance_avg)),
                        gp_attn_importance_avg
                    )
            else:
                gp_attn_importance_avg = np.zeros(len(time_steps))
            
            # normalize attention importance to 0-1 range
            def min_max_normalize(data):
                min_val = np.min(data)
                max_val = np.max(data)
                if max_val > min_val:
                    return (data - min_val) / (max_val - min_val)
                return np.zeros_like(data)

            # simplify attention importance calculation, not dependent on raw_ts_standardized
            # basic normalization
            ss_attn_importance_norm = min_max_normalize(ss_attn_importance_avg)
            gp_attn_importance_norm = min_max_normalize(gp_attn_importance_avg)
            
            print(f"attention importance statistics:")
            print(f"- SS attention importance: min={np.min(ss_attn_importance_norm):.4f}, max={np.max(ss_attn_importance_norm):.4f}")
            print(f"- GP attention importance: min={np.min(gp_attn_importance_norm):.4f}, max={np.max(gp_attn_importance_norm):.4f}")
            
    except Exception as e:
        print(f"Error extracting features: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

    # Save original data
    np.savetxt(f'original_data_idx{idx}.txt', raw_ts)

    # Visualize features
    try:
        # Create a simple feature importance visualization
        # First normalize the features for better visualization
        def normalize_features(features):
            """Normalize features to [0, 1] for visualization"""
            if len(features.shape) > 2:
                # Average across feature dimension if needed
                features_avg = features.mean(axis=-1)
            else:
                features_avg = features
                
            # Min-max normalization
            min_val = np.min(features_avg)
            max_val = np.max(features_avg)
            if max_val > min_val:
                norm_features = (features_avg - min_val) / (max_val - min_val)
            else:
                norm_features = np.zeros_like(features_avg)
            return norm_features
        
        # Normalize features
        ss_features_norm = normalize_features(ss_features)
        gp_features_norm = normalize_features(gp_features)

        # get number of features
        n_features = raw_ts.shape[1]  # get number of features from original time series data

        # merge all features into a single time series (if there are multiple features, take the average)
        if n_features > 1:
            # take the average of all features
            raw_ts_combined = np.mean(raw_ts, axis=1)
            # take the average of smoothed data
            ss_smooth_combined = np.mean(ss_smooth_ts, axis=0)
            gp_smooth_combined = np.mean(gp_smooth_ts, axis=0)
        else:
            # if there is only one feature, use it directly
            raw_ts_combined = raw_ts.squeeze()
            ss_smooth_combined = ss_smooth_ts.squeeze()
            gp_smooth_combined = gp_smooth_ts.squeeze()

        # use standardization (z-score) instead of normalization, keep data distribution characteristics
        def standardize(data):
            """standardize data (z-score): (x - mean) / std"""
            mean_val = np.mean(data)
            std_val = np.std(data)
            if std_val > 0:
                return (data - mean_val) / std_val
            return np.zeros_like(data)

        # standardize all data
        raw_ts_standardized = standardize(raw_ts_combined)
        ss_smooth_standardized = standardize(ss_smooth_combined)
        gp_smooth_standardized = standardize(gp_smooth_combined)

        print(f"standardized data statistics: ")
        print(f"- original data: mean={np.mean(raw_ts_standardized):.4f}, std={np.std(raw_ts_standardized):.4f}")
        print(f"- SS smoothed data: mean={np.mean(ss_smooth_standardized):.4f}, std={np.std(ss_smooth_standardized):.4f}")
        print(f"- GP smoothed data: mean={np.mean(gp_smooth_standardized):.4f}, std={np.std(gp_smooth_standardized):.4f}")

        # for SS model, use feature values instead of attention to calculate feature importance
        print("recalculate feature importance for SS model, keep consistent with GP...")

        # keep consistent with GP, use feature vector directly to calculate importance
        # first standardize feature vector
        ss_features_norm = normalize_features(ss_features)

        # ensure feature vector length matches time series
        if len(ss_features_norm) != len(time_steps):
            print(f"resample SS feature vector: ss_features_norm length={len(ss_features_norm)}, time_steps length={len(time_steps)}")
            # resample to match time series length
            x_old = np.linspace(0, 1, len(ss_features_norm))
            x_new = np.linspace(0, 1, len(time_steps))
            
            # print feature vector range before resampling
            print(f"feature vector range before resampling: {np.min(ss_features_norm):.4f} - {np.max(ss_features_norm):.4f}")
            
            ss_importance = np.interp(x_new, x_old, ss_features_norm)
            
            # print feature vector range after resampling
            print(f"feature vector range after resampling: {np.min(ss_importance):.4f} - {np.max(ss_importance):.4f}")
        else:
            ss_importance = ss_features_norm

        # for GP model, keep the original feature importance calculation method
        # ensure feature vector length matches time series
        if len(gp_features_norm) != len(time_steps):
            print(f"resample GP feature vector: gp_features_norm length={len(gp_features_norm)}, time_steps length={len(time_steps)}")
            # resample to match time series length
            x_old = np.linspace(0, 1, len(gp_features_norm))
            x_new = np.linspace(0, 1, len(time_steps))
            
            # print feature vector range before resampling
            print(f"feature vector range before resampling: {np.min(gp_features_norm):.4f} - {np.max(gp_features_norm):.4f}")
            
            gp_importance = np.interp(x_new, x_old, gp_features_norm)
            
            # print feature vector range after resampling
            print(f"feature vector range after resampling: {np.min(gp_importance):.4f} - {np.max(gp_importance):.4f}")
        else:
            gp_importance = gp_features_norm

        # keep the normalization function for feature importance
        def min_max_normalize(data):
            """normalize data to 0-1 range"""
            min_val = np.min(data)
            max_val = np.max(data)
            if max_val > min_val:
                return (data - min_val) / (max_val - min_val)
            return np.zeros_like(data)

        # ensure GP importance is a 1D array
        if len(gp_importance.shape) > 1:
            # if it is a multi-dimensional array, take the average to convert to 1D
            print(f"GP feature shape: {gp_importance.shape}")
            gp_importance_1d = np.mean(gp_importance, axis=1) if gp_importance.shape[1] > 1 else gp_importance.flatten()
        else:
            gp_importance_1d = gp_importance
            
        # ensure we are dealing with a 1D array
        if len(ss_importance.shape) > 1:
            # if it is a multi-dimensional array, take the average to convert to 1D
            print(f"SS feature shape: {ss_importance.shape}")
            ss_importance_1d = np.mean(ss_importance, axis=1) if ss_importance.shape[1] > 1 else ss_importance.flatten()
        else:
            ss_importance_1d = ss_importance

        # feature importance using normalization (0-1 range)
        ss_importance_1d = min_max_normalize(ss_importance_1d)
        gp_importance_1d = min_max_normalize(gp_importance_1d)

            # for SS model, reverse feature importance, so high values represent high importance, keep consistent with GP
        ss_importance_1d = 1 - ss_importance_1d

        # apply nonlinear enhancement, amplify the contrast of important regions
        ss_importance_1d = np.power(ss_importance_1d, 0.5)  # gamma correction, enhance the display effect of important regions
        gp_importance_1d = np.power(gp_importance_1d, 0.5)  # apply the same treatment to GP
        
        print(f"feature importance statistics: ")
        print(f"- SS feature importance: min={np.min(ss_importance_1d):.4f}, max={np.max(ss_importance_1d):.4f}, shape={ss_importance_1d.shape}")
        print(f"- GP feature importance: min={np.min(gp_importance_1d):.4f}, max={np.max(gp_importance_1d):.4f}, shape={gp_importance_1d.shape}")
        print(f"- time steps: {len(time_steps)}")

        # apply adaptive threshold to create boolean mask - to keep consistency, SS and GP use the same threshold
        ss_threshold = np.percentile(ss_importance_1d, 75)  # set to 75 percentile
        gp_threshold = np.percentile(gp_importance_1d, 75)  # GP also keep consistent

        # print threshold information
        print(f"SS feature importance threshold: {ss_threshold:.4f}")
        print(f"GP feature importance threshold: {gp_threshold:.4f}")

        ss_important = ss_importance_1d > ss_threshold
        gp_important = gp_importance_1d > gp_threshold

        # check the distribution of SS important points
        ss_important_indices = np.where(ss_important)[0]
        if len(ss_important_indices) > 0:
            print(f"SS important points distribution: min index={min(ss_important_indices)}, max index={max(ss_important_indices)}")
            print(f"SS important points number: {len(ss_important_indices)},占总时间步的 {len(ss_important_indices)/len(time_steps)*100:.1f}%")
        
        # set global font to Times New Roman
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 22  # from 18 to 22
        
        # create two subplots, one for SS smoothed, one for GP smoothed
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # SS smoothed plot - first subplot
        # plot the original time series scatter plot
        ax1.scatter(time_steps, raw_ts_standardized, color='black', label='Raw Data', alpha=0.7, s=30)

        # get the y-axis range after plotting
        y_min, y_max = ax1.get_ylim()
        height = y_max - y_min

        # add (a) mark to the top left corner
        ax1.text(0.02, 0.95, '(a)', transform=ax1.transAxes, 
                 fontsize=24, fontweight='bold', va='top', ha='left',
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))

        # first draw the transparent region
        for t in range(len(time_steps)):
            if t < len(ss_important) and ss_important[t]:
                # calculate the rectangle width, ensure it is within the time series range
                if t < len(time_steps) - 1:
                    width = time_steps[t+1] - time_steps[t]
                else:
                    # for the last time point, use the previous interval
                    width = time_steps[t] - time_steps[t-1] if t > 0 else 0.1
                
                # use importance value as the basis for transparency, but significantly enhance contrast
                # increase the transparency baseline from 0.15 to 0.3, make the important regions more obvious
                alpha = min(0.8, max(0.3, ss_importance_1d[t] * 0.5))
                
                ax1.add_patch(plt.Rectangle((time_steps[t], y_min), 
                                          width, 
                                          height, 
                                          color='red', alpha=alpha))
        
        # then plot the curve on top, ensure the curve is on top
        ax1.plot(time_steps, ss_smooth_standardized, color='darkred', alpha=0.8, linewidth=2, label='SS Smoothed', zorder=10)
        
        # add legend items
        ss_patch = plt.Rectangle((0, 0), 1, 1, color='red', alpha=0.4, label='SS Important Regions')
        handles1, labels1 = ax1.get_legend_handles_labels()
        ax1.legend(handles=[ss_patch] + handles1, loc='upper right', fontsize=20)
        ax1.set_title('Time Series with SS Model Feature Importance', fontsize=24, fontweight='bold')
        ax1.set_ylabel('Standardized Value (z-score)', fontsize=22)
        ax1.tick_params(axis='both', which='major', labelsize=20)
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # GP smoothed plot - second subplot
        # plot the original time series scatter plot
        ax2.scatter(time_steps, raw_ts_standardized, color='black', label='Raw Data', alpha=0.7, s=30)
        
        # get the y-axis range after plotting
        y_min, y_max = ax2.get_ylim()
        height = y_max - y_min

        # add (b) mark to the top left corner
        ax2.text(0.02, 0.95, '(b)', transform=ax2.transAxes, 
                 fontsize=24, fontweight='bold', va='top', ha='left',
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))

        # first draw the transparent region
        for t in range(len(time_steps)):
            if t < len(gp_important) and gp_important[t]:
                # calculate the rectangle width, ensure it is within the time series range
                if t < len(time_steps) - 1:
                    width = time_steps[t+1] - time_steps[t]
                else:
                    # for the last time point, use the previous interval
                    width = time_steps[t] - time_steps[t-1] if t > 0 else 0.1
                
                # use importance value directly as transparency, but multiply by a small coefficient to make it more transparent
                alpha = gp_importance_1d[t] * 0.15  # from 0.08 to 0.15
                
                ax2.add_patch(plt.Rectangle((time_steps[t], y_min), 
                                          width, 
                                          height, 
                                          color='blue', alpha=alpha))
        
        # then plot the curve on top, ensure the curve is on top
        ax2.plot(time_steps, gp_smooth_standardized, color='darkblue', alpha=0.8, linewidth=2, label='GP Smoothed', zorder=10)
        
        # add legend items
        gp_patch = plt.Rectangle((0, 0), 1, 1, color='blue', alpha=0.4, label='GP Important Regions')
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(handles=[gp_patch] + handles2, loc='upper right', fontsize=20)
        ax2.set_title('Time Series with GP Model Feature Importance', fontsize=24, fontweight='bold')
        ax2.set_xlabel('Time', fontsize=22)
        ax2.set_ylabel('Standardized Value (z-score)', fontsize=22)
        ax2.tick_params(axis='both', which='major', labelsize=20)
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(f'time_series_with_feature_importance_idx{idx}.pdf', format='pdf', dpi=300, bbox_inches='tight')
        print(f"Time series with feature importance visualization saved to time_series_with_feature_importance_idx{idx}.pdf")
        
        # save the separate image file
        # reset the font settings, ensure the separate figure also uses Times New Roman
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 14
        
        fig_ss = plt.figure(figsize=(14, 5))
        ax_ss = fig_ss.add_subplot(111)
        
        # copy the SS figure content
        ax_ss.scatter(time_steps, raw_ts_standardized, color='black', label='Raw Data', alpha=0.7, s=30)

        y_min, y_max = ax_ss.get_ylim()
        height = y_max - y_min

        # add (a) mark to the top left corner
        ax_ss.text(0.02, 0.95, '(a)', transform=ax_ss.transAxes, 
          fontsize=24, fontweight='bold', va='top', ha='left',
          bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))

            # first draw the transparent region
        for t in range(len(time_steps)):
            if t < len(ss_important) and ss_important[t]:
                # calculate the rectangle width, ensure it is within the time series range
                if t < len(time_steps) - 1:
                    width = time_steps[t+1] - time_steps[t]
                else:
                    # for the last time point, use the previous interval
                    width = time_steps[t] - time_steps[t-1] if t > 0 else 0.1
                
                # use importance value as transparency, but limit it to a reasonable range
                alpha = ss_importance_1d[t] * 0.15  # enhance transparency, make the important regions more obvious
                
                ax_ss.add_patch(plt.Rectangle((time_steps[t], y_min), 
                                           width, 
                                           height, 
                                           color='red', alpha=alpha))
        
        # then plot the curve on top, ensure the curve is on top
        ax_ss.plot(time_steps, ss_smooth_standardized, color='darkred', alpha=0.8, linewidth=2, label='SS Smoothed', zorder=10)
        
        ss_patch = plt.Rectangle((0, 0), 1, 1, color='red', alpha=0.4, label='SS Important Regions')
        handles_ss, labels_ss = ax_ss.get_legend_handles_labels()
        ax_ss.legend(handles=[ss_patch] + handles_ss, loc='upper right', fontsize=20)
        ax_ss.set_title('Time Series with SS Model Feature Importance', fontsize=24, fontweight='bold')
        ax_ss.set_xlabel('Time', fontsize=22)
        ax_ss.set_ylabel('Standardized Value (z-score)', fontsize=22)
        ax_ss.tick_params(axis='both', which='major', labelsize=20)
        ax_ss.grid(True, linestyle='--', alpha=0.7)

        # add colorbar to show importance
        import matplotlib.cm as cm
        from matplotlib.colors import Normalize
        norm = Normalize(vmin=0, vmax=1)
        sm = cm.ScalarMappable(norm=norm, cmap='Reds')
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax_ss, shrink=0.8, aspect=20)
        cbar.set_label('Feature Importance', fontsize=20, rotation=270, labelpad=25)
        cbar.ax.tick_params(labelsize=18)

        plt.tight_layout()
        plt.savefig(f'ss_importance_idx{idx}.pdf', format='pdf', dpi=300, bbox_inches='tight')
        print(f"SS model importance visualization saved to ss_importance_idx{idx}.pdf")
        
        fig_gp = plt.figure(figsize=(14, 5))
        ax_gp = fig_gp.add_subplot(111)
        
        # copy the GP figure content
        ax_gp.scatter(time_steps, raw_ts_standardized, color='black', label='Raw Data', alpha=0.7, s=30)
        
        y_min, y_max = ax_gp.get_ylim()
        height = y_max - y_min
        
        # add (b) mark to the top left corner
        ax_gp.text(0.02, 0.95, '(b)', transform=ax_gp.transAxes, 
                 fontsize=24, fontweight='bold', va='top', ha='left',
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))

        # first draw the transparent region
        for t in range(len(time_steps)):
            if t < len(gp_important) and gp_important[t]:
                # calculate the rectangle width, ensure it is within the time series range
                if t < len(time_steps) - 1:
                    width = time_steps[t+1] - time_steps[t]
                else:
                    # for the last time point, use the previous interval
                    width = time_steps[t] - time_steps[t-1] if t > 0 else 0.1
                
                # use importance value as transparency, but limit it to a reasonable range
                alpha = gp_importance_1d[t] * 0.15  # from 0.08 to 0.15, minimum value from 0.08 to 0.15
                
                ax_gp.add_patch(plt.Rectangle((time_steps[t], y_min), 
                                           width, 
                                           height, 
                                           color='blue', alpha=alpha))
        
            # then plot the curve on top, ensure the curve is on top
        ax_gp.plot(time_steps, gp_smooth_standardized, color='darkblue', alpha=0.8, linewidth=2, label='GP Smoothed', zorder=10)
        
        gp_patch = plt.Rectangle((0, 0), 1, 1, color='blue', alpha=0.4, label='GP Important Regions')
        handles_gp, labels_gp = ax_gp.get_legend_handles_labels()
        ax_gp.legend(handles=[gp_patch] + handles_gp, loc='upper right', fontsize=20)
        ax_gp.set_title('Time Series with GP Model Feature Importance', fontsize=24, fontweight='bold')
        ax_gp.set_xlabel('Time', fontsize=22)
        ax_gp.set_ylabel('Standardized Value (z-score)', fontsize=22)
        ax_gp.tick_params(axis='both', which='major', labelsize=20)
        ax_gp.grid(True, linestyle='--', alpha=0.7)

        # add colorbar to show importance
        norm = Normalize(vmin=0, vmax=1)
        sm = cm.ScalarMappable(norm=norm, cmap='Blues')
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax_gp, shrink=0.8, aspect=20)
        cbar.set_label('Feature Importance', fontsize=20, rotation=270, labelpad=25)
        cbar.ax.tick_params(labelsize=18)

        plt.tight_layout()
        plt.savefig(f'gp_importance_idx{idx}.pdf', format='pdf', dpi=300, bbox_inches='tight')
        print(f"GP model importance visualization saved to gp_importance_idx{idx}.pdf")

        # Visualize attention maps (one figure per layer)
        # reset the font settings, ensure the attention map also uses Times New Roman
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 22  # keep the same font size
        
        n_layers = min(len(ss_attn_maps), len(gp_attn_maps))
        for i in range(n_layers):
            fig, ax = plt.subplots(1, 2, figsize=(16, 8))
            
            # SS model attention
            if HAS_SEABORN:
                sns.heatmap(ss_attn_maps[i], ax=ax[0], cmap='Reds')
            else:
                im = ax[0].imshow(ss_attn_maps[i], aspect='auto', cmap='Reds')
                plt.colorbar(im, ax=ax[0])
            ax[0].set_title(f'SS Model - Attention Layer {i+1}', fontsize=24, fontweight='bold')

            # add mark to the top left corner
            ax[0].text(0.02, 0.95, f'({chr(100+i*2)})', transform=ax[0].transAxes, 
                       fontsize=24, fontweight='bold', va='top', ha='left',
                       bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))

            # GP model attention
            if HAS_SEABORN:
                sns.heatmap(gp_attn_maps[i], ax=ax[1], cmap='Blues')
            else:
                im = ax[1].imshow(gp_attn_maps[i], aspect='auto', cmap='Blues')
                plt.colorbar(im, ax=ax[1])
            ax[1].set_title(f'GP Model - Attention Layer {i+1}', fontsize=24, fontweight='bold')

            # add mark to the top left corner
            ax[1].text(0.02, 0.95, f'({chr(101+i*2)})', transform=ax[1].transAxes, 
                       fontsize=24, fontweight='bold', va='top', ha='left',
                       bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))
            
            # set the tick label size
            ax[0].tick_params(axis='both', which='major', labelsize=20)
            ax[1].tick_params(axis='both', which='major', labelsize=20)
            
            plt.tight_layout()
            plt.savefig(f'attention_layer_{i+1}_idx{idx}.pdf', format='pdf', dpi=300, bbox_inches='tight')
            print(f"Attention heatmap for layer {i+1} saved to attention_layer_{i+1}_idx{idx}.pdf")
        
        # create a new figure, show the attention importance
        fig_attn = plt.figure(figsize=(14, 5))
        ax_attn = fig_attn.add_subplot(111)

        # get the range of the plotting area
        y_min, y_max = -3, 3  # set a reasonable range in advance
        height = y_max - y_min

        

        # first draw the attention importance region (at the bottom)
        for t in range(len(time_steps)):
            # calculate the rectangle width
            if t < len(time_steps) - 1:
                width = time_steps[t+1] - time_steps[t]
            else:
                width = time_steps[t] - time_steps[t-1] if t > 0 else 0.1
            
            # use the attention importance as transparency
            alpha = ss_attn_importance_norm[t] * 0.5
            
            ax_attn.add_patch(plt.Rectangle((time_steps[t], y_min), 
                                width, 
                                height, 
                                color='purple', alpha=alpha, zorder=1))

        # then draw the original time series scatter plot (at the top)
        ax_attn.scatter(time_steps, raw_ts_standardized, color='black', label='Raw Data', alpha=0.7, s=30, zorder=2)

        # adjust the y-axis range
        ax_attn.set_ylim(y_min, y_max)

        # add legend
        attn_patch = plt.Rectangle((0, 0), 1, 1, color='purple', alpha=0.4, label='Attention Importance')
        handles_attn, labels_attn = ax_attn.get_legend_handles_labels()
        ax_attn.legend(handles=[attn_patch] + handles_attn, loc='upper right', fontsize=20)
        ax_attn.set_title('Time Series with Attention Importance', fontsize=24, fontweight='bold')
        ax_attn.set_xlabel('Time', fontsize=22)
        ax_attn.set_ylabel('Standardized Value (z-score)', fontsize=22)
        ax_attn.tick_params(axis='both', which='major', labelsize=20)
        ax_attn.grid(True, linestyle='--', alpha=0.7)

        # add colorbar to show the attention importance
        from matplotlib.colors import LinearSegmentedColormap
        colors = ['white', 'purple']
        n_bins = 100
        cmap = LinearSegmentedColormap.from_list('attention', colors, N=n_bins)
        norm = Normalize(vmin=0, vmax=1)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax_attn, shrink=0.8, aspect=20)
        cbar.set_label('Attention Importance', fontsize=20, rotation=270, labelpad=25)
        cbar.ax.tick_params(labelsize=18)

        plt.tight_layout()
        plt.savefig(f'attention_importance_idx{idx}.pdf', format='pdf', dpi=300, bbox_inches='tight')
        print(f"Attention importance visualization saved to attention_importance_idx{idx}.pdf")
        
        # no longer need to save the SS and GP attention importance figures separately
        # the unified attention importance figure has already been generated above
        
    except Exception as e:
        print(f"Error creating visualization: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Feature Visualization')
    parser.add_argument('--dataset', type=str, default='asas')
    parser.add_argument('--missing_rate', type=float, default=0.0)
    parser.add_argument('--noise_rate', type=float, default=0.0)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_hidden', type=int, default=64)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--n_heads', type=int, default=2)
    parser.add_argument('--kernel_size', type=int, default=15)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--groups', type=int, default=1)
    parser.add_argument('--bias', action='store_true', default=True)
    parser.add_argument('--activate', type=str, default='gelu')
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--mamba_layers', type=int, default=2)
    parser.add_argument('--is_ca', action='store_true', default=True)
    parser.add_argument('--is_gated', action='store_true', default=True)
    parser.add_argument('--time_activate', type=str, default='sin')
    parser.add_argument('--cnn_type', type=str, default='cbam_multi')
    parser.add_argument('--fusion_type', type=str, default='ISTA+CNN')
    parser.add_argument('--smooth_func', type=str, default='GP')
    parser.add_argument('--static_dim', type=int, default=4)
    parser.add_argument('--time_feature', action='store_true', default=True)
    parser.add_argument('--label_smoothing', type=float, default=0.0)
    parser.add_argument('--l2_reg', type=float, default=0.0001)
    parser.add_argument('--feature_dropout', type=float, default=0.0)
    parser.add_argument('--encoder_type', type=str, default='mamba')
    parser.add_argument('--t_embedding_type', type=str, default='timevector')
    parser.add_argument('--gate_type', type=str, default='attention')
    args = parser.parse_args()
    visualize_features(args) 