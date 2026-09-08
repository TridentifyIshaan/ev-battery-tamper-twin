import pandas as pd
import numpy as np
from battery_loader import assert_attackable

def inject_sensor_drift(df: pd.DataFrame, channel: str, drift_rate: float, start_idx: int = 0) -> pd.DataFrame:
    """
    Injects a linear bias (drift) into a specific channel starting from start_idx.
    Mimics sensor degradation over time.
    
    Args:
        df: The dataset (must be Tier F).
        channel: The column to corrupt (e.g., 'voltage_V').
        drift_rate: The amount of drift to add per row.
        start_idx: The row index to start the drift at.
        
    Returns:
        A copy of the dataframe with the corrupted channel.
    """
    assert_attackable(df)
    
    out = df.copy()
    if channel not in out.columns:
        raise ValueError(f"Channel '{channel}' not found in dataframe.")
        
    drift = np.zeros(len(out))
    if start_idx < len(out):
        steps = np.arange(len(out) - start_idx)
        drift[start_idx:] = steps * drift_rate
        
    out[channel] += drift
    return out

def inject_gaussian_noise(df: pd.DataFrame, channel: str, std_dev: float) -> pd.DataFrame:
    """
    Injects random Gaussian noise into a specific channel.
    
    Args:
        df: The dataset (must be Tier F).
        channel: The column to corrupt (e.g., 'current_A').
        std_dev: The standard deviation of the Gaussian noise.
        
    Returns:
        A copy of the dataframe with the corrupted channel.
    """
    assert_attackable(df)
    
    out = df.copy()
    if channel not in out.columns:
        raise ValueError(f"Channel '{channel}' not found in dataframe.")
        
    noise = np.random.normal(loc=0.0, scale=std_dev, size=len(out))
    out[channel] += noise
    return out

def inject_scaling_fault(df: pd.DataFrame, channel: str, scale_factor: float, start_idx: int = 0) -> pd.DataFrame:
    """
    Injects a scaling fault (gain error) into a specific channel starting from start_idx.
    
    Args:
        df: The dataset (must be Tier F).
        channel: The column to corrupt.
        scale_factor: The multiplier to apply to the true signal.
        start_idx: The row index to start the scaling fault at.
        
    Returns:
        A copy of the dataframe with the corrupted channel.
    """
    assert_attackable(df)
    
    out = df.copy()
    if channel not in out.columns:
        raise ValueError(f"Channel '{channel}' not found in dataframe.")
        
    if start_idx < len(out):
        out.loc[start_idx:, channel] = out.loc[start_idx:, channel] * scale_factor
        
    return out
