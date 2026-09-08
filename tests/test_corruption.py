import pytest
import pandas as pd
import numpy as np
from battery_loader.schema import TrustTier
from corruption import inject_sensor_drift, inject_gaussian_noise, inject_scaling_fault

@pytest.fixture
def tier_f_df():
    """Returns a dummy Tier F DataFrame for testing."""
    df = pd.DataFrame({
        'voltage_V': np.ones(10) * 3.7,
        'current_A': np.ones(10) * 1.5,
    })
    df.attrs['trust_tier'] = TrustTier.FIELD
    return df

@pytest.fixture
def tier_t_df():
    """Returns a dummy Tier T DataFrame for testing quarantine."""
    df = pd.DataFrame({
        'voltage_V': np.ones(10) * 3.7,
        'current_A': np.ones(10) * 1.5,
    })
    df.attrs['trust_tier'] = TrustTier.CALIBRATION
    return df

def test_sensor_drift_modifies_only_target_channel(tier_f_df):
    corrupted = inject_sensor_drift(tier_f_df, 'voltage_V', drift_rate=0.1, start_idx=5)
    
    # Check that voltage was modified
    assert not np.array_equal(corrupted['voltage_V'], tier_f_df['voltage_V'])
    
    # Check exact drift values
    expected_voltage = tier_f_df['voltage_V'].copy()
    expected_voltage.iloc[5:] += np.arange(5) * 0.1
    np.testing.assert_allclose(corrupted['voltage_V'], expected_voltage)
    
    # Check that current was untouched
    np.testing.assert_array_equal(corrupted['current_A'], tier_f_df['current_A'])

def test_gaussian_noise_modifies_only_target_channel(tier_f_df):
    corrupted = inject_gaussian_noise(tier_f_df, 'current_A', std_dev=0.5)
    
    # Check that current was modified (noise is random, so just check not equal)
    assert not np.array_equal(corrupted['current_A'], tier_f_df['current_A'])
    
    # Check that voltage was untouched
    np.testing.assert_array_equal(corrupted['voltage_V'], tier_f_df['voltage_V'])

def test_scaling_fault_modifies_correctly(tier_f_df):
    corrupted = inject_scaling_fault(tier_f_df, 'voltage_V', scale_factor=0.9, start_idx=2)
    
    expected_voltage = tier_f_df['voltage_V'].copy()
    expected_voltage.iloc[2:] *= 0.9
    
    np.testing.assert_allclose(corrupted['voltage_V'], expected_voltage)
    np.testing.assert_array_equal(corrupted['current_A'], tier_f_df['current_A'])

def test_missing_channel_raises_value_error(tier_f_df):
    with pytest.raises(ValueError, match="not found"):
        inject_sensor_drift(tier_f_df, 'temperature_C', drift_rate=0.1)

def test_tier_t_raises_permission_error_for_all_attacks(tier_t_df):
    with pytest.raises(PermissionError, match="Tier T"):
        inject_sensor_drift(tier_t_df, 'voltage_V', drift_rate=0.1)
        
    with pytest.raises(PermissionError, match="Tier T"):
        inject_gaussian_noise(tier_t_df, 'current_A', std_dev=0.1)
        
    with pytest.raises(PermissionError, match="Tier T"):
        inject_scaling_fault(tier_t_df, 'voltage_V', scale_factor=0.9)
