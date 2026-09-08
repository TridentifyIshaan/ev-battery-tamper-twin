import sys
# In a Kaggle notebook, if you uploaded the EV-Battery-Framework as a dataset or cloned it,
# make sure the src folder is in your Python path:
# sys.path.append('/kaggle/working/EV-Battery-Framework/src')

import matplotlib.pyplot as plt
from battery_loader import DataSource, list_cells, load_cell
from corruption import inject_sensor_drift, inject_gaussian_noise, inject_scaling_fault

def run_tier_f_simulation(kaggle_dataset_path: str):
    print("1. Initializing DataSource...")
    # Point the DataSource to the specific Kaggle path
    src = DataSource.auto(kaggle_dataset_path)
    
    print("\n2. Discovering Tier F Cells (CALCE_DYNAMIC)...")
    # Load cells from a known Tier F dataset, such as CALCE_DYNAMIC
    cells = list_cells(src, "CALCE_DYNAMIC")
    
    if not cells:
        print("No cells found! Please check the dataset path.")
        return
        
    target_cell = cells[0]
    print(f"Found cell: {target_cell.cell_id} from {target_cell.dataset_id}")
    
    print("\n3. Loading cell data...")
    df_clean = load_cell(src, target_cell)
    print(f"Loaded {len(df_clean)} rows. Trust Tier: {df_clean.attrs['trust_tier']}")
    
    print("\n4. Applying Data Corruption (Phase 2)...")
    try:
        # 1. Inject gradual sensor drift into the voltage channel
        # e.g., 0.1 mV drift per time step
        df_drifted = inject_sensor_drift(df_clean, channel="voltage_V", drift_rate=0.0001, start_idx=100)
        
        # 2. Inject Gaussian noise into the current channel
        df_noisy = inject_gaussian_noise(df_clean, channel="current_A", std_dev=0.05)
        
        # 3. Inject a scaling fault (gain error) into the temperature channel (if it exists)
        # CALCE_DYNAMIC doesn't have temperature, but XJTU Batch-5 does.
        # df_scaled = inject_scaling_fault(df_clean, channel="temperature_C", scale_factor=1.05)
        
        print("Corruption applied successfully! Tier F constraint enforced.")
        
    except PermissionError as e:
        print(f"FAILED (As expected if it was Tier T, but this shouldn't happen for Tier F!): {e}")
        return

    print("\n5. Plotting results...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot Voltage Drift
    ax1.plot(df_clean['time_s'][:1000], df_clean['voltage_V'][:1000], label="Clean Voltage", alpha=0.7)
    ax1.plot(df_drifted['time_s'][:1000], df_drifted['voltage_V'][:1000], label="Drifted Voltage", linestyle='--')
    ax1.set_title(f"Voltage Sensor Drift Simulation ({target_cell.cell_id})")
    ax1.set_ylabel("Voltage (V)")
    ax1.legend()
    
    # Plot Current Noise
    ax2.plot(df_clean['time_s'][:1000], df_clean['current_A'][:1000], label="Clean Current", alpha=0.7)
    ax2.plot(df_noisy['time_s'][:1000], df_noisy['current_A'][:1000], label="Noisy Current", alpha=0.5)
    ax2.set_title("Current Sensor Noise Simulation")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Current (A)")
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # The datapath you provided for your Kaggle notebook
    KAGGLE_PATH = "/kaggle/input/datasets/ishaanfinity/ev-battery"
    run_tier_f_simulation(KAGGLE_PATH)
