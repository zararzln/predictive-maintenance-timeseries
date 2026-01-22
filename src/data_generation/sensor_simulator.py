"""
Realistic industrial sensor data simulator with failure injection.

Generates time series data for industrial equipment with:
- Normal operation patterns
- Realistic degradation curves
- Multiple failure modes
- Sensor noise and drift

Based on patterns observed in NASA Turbofan and IEEE PHM datasets.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json


class SensorSimulator:
    """
    Simulates industrial equipment sensor data with realistic patterns.
    
    Equipment types supported:
    - Rotating machinery (motors, pumps, compressors, fans)
    - Pressure vessels
    - Heat exchangers
    """
    
    def __init__(
        self,
        n_equipment: int = 50,
        duration_months: int = 6,
        sampling_rate: str = '1min',
        seed: int = 42
    ):
        """
        Initialize simulator.
        
        Args:
            n_equipment: Number of equipment units to simulate
            duration_months: Duration of data generation
            sampling_rate: Pandas frequency string ('1min', '5min', '1H')
            seed: Random seed for reproducibility
        """
        self.n_equipment = n_equipment
        self.duration_months = duration_months
        self.sampling_rate = sampling_rate
        self.seed = seed
        
        np.random.seed(seed)
        
        # Calculate number of data points
        start_date = datetime(2024, 1, 1)
        end_date = start_date + timedelta(days=30 * duration_months)
        self.date_range = pd.date_range(start=start_date, end=end_date, freq=sampling_rate)
        
        print(f"Initializing simulator for {n_equipment} equipment units")
        print(f"Duration: {duration_months} months ({len(self.date_range):,} data points)")
        print(f"Sampling rate: {sampling_rate}")
    
    def generate_healthy_operation(self, equipment_id: str) -> pd.DataFrame:
        """
        Generate sensor data for healthy equipment operation.
        
        Includes:
        - Normal process variation
        - Daily/weekly cycles
        - Sensor noise
        """
        n_points = len(self.date_range)
        
        # Base operating conditions
        data = pd.DataFrame({
            'timestamp': self.date_range,
            'equipment_id': equipment_id
        })
        
        # Time features for cyclical patterns
        hours = np.array([t.hour for t in self.date_range])
        days = np.array([t.dayofweek for t in self.date_range])
        
        # Vibration (mm/s RMS) - healthy range 0.3-0.8
        base_vibration = 0.5
        daily_cycle = 0.1 * np.sin(2 * np.pi * hours / 24)  # Lower at night
        process_variation = np.random.normal(0, 0.05, n_points)
        sensor_noise = np.random.normal(0, 0.02, n_points)
        
        data['vibration'] = base_vibration + daily_cycle + process_variation + sensor_noise
        data['vibration'] = data['vibration'].clip(0.2, 1.0)  # Physical limits
        
        # Temperature (°C) - healthy range 40-60
        base_temp = 50
        daily_cycle_temp = 5 * np.sin(2 * np.pi * hours / 24 - np.pi/2)  # Peak in afternoon
        process_variation_temp = np.random.normal(0, 2, n_points)
        sensor_drift = np.linspace(0, 1, n_points)  # Gradual sensor drift
        
        data['temperature'] = base_temp + daily_cycle_temp + process_variation_temp + sensor_drift
        data['temperature'] = data['temperature'].clip(30, 80)
        
        # Pressure (bar) - healthy range 5-7
        base_pressure = 6.0
        weekly_cycle = 0.3 * np.sin(2 * np.pi * days / 7)  # Varies by production schedule
        process_variation_press = np.random.normal(0, 0.2, n_points)
        
        data['pressure'] = base_pressure + weekly_cycle + process_variation_press
        data['pressure'] = data['pressure'].clip(4, 8)
        
        # Current (A) - correlates with load
        base_current = 45
        load_variation = 5 * np.sin(2 * np.pi * hours / 24)
        data['current'] = base_current + load_variation + np.random.normal(0, 2, n_points)
        data['current'] = data['current'].clip(30, 60)
        
        # Power consumption (kW) - related to current
        data['power'] = data['current'] * 0.38 + np.random.normal(0, 0.5, n_points)
        
        # Flow rate (L/min) - relatively stable
        data['flow_rate'] = 100 + np.random.normal(0, 3, n_points)
        data['flow_rate'] = data['flow_rate'].clip(80, 120)
        
        # Acoustic emission (dB) - detects micro-cracks
        data['acoustic'] = 60 + np.random.normal(0, 2, n_points)
        
        # Speed (RPM) - should be constant
        data['speed'] = 1800 + np.random.normal(0, 5, n_points)
        
        return data
    
    def inject_bearing_wear(
        self,
        data: pd.DataFrame,
        failure_point: int,
        onset_point: int
    ) -> pd.DataFrame:
        """
        Inject bearing wear degradation pattern.
        
        Characteristics:
        - Gradual vibration increase
        - Temperature increase in late stages
        - Exponential degradation curve
        """
        data = data.copy()
        
        # Create degradation curve (exponential)
        degradation_window = failure_point - onset_point
        t = np.arange(degradation_window)
        
        # Exponential vibration increase
        vibration_increase = 0.5 * (np.exp(t / (degradation_window * 0.8)) - 1)
        
        # Apply to vibration
        data.loc[onset_point:failure_point-1, 'vibration'] += vibration_increase[:len(data.loc[onset_point:failure_point-1])]
        
        # Temperature increases in last 25% of degradation
        temp_onset = onset_point + int(degradation_window * 0.75)
        temp_increase = np.linspace(0, 15, failure_point - temp_onset)
        data.loc[temp_onset:failure_point-1, 'temperature'] += temp_increase[:len(data.loc[temp_onset:failure_point-1])]
        
        # Add random spikes in late stages
        spike_start = onset_point + int(degradation_window * 0.8)
        n_spikes = int((failure_point - spike_start) * 0.05)  # 5% of points
        spike_indices = np.random.choice(
            range(spike_start, failure_point),
            size=n_spikes,
            replace=False
        )
        data.loc[spike_indices, 'vibration'] *= np.random.uniform(1.2, 1.5, n_spikes)
        
        return data
    
    def inject_misalignment(
        self,
        data: pd.DataFrame,
        failure_point: int,
        onset_point: int
    ) -> pd.DataFrame:
        """
        Inject misalignment pattern.
        
        Characteristics:
        - Vibration increase with harmonics
        - Axial vibration component
        - Relatively sudden onset
        """
        data = data.copy()
        
        degradation_window = failure_point - onset_point
        t = np.arange(degradation_window)
        
        # Linear vibration increase
        vibration_increase = np.linspace(0, 0.8, degradation_window)
        
        # Add harmonic component (2x and 3x frequency)
        harmonic = 0.2 * np.sin(2 * 2 * np.pi * t / 100) + 0.1 * np.sin(3 * 2 * np.pi * t / 100)
        
        data.loc[onset_point:failure_point-1, 'vibration'] += (vibration_increase + harmonic)[:len(data.loc[onset_point:failure_point-1])]
        
        # Current imbalance
        current_variation = np.random.uniform(0.9, 1.1, degradation_window)
        data.loc[onset_point:failure_point-1, 'current'] *= current_variation[:len(data.loc[onset_point:failure_point-1])]
        
        return data
    
    def inject_overheating(
        self,
        data: pd.DataFrame,
        failure_point: int,
        onset_point: int
    ) -> pd.DataFrame:
        """
        Inject overheating pattern.
        
        Characteristics:
        - Gradual temperature increase
        - Accelerating near failure
        - Power consumption increase
        """
        data = data.copy()
        
        degradation_window = failure_point - onset_point
        t = np.arange(degradation_window)
        
        # Polynomial temperature increase (accelerating)
        temp_increase = 20 * (t / degradation_window) ** 2
        
        data.loc[onset_point:failure_point-1, 'temperature'] += temp_increase[:len(data.loc[onset_point:failure_point-1])]
        
        # Power consumption increases due to friction
        power_increase = 5 * (t / degradation_window) ** 1.5
        data.loc[onset_point:failure_point-1, 'power'] += power_increase[:len(data.loc[onset_point:failure_point-1])]
        
        # Slight vibration increase in late stages
        late_onset = onset_point + int(degradation_window * 0.7)
        vib_increase = np.linspace(0, 0.3, failure_point - late_onset)
        data.loc[late_onset:failure_point-1, 'vibration'] += vib_increase[:len(data.loc[late_onset:failure_point-1])]
        
        return data
    
    def generate_dataset(
        self,
        failure_rate: float = 0.25,
        failure_modes: List[str] = ['bearing_wear', 'misalignment', 'overheating']
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate complete dataset with failures.
        
        Args:
            failure_rate: Proportion of equipment that will fail
            failure_modes: List of failure modes to inject
            
        Returns:
            Tuple of (sensor_data, failure_log)
        """
        all_data = []
        failure_log = []
        
        n_failures = int(self.n_equipment * failure_rate)
        equipment_to_fail = np.random.choice(self.n_equipment, n_failures, replace=False)
        
        print(f"\nGenerating data for {self.n_equipment} equipment units...")
        print(f"Injecting failures in {n_failures} units ({failure_rate:.0%})")
        
        for i in range(self.n_equipment):
            equipment_id = f"EQ-{i+1:03d}"
            
            # Generate healthy data
            data = self.generate_healthy_operation(equipment_id)
            
            # Inject failure if selected
            if i in equipment_to_fail:
                failure_mode = np.random.choice(failure_modes)
                
                # Failure occurs in last 30% of timeline
                failure_point = np.random.randint(
                    int(len(data) * 0.7),
                    len(data) - 1
                )
                
                # Degradation starts 10-30% before failure
                degradation_pct = np.random.uniform(0.10, 0.30)
                onset_point = int(failure_point * (1 - degradation_pct))
                
                # Inject degradation pattern
                if failure_mode == 'bearing_wear':
                    data = self.inject_bearing_wear(data, failure_point, onset_point)
                elif failure_mode == 'misalignment':
                    data = self.inject_misalignment(data, failure_point, onset_point)
                elif failure_mode == 'overheating':
                    data = self.inject_overheating(data, failure_point, onset_point)
                
                # Log failure
                failure_log.append({
                    'equipment_id': equipment_id,
                    'failure_mode': failure_mode,
                    'failure_timestamp': data.iloc[failure_point]['timestamp'],
                    'onset_timestamp': data.iloc[onset_point]['timestamp'],
                    'degradation_duration_hours': (failure_point - onset_point) * self._get_minutes_per_sample() / 60
                })
                
                print(f"  {equipment_id}: {failure_mode} failure at {data.iloc[failure_point]['timestamp'].strftime('%Y-%m-%d %H:%M')}")
            
            all_data.append(data)
        
        # Combine all data
        sensor_data = pd.concat(all_data, ignore_index=True)
        failure_df = pd.DataFrame(failure_log)
        
        print(f"\nDataset generation complete!")
        print(f"Total data points: {len(sensor_data):,}")
        print(f"Total failures: {len(failure_df)}")
        
        return sensor_data, failure_df
    
    def _get_minutes_per_sample(self) -> int:
        """Get sampling interval in minutes."""
        if 'min' in self.sampling_rate:
            return int(self.sampling_rate.replace('min', ''))
        elif 'H' in self.sampling_rate:
            return int(self.sampling_rate.replace('H', '')) * 60
        else:
            return 1
    
    def save(
        self,
        sensor_data: pd.DataFrame,
        failure_df: pd.DataFrame,
        output_dir: str = 'data/raw'
    ):
        """Save generated data to files."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save sensor data
        sensor_data.to_csv(f'{output_dir}/sensor_data.csv', index=False)
        print(f"\nSaved sensor data to: {output_dir}/sensor_data.csv")
        
        # Save failure log
        failure_df.to_csv(f'{output_dir}/failure_log.csv', index=False)
        print(f"Saved failure log to: {output_dir}/failure_log.csv")
        
        # Save metadata
        metadata = {
            'n_equipment': self.n_equipment,
            'duration_months': self.duration_months,
            'sampling_rate': self.sampling_rate,
            'total_data_points': len(sensor_data),
            'total_failures': len(failure_df),
            'seed': self.seed,
            'generation_date': datetime.now().isoformat()
        }
        
        with open(f'{output_dir}/metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved metadata to: {output_dir}/metadata.json")


if __name__ == "__main__":
    # Example usage
    simulator = SensorSimulator(
        n_equipment=50,
        duration_months=6,
        sampling_rate='1min',
        seed=42
    )
    
    sensor_data, failure_df = simulator.generate_dataset(
        failure_rate=0.25,
        failure_modes=['bearing_wear', 'misalignment', 'overheating']
    )
    
    simulator.save(sensor_data, failure_df)
    
    print("\n" + "="*50)
    print("Data generation complete!")
    print("="*50)
    print("\nNext steps:")
    print("1. Run feature engineering: python src/feature_engineering/extract_features.py")
    print("2. Train models: python src/train_all_models.py")
    print("3. Evaluate: python src/evaluation/evaluate_all.py")
