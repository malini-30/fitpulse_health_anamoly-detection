# File: data_processor.py
# This is the complete, corrected code for Milestone 1.
# It fixes the KeyError and correctly processes all uploaded files.

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import json
import io
from typing import Dict, List, Any

class FitnessDataProcessor:
    """
    Handles data ingestion, preprocessing, and feature engineering 
    for Milestone 1.
    """
    
    def _init_(self):
        """
        Initialize the processor.
        """
        self.supported_data_types = ['heart_rate', 'steps', 'sleep']
        self.processed_data = {
            'heart_rate': pd.DataFrame(),
            'steps': pd.DataFrame(),
            'sleep': pd.DataFrame()
        }
        self.summary_stats = []

    def load_data(self, file_object: io.StringIO, file_name: str) -> List[pd.DataFrame]:
        """
        Load data from a file object (CSV or JSON).
        Returns a list of DataFrames, one for each data type found.
        """
        st.info(f"Loading data from {file_name}...")
        dfs_found = []
        try:
            file_object.seek(0)
            if file_name.endswith('.csv'):
                # Load CSV and find all relevant data
                df = pd.read_csv(file_object)
                df.name = file_name # Store name for reference
                dfs_found.append(df)
                
            elif file_name.endswith('.json'):
                # Load JSON and find all relevant data
                data = json.load(file_object)
                
                if 'heart_rate_data' in data:
                    hr_df = pd.DataFrame(data['heart_rate_data']).rename(columns={'bpm': 'heart_rate'})
                    hr_df.name = f"{file_name} - heart_rate"
                    dfs_found.append(hr_df)
                
                if 'steps_data' in data:
                    steps_df = pd.DataFrame(data['steps_data']).rename(columns={'steps': 'step_count'})
                    steps_df.name = f"{file_name} - steps"
                    dfs_found.append(steps_df)

                if 'sleep_data' in data:
                    sleep_df = pd.DataFrame(data['sleep_data'])
                    sleep_df.name = f"{file_name} - sleep"
                    dfs_found.append(sleep_df)
            else:
                st.error(f"Unsupported file format: {file_name}")
                
            if not dfs_found:
                st.warning(f"No compatible data found in {file_name}.")
                
            return dfs_found
            
        except Exception as e:
            st.error(f"Error loading {file_name}: {e}")
            return []

    def preprocess_data(self, df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """
        Cleans, normalizes, and preprocesses a DataFrame for a specific data type.
        """
        st.write(f"Preprocessing {data_type} data from {df.name}...")
        
        # Make a copy to avoid changing the original
        df_clean = df.copy()
        
        # 1. Handle timestamp column
        if 'timestamp' not in df_clean.columns:
            if 'date' in df_clean.columns: # Check for 'date' column
                df_clean['timestamp'] = pd.to_datetime(df_clean['date'])
            else:
                st.error(f"No 'timestamp' or 'date' column found in {df.name} for {data_type}. Skipping.")
                return pd.DataFrame()
        
        try:
            df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'])
            df_clean = df_clean.set_index('timestamp').sort_index()
        except Exception as e:
            st.error(f"Error processing timestamp in {df.name}: {e}")
            return pd.DataFrame()
        
        metric_col = ""
        
        # 2. Process based on data type
        if data_type == 'heart_rate':
            metric_col = 'heart_rate'
            if metric_col not in df_clean.columns:
                 st.error(f"No 'heart_rate' column in {df.name}. Skipping heart rate.")
                 return pd.DataFrame()
            
            df_clean[metric_col] = pd.to_numeric(df_clean[metric_col], errors='coerce')
            df_clean = df_clean.dropna(subset=[metric_col])
            df_clean = df_clean[(df_clean[metric_col] > 30) & (df_clean[metric_col] < 220)]
            if df_clean.empty: return pd.DataFrame()

            df_clean = df_clean.resample('1min').interpolate(method='time')
            df_clean = df_clean[[metric_col]].dropna()
            
        elif data_type == 'steps':
            metric_col = 'step_count'
            if metric_col not in df_clean.columns:
                 # Check for 'steps' column
                 if 'steps' in df_clean.columns:
                     df_clean.rename(columns={'steps': 'step_count'}, inplace=True)
                 else:
                    st.error(f"No 'step_count' or 'steps' column in {df.name}. Skipping steps.")
                    return pd.DataFrame()
            
            df_clean[metric_col] = pd.to_numeric(df_clean[metric_col], errors='coerce')
            df_clean = df_clean.dropna(subset=[metric_col])
            df_clean = df_clean.resample('10min').sum()
            df_clean = df_clean[[metric_col]].dropna()

        elif data_type == 'sleep':
            metric_col = 'duration_minutes'
            if metric_col not in df_clean.columns:
                 if 'sleep_duration_minutes' in df_clean.columns:
                     df_clean.rename(columns={'sleep_duration_minutes': 'duration_minutes'}, inplace=True)
                 else:
                    st.error(f"No 'duration_minutes' or 'sleep_duration_minutes' column in {df.name}. Skipping sleep.")
                    return pd.DataFrame()
            
            df_clean[metric_col] = pd.to_numeric(df_clean[metric_col], errors='coerce')
            df_clean = df_clean.dropna(subset=[metric_col])
            df_clean = df_clean.resample('1D').first() # Get first entry per day
            df_clean = df_clean[[metric_col]].dropna()
            
        else:
            return pd.DataFrame()
            
        # 3. Add to summary statistics
        if not df_clean.empty:
            self.summary_stats.append({
                'Data Type': data_type,
                'Source File': df.name,
                'Start Date': df_clean.index.min().date(),
                'End Date': df_clean.index.max().date(),
                'Total Records': len(df_clean),
                f'Mean {metric_col}': f"{df_clean[metric_col].mean():.2f}",
            })
        
        return df_clean

    def run_complete_milestone1(self, files_to_process: Dict[str, io.StringIO]) -> Dict:
        """
        The main orchestrator for Milestone 1.
        This function is robust and always returns the correct dictionary.
        """
        st.header("🔬 Milestone 1: Data Ingestion & Preprocessing")
        
        # Reset internal state
        self.processed_data = {'heart_rate': [], 'steps': [], 'sleep': []}
        self.summary_stats = []
        all_processed_dfs = {'heart_rate': [], 'steps': [], 'sleep': []}
        
        for file_name, file_object in files_to_process.items():
            # Load data. This returns a list of DFs found in the file.
            raw_dfs = self.load_data(file_object, file_name)
            
            for raw_df in raw_dfs:
                # Now, check the columns of this raw_df for data types
                if 'heart_rate' in raw_df.columns or 'bpm' in raw_df.columns:
                    processed_hr = self.preprocess_data(raw_df, 'heart_rate')
                    if not processed_hr.empty:
                        all_processed_dfs['heart_rate'].append(processed_hr)
                
                if 'step_count' in raw_df.columns or 'steps' in raw_df.columns:
                    processed_steps = self.preprocess_data(raw_df, 'steps')
                    if not processed_steps.empty:
                        all_processed_dfs['steps'].append(processed_steps)
                
                if 'duration_minutes' in raw_df.columns or 'sleep_duration_minutes' in raw_df.columns:
                    processed_sleep = self.preprocess_data(raw_df, 'sleep')
                    if not processed_sleep.empty:
                        all_processed_dfs['sleep'].append(processed_sleep)
        
        # Combine all processed dataframes
        final_processed_data = {}
        for data_type, df_list in all_processed_dfs.items():
            if df_list:
                # Combine all DFs of the same type and sort by timestamp
                combined_df = pd.concat(df_list)
                combined_df = combined_df.sort_index()
                # Handle duplicates (e.g., from loading 2 files with same data)
                # Keep the first entry for any given timestamp
                combined_df = combined_df[~combined_df.index.duplicated(keep='first')]
                final_processed_data[data_type] = combined_df
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(self.summary_stats)
        
        if not final_processed_data:
            st.error("Milestone 1 failed: No data was successfully processed from any file.")
        else:
            st.success("Milestone 1 complete! Data loaded and preprocessed.")
        
        # --- THIS FIXES THE KeyError ---
        # Always return the full dictionary structure,
        # even if some parts are empty.
        return {
            'processed_data': final_processed_data,
            'summary_df': summary_df
        }