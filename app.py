# File: app.py
# This is the final "Milestone 4" version.
# It combines all steps into a single "Run Analysis" button.

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import io
from typing import Dict

# Import classes from your project files
from data_processor import FitnessDataProcessor
from modeler import ProphetTrendModeler, TsFreshFeatureModeler
from pipeline import AnomalyDetectionPipeline

# ============================================================================
# SAMPLE DATA GENERATOR (No changes here)
# ============================================================================

def create_sample_data_for_app() -> Dict[str, pd.DataFrame]:
    """Create sample data for all milestones."""
    
    # M1: Raw-like data
    # Heart Rate
    timestamps_hr = pd.date_range(start='2024-01-10 00:00:00', end='2024-01-17 23:59:00', freq='1min')
    base_hr = 65 + 5 * np.sin(np.linspace(0, 8 * np.pi, len(timestamps_hr))) # Daily cycle
    noise = np.random.normal(0, 2, len(timestamps_hr))
    hr_data = base_hr + noise
    
    # Inject threshold anomalies
    hr_data[1000:1015] = 130 # Tachycardia
    hr_data[2000:2015] = 35  # Bradycardia
    # Inject residual anomaly (deviates from sine wave)
    hr_data[3000:3030] = 95 
    
    heart_rate_df = pd.DataFrame({'timestamp': timestamps_hr, 'heart_rate': hr_data})
    
    # Steps
    timestamps_steps = pd.date_range(start='2024-01-10 00:00:00', end='2024-01-17 23:59:00', freq='10min')
    steps_data = np.zeros(len(timestamps_steps))
    # Simulate activity
    for i, ts in enumerate(timestamps_steps):
        if 8 <= ts.hour < 10 or 17 <= ts.hour < 19: # Morning/Evening activity
            steps_data[i] = np.random.randint(50, 200)
    
    steps_data[500] = 1500 # Unrealistic step anomaly
    steps_df = pd.DataFrame({'timestamp': timestamps_steps, 'step_count': steps_data})
    
    # Sleep
    sleep_dates = pd.date_range(start='2024-01-10', end='2024-01-17', freq='D')
    sleep_duration = np.random.normal(450, 30, len(sleep_dates))
    sleep_duration[2] = 150 # Too little sleep
    sleep_duration[5] = 800 # Too much sleep
    sleep_df = pd.DataFrame({'timestamp': sleep_dates, 'duration_minutes': sleep_duration, 'sleep_quality': np.random.randint(70, 95, len(sleep_dates))})

    # Let's create a "raw" CSV and JSON to be loaded
    raw_files = {
        'heart.csv': heart_rate_df.to_csv(index=False),
        'steps.csv': steps_df.to_csv(index=False),
        'sleep.csv': sleep_df.to_csv(index=False)
    }
    return raw_files


# ============================================================================
# MAIN STREAMLIT APP (Milestone 4 Version)
# ============================================================================

def main():
    st.set_page_config(
        page_title="FitPulse Anomaly Detector",
        page_icon="❤️‍🩹",
        layout="wide"
    )
    
    st.title("❤️‍🩹 FitPulse Health Anomaly Detection")
    st.markdown("Upload your fitness data (CSV or JSON) or use the sample data to find anomalies in your health patterns.")
    
    # --- Sidebar for Configuration ---
    st.sidebar.header("⚙️ Configuration")
    
    use_sample = st.sidebar.checkbox("Use Sample Data", value=True)
    
    uploaded_files_map = {}
    if not use_sample:
        # File uploader
        uploaded_files = st.sidebar.file_uploader(
            "Upload your fitness data (CSV or JSON)", 
            accept_multiple_files=True, 
            type=['csv', 'json']
        )
        if uploaded_files:
            for up_file in uploaded_files:
                # Store content for processing
                uploaded_files_map[up_file.name] = io.StringIO(up_file.getvalue().decode("utf-8"))
            st.sidebar.success(f"Loaded {len(uploaded_files_map)} files.")
        else:
            st.sidebar.info("Please upload data files to proceed.")
    
    st.sidebar.markdown("---")
    
    # --- A SINGLE BUTTON TO RUN EVERYTHING ---
    if st.sidebar.button("🚀 Run Full Analysis", type="primary"):
        
        # Check if we have data to process
        if not use_sample and not uploaded_files_map:
            st.sidebar.error("Please upload files first or check 'Use Sample Data'.")
            st.stop() # Stop execution if no data
            
        # Initialize all our classes
        processor = FitnessDataProcessor()
        prophet_modeler = ProphetTrendModeler()
        tsfresh_modeler = TsFreshFeatureModeler()
        pipeline = AnomalyDetectionPipeline()
        
        # 1. --- RUN MILESTONE 1 ---
        with st.spinner("Step 1/3: Processing data..."):
            files_to_process = {}
            if use_sample:
                st.info("Using sample data...")
                sample_data_files = create_sample_data_for_app()
                files_to_process = {name: io.StringIO(content) for name, content in sample_data_files.items()}
            else:
                files_to_process = uploaded_files_map
            
            m1_results = processor.run_complete_milestone1(files_to_process)
            
            if not m1_results.get('processed_data'):
                st.error("Data processing failed. No data to analyze. Please check your files.")
                st.stop()
            
            # Show M1 results
            st.subheader("Milestone 1: Data Processing Summary")
            st.dataframe(m1_results['summary_df'])

        # 2. --- RUN MILESTONE 2 ---
        with st.spinner("Step 2/3: Modeling trends and behaviors..."):
            processed_data = m1_results['processed_data']
            
            m2_prophet_results = prophet_modeler.run_complete_prophet_modeling(processed_data)
            m2_tsfresh_results = tsfresh_modeler.run_complete_feature_modeling(processed_data)
            
            m2_results = {**m2_prophet_results, **m2_tsfresh_results}

        # 3. --- RUN MILESTONE 3 ---
        with st.spinner("Step 3/3: Detecting anomalies..."):
            
            m3_results = pipeline.run_complete_milestone3(
                preprocessed_data=m1_results['processed_data'],
                prophet_forecasts=m2_results.get('forecasts'),
                cluster_labels=m2_results.get('cluster_labels'),
                feature_matrices=m2_results.get('feature_matrices')
            )
        
        st.balloons()
        st.success("🎉 Analysis Complete! Anomalies are highlighted below.")
        
        # Save results to session state so they persist
        st.session_state.m1_results = m1_results
        st.session_state.m2_results = m2_results
        st.session_state.m3_results = m3_results

    # --- Display Welcome Message ---
    else:
        if 'm3_results' not in st.session_state:
             st.info("Welcome! Configure your settings in the sidebar and click 'Run Full Analysis' to begin.")
        # If results exist, they will be displayed by the M3 pipeline code automatically.


if __name__ == "__main__":
    main()