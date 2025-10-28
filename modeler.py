# File: modeler.py
# This is the complete, corrected code.
# Part 1 (ProphetTrendModeler) is UNCHANGED.
# Part 2 (TsFreshFeatureModeler) has been FIXED to solve the TypeError.

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, Tuple

# --- Imports for Prophet ---
from prophet import Prophet
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- Imports for TSFresh/Clustering ---
from tsfresh import extract_features
from tsfresh.utilities.dataframe_functions import impute
from tsfresh.feature_extraction import ComprehensiveFCParameters, MinimalFCParameters
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import plotly.express as px

# -----------------------------------------------------------------
# CLASS 1: PROPHET TREND MODELER (UNCHANGED, AS REQUESTED)
# -----------------------------------------------------------------

class ProphetTrendModeler:
    """Model time-series trends using Facebook Prophet."""
    
    def __init__(self):
        self.models = {}
        self.forecasts = {}
        self.residuals = {}
        self.original_metric_cols = {}

    def fit_and_predict(self, df: pd.DataFrame, data_type: str, forecast_periods: int = 100) -> Tuple[pd.DataFrame, Dict]:
        st.info(f"Modeling trends for {data_type} data with Prophet...")
        report = {'data_type': data_type, 'success': False}
        
        try:
            metric_columns = {'heart_rate': 'heart_rate', 'steps': 'step_count', 'sleep': 'duration_minutes'}
            metric_col = metric_columns.get(data_type)
            if not metric_col or metric_col not in df.columns:
                st.error(f"Cannot find metric column for {data_type}.")
                return pd.DataFrame(), report
                
            self.original_metric_cols[data_type] = metric_col
            
            # Prepare data for Prophet
            df_prophet = df.reset_index()[['timestamp', metric_col]]
            df_prophet = df_prophet.rename(columns={'timestamp': 'ds', metric_col: 'y'})
            
            # Instantiate and fit model
            model = Prophet(
                yearly_seasonality='auto',
                weekly_seasonality='auto',
                daily_seasonality='auto',
                changepoint_prior_scale=0.05
            )
            model.fit(df_prophet)
            
            # Create future dataframe
            future = model.make_future_dataframe(periods=forecast_periods)
            forecast = model.predict(future)
            
            report['success'] = True
            report['model'] = model
            return forecast, report
            
        except Exception as e:
            st.error(f"Prophet modeling failed for {data_type}: {e}")
            return pd.DataFrame(), report

    def _visualize_forecast(self, forecast: pd.DataFrame, data_type: str, model: Prophet):
        """Display Prophet forecast plot."""
        try:
            fig = model.plot(forecast)
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error plotting Prophet forecast: {e}")

    def run_complete_prophet_modeling(self, processed_data: Dict[str, pd.DataFrame]) -> Dict:
        """
        The main orchestrator for Milestone 2 (Prophet).
        This is the function `app.py` is looking for.
        """
        st.header("📈 Milestone 2 (Part 1): Trend Modeling")
        self.models = {}
        self.forecasts = {}
        
        for data_type, df in processed_data.items():
            if data_type == 'sleep': # Prophet is not ideal for daily summary data
                st.info("Skipping Prophet modeling for 'sleep' data (daily summaries).")
                continue
            
            if df.empty or len(df) < 20: # Need sufficient data
                st.warning(f"Skipping Prophet for {data_type}: insufficient data.")
                continue
                
            st.subheader(f"Prophet Forecast: {data_type.replace('_', ' ').title()}")
            
            # 1. Fit and Predict
            # Using 1-day forecast for speed
            forecast_df, report = self.fit_and_predict(df, data_type, forecast_periods=1) 
            
            if report['success']:
                self.models[data_type] = report['model']
                self.forecasts[data_type] = forecast_df
                
                # 2. Visualize
                self._visualize_forecast(forecast_df, data_type, report['model'])
            else:
                st.error(f"Prophet modeling failed for {data_type}.")
        
        st.success("✅ Milestone 2 (Prophet) complete!")
        # Return all results
        return {
            'models': self.models,
            'forecasts': self.forecasts
        }

# -----------------------------------------------------------------
# CLASS 2: TSFRESH FEATURE MODELER (MODIFIED TO FIX THE ERROR)
# -----------------------------------------------------------------

class TsFreshFeatureModeler:
    """
    Extracts features using TSFresh and performs clustering.
    """
    
    def __init__(self, n_clusters=4, cluster_method='kmeans'):
        self.n_clusters = n_clusters
        self.cluster_method = cluster_method
        self.feature_matrices = {}
        self.cluster_labels = {}
        self.cluster_models = {}
        self.scalers = {}
    
    def run_complete_feature_modeling(self, processed_data: Dict[str, pd.DataFrame]) -> Dict:
        """
        Runs the full feature extraction and clustering pipeline for M2.
        """
        st.header("📊 Milestone 2 (Part 2): Feature Extraction & Clustering")
        
        for data_type, df in processed_data.items():
            if data_type == 'sleep':
                st.info("Skipping feature extraction for 'sleep' data (not time-series).")
                continue
            
            if df.empty or len(df) < 50: # Need more data for windowing
                st.warning(f"Skipping feature extraction for {data_type}: insufficient data.")
                continue

            st.subheader(f"Clustering Behavioral Patterns: {data_type.replace('_', ' ').title()}")
            
            # 1. Create time-series windows
            #    This function is now corrected.
            windowed_df = self._create_sliding_windows(df, data_type)
            
            if windowed_df is None or windowed_df.empty:
                st.warning(f"Could not create windows for {data_type}.")
                continue
                
            # 2. Extract TSFresh features
            features = self._extract_tsfresh_features(windowed_df, data_type)
            
            if features is None or features.empty:
                st.warning(f"Could not extract features for {data_type}.")
                continue
                
            self.feature_matrices[data_type] = features
            
            # 3. Perform clustering
            labels, model = self._perform_clustering(features, data_type)
            self.cluster_labels[data_type] = labels
            self.cluster_models[data_type] = model
            
            # 4. Visualize clusters
            self._visualize_clusters(features, labels, data_type)
            
        st.success("✅ Milestone 2 (Clustering) complete!")
        return {
            'feature_matrices': self.feature_matrices,
            'cluster_labels': self.cluster_labels,
            'cluster_models': self.cluster_models
        }

    # --- THIS FUNCTION IS NOW FIXED ---
    def _create_sliding_windows(self, df: pd.DataFrame, data_type: str, window_size: str = '1H', step_size: str = '30min') -> pd.DataFrame:
        """Create sliding windows for feature extraction."""
        st.info(f"Creating sliding windows ({window_size}) for {data_type}...")
        
        metric_col = {'heart_rate': 'heart_rate', 'steps': 'step_count'}.get(data_type)
        if not metric_col:
            return None
            
        # Ensure timestamp is the index
        if not isinstance(df.index, pd.DatetimeIndex):
            df = df.set_index('timestamp')
            
        df = df[[metric_col]].dropna() # Ensure we're working with clean data
        
        try:
            window_td = pd.to_timedelta(window_size)
            step_td = pd.to_timedelta(step_size)
            min_periods = 5 # A window must have at least 5 data points
        except Exception as e:
            st.error(f"Invalid window_size or step_size: {e}")
            return None

        start_time = df.index.min()
        end_time = df.index.max()
        
        all_window_data = []
        window_id = 0
        
        current_time = start_time
        
        # Iterate through the data creating windows
        while current_time + window_td <= end_time:
            # Define the window
            window_start = current_time
            window_end = current_time + window_td
            
            # Slice the data
            window_df = df.loc[window_start:window_end]
            
            # Check if window is valid
            if not window_df.empty and len(window_df) >= min_periods:
                # Format for TSFresh
                window_data = window_df[metric_col].values
                temp_df = pd.DataFrame({
                    'id': window_id,
                    # Create a relative time index for TSFresh
                    'time': range(len(window_data)), 
                    'value': window_data
                })
                all_window_data.append(temp_df)
                window_id += 1
                
            # Move to the next window start time
            current_time += step_td
            
        if not all_window_data:
            st.warning("No valid windows found after processing. Data might be too sparse or short.")
            return None
            
        st.success(f"Created {window_id} sliding windows.")
        return pd.concat(all_window_data)

    def _extract_tsfresh_features(self, windowed_df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """Extract features using tsfresh."""
        st.info(f"Extracting TSFresh features for {data_type}...")
        
        try:
            # Use minimal settings for speed
            settings = MinimalFCParameters()
            
            features_extracted = extract_features(
                windowed_df, 
                column_id='id', 
                column_sort='time', 
                column_value='value',
                default_fc_parameters=settings,
                impute_function=impute,
                n_jobs=1 # Use 1 job to avoid memory issues
            )
            
            st.success(f"Extracted {features_extracted.shape[1]} features for {features_extracted.shape[0]} windows.")
            return features_extracted
            
        except Exception as e:
            st.error(f"TSFresh feature extraction failed: {e}")
            return None

    def _perform_clustering(self, feature_matrix: pd.DataFrame, data_type: str) -> Tuple[np.ndarray, object]:
        """Scale features and perform clustering."""
        st.info(f"Performing clustering ({self.cluster_method}) on {data_type} features...")
        
        # Scale features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(feature_matrix)
        self.scalers[data_type] = scaler
        
        if self.cluster_method == 'kmeans':
            model = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        else: # dbscan
            model = DBSCAN(eps=0.5, min_samples=5) # Default params
            
        labels = model.fit_predict(features_scaled)
        
        # Calculate silhouette score
        try:
            if len(np.unique(labels)) > 1:
                score = silhouette_score(features_scaled, labels)
                st.metric(label="Clustering Silhouette Score", value=f"{score:.3f}")
            else:
                st.warning("Only one cluster found. Silhouette score cannot be calculated.")
        except Exception as e:
            st.warning(f"Could not calculate silhouette score: {e}")

        return labels, model

    def _visualize_clusters(self, feature_matrix: pd.DataFrame, labels: np.ndarray, data_type: str):
        """Visualize high-dimensional clusters using PCA."""
        st.info("Visualizing clusters using PCA (2 Components)...")
        
        # Scale features (must be done before PCA)
        features_scaled = self.scalers[data_type].transform(feature_matrix)
        
        reducer = PCA(n_components=2, random_state=42)
        features_reduced = reducer.fit_transform(features_scaled)
        
        df_viz = pd.DataFrame({'Component 1': features_reduced[:, 0], 'Component 2': features_reduced[:, 1], 'Cluster': labels.astype(str)})
        
        fig = px.scatter(
            df_viz, x='Component 1', y='Component 2', color='Cluster',
            title=f"Cluster Visualization ({self.cluster_method.upper()}) for {data_type.replace('_', ' ').title()}",
            color_discrete_sequence=px.colors.qualitative.Vivid
        )
        fig.update_traces(marker=dict(size=8, opacity=0.8))
        st.plotly_chart(fig, use_container_width=True)
        
        self._show_cluster_statistics(labels)

    def _show_cluster_statistics(self, labels: np.ndarray):
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        cluster_stats = pd.DataFrame({
            'Cluster ID': unique_labels.astype(str),
            'Size (windows)': counts
        })
        cluster_stats = cluster_stats.sort_values('Size (windows)', ascending=False)
        
        st.write("**Cluster Statistics:**")
        st.dataframe(cluster_stats)
        
        fig_bar = px.bar(
            cluster_stats, x='Cluster ID', y='Size (windows)', color='Cluster ID',
            title="Distribution of Data Windows per Cluster"
        )
        st.plotly_chart(fig_bar, use_container_width=True)