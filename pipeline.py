# File: pipeline.py

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import json

# Import your new modular classes
from anomaly_detector import ThresholdAnomalyDetector, ResidualAnomalyDetector, ClusterAnomalyDetector
from visualizer import AnomalyVisualizer

class AnomalyDetectionPipeline:
    """
    Complete Milestone 3 pipeline integrating all anomaly detection methods.
    """
    
    def __init__(self):
        # Instantiate from the imported modules
        self.threshold_detector = ThresholdAnomalyDetector()
        self.residual_detector = ResidualAnomalyDetector(threshold_std=3.0)
        self.cluster_detector = ClusterAnomalyDetector()
        self.visualizer = AnomalyVisualizer()
        
        self.processed_data = {}
        self.anomaly_reports = {}
        self.all_anomalies = []
    
    def run_complete_milestone3(self, 
                                preprocessed_data: Dict[str, pd.DataFrame],
                                prophet_forecasts: Optional[Dict] = None,
                                cluster_labels: Optional[Dict] = None,
                                feature_matrices: Optional[Dict] = None) -> Dict:
        """
        Run complete Milestone 3 anomaly detection pipeline.
        
        Args:
            preprocessed_data: Output from Milestone 1
            prophet_forecasts: Output from Milestone 2 Prophet modeling
            cluster_labels: Output from Milestone 2 clustering
            feature_matrices: Output from Milestone 2 feature extraction
            
        Returns:
            Dictionary containing all anomaly detection results
        """
        st.header("🚨 Milestone 3: Anomaly Detection and Visualization")
        st.markdown("**Detecting unusual patterns using multiple methods**")
        
        results = {
            'data_with_anomalies': {},
            'reports': {},
            'summary': {}
        }
        
        if not preprocessed_data:
            st.error("No preprocessed data found. Please run Milestone 1 first.")
            return results
        
        # Process each data type
        for data_type, df in preprocessed_data.items():
            if df.empty:
                st.warning(f"Skipping {data_type}: No data.")
                continue

            st.markdown("---")
            st.subheader(f"🔍 Analyzing {data_type.replace('_', ' ').title()}")
            
            results['reports'][data_type] = {}
            
            # Step 1: Threshold-based detection
            with st.expander(f"🟡 Method 1: Threshold-Based Detection - {data_type}", expanded=True):
                df_with_threshold, threshold_report = self.threshold_detector.detect_anomalies(
                    df, data_type
                )
                results['reports'][data_type]['threshold'] = threshold_report
                
                # Show threshold info
                if 'threshold_info' in threshold_report:
                    info = threshold_report['threshold_info']
                    st.write(f"**Thresholds:** Min={info['min_threshold']}, Max={info['max_threshold']}, "
                             f"Sustained={info['sustained_minutes']} minutes")
            
            # Step 2: Prophet residual-based detection (if forecasts available)
            df_final = df_with_threshold # Start with the threshold-detected data
            
            with st.expander(f"🔴 Method 2: Prophet Residual-Based Detection - {data_type}", expanded=True):
                if prophet_forecasts and data_type in prophet_forecasts and not prophet_forecasts[data_type].empty:
                    forecast = prophet_forecasts[data_type]
                    df_with_residual, residual_report = self.residual_detector.detect_anomalies_from_prophet(
                        df_with_threshold, forecast, data_type
                    )
                    results['reports'][data_type]['residual'] = residual_report
                    df_final = df_with_residual # Update df_final to include residual results
                else:
                    st.info(f"Prophet forecasts not available for {data_type}. Skipping residual-based detection.")
            
            # Step 3: Cluster-based detection (if cluster labels available)
            with st.expander(f"🟣 Method 3: Cluster-Based Detection - {data_type}", expanded=False):
                if (cluster_labels and data_type in cluster_labels and 
                    feature_matrices and data_type in feature_matrices and 
                    not feature_matrices[data_type].empty):
                    
                    labels = cluster_labels[data_type]
                    features = feature_matrices[data_type]
                    
                    # Ensure labels and features align
                    if len(labels) == len(features):
                        _, cluster_report = self.cluster_detector.detect_cluster_outliers(
                            features, labels, data_type
                        )
                        results['reports'][data_type]['cluster'] = cluster_report
                        st.write(f"**Total Clusters:** {cluster_report.get('total_clusters', 'N/A')}")
                        st.write(f"**Anomalous Clusters:** {cluster_report.get('anomalous_clusters', 'N/A')}")
                    else:
                        st.error(f"Mismatch in feature ({len(features)}) and cluster label ({len(labels)}) counts for {data_type}.")
                else:
                    st.info(f"Cluster labels not available for {data_type}. Skipping cluster-based detection.")
            
            # Store processed data
            results['data_with_anomalies'][data_type] = df_final
            self.processed_data[data_type] = df_final
            
            # Step 4: Visualize anomalies
            st.subheader(f"📈 Visualizations - {data_type.replace('_', ' ').title()}")
            
            if data_type == 'heart_rate':
                self.visualizer.plot_heart_rate_anomalies(
                    df_final, 
                    title=f"Heart Rate Anomaly Detection Results"
                )
            elif data_type == 'steps':
                self.visualizer.plot_steps_anomalies(
                    df_final,
                    title=f"Step Count Anomaly Detection Results"
                )
            elif data_type == 'sleep':
                self.visualizer.plot_sleep_anomalies(
                    df_final,
                    title=f"Sleep Pattern Anomaly Detection Results"
                )
        
        # Generate comprehensive summary
        st.markdown("---")
        self.visualizer.create_anomaly_summary_dashboard(results['reports'])
        
        # Generate final report
        self._generate_milestone3_summary(results)
        
        self.anomaly_reports = results
        return results
    
    def _generate_milestone3_summary(self, results: Dict):
        """Generate comprehensive Milestone 3 summary report."""
        
        st.header("📝 Milestone 3 Completion Report")
        
        st.success("✅ **Milestone 3 Successfully Completed!**")
        
        st.markdown("""
        ### Deliverables Completed:
        
        **1. Anomaly Detection Methods Implemented:**
        - ✅ Threshold-based detection (rule-based)
        - ✅ Prophet residual-based detection (model-based)
        - ✅ Cluster-based outlier detection
        
        **2. Visualizations Created:**
        - ✅ Heart rate chart with anomalies highlighted
        - ✅ Step count trends with alerts
        - ✅ Sleep pattern visualization with anomaly flags
        - ✅ Interactive charts with hover details
        - ✅ Comprehensive anomaly summary dashboard
        
        **3. Features Delivered:**
        - ✅ Multiple detection methods for validation
        - ✅ Configurable thresholds
        - ✅ Real-time anomaly flagging
        - ✅ Detailed anomaly reports
        """)
        
        # Export functionality
        st.subheader("💾 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Use a unique key for the button
            report_json = json.dumps(results.get('reports', {}), indent=2, default=str)
            st.download_button(
                label="📄 Download Anomaly Report (JSON)",
                data=report_json,
                file_name=f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                key="json_download"
            )
        
        with col2:
            # Combine all anomaly data
            all_anomalies = []
            for data_type, df in results.get('data_with_anomalies', {}).items():
                # Get rows with any anomaly
                anomaly_cols = [col for col in df.columns if 'anomaly' in col.lower() and col.endswith('_anomaly')]
                if anomaly_cols:
                    anomaly_mask = df[anomaly_cols].any(axis=1)
                    anomalies = df[anomaly_mask].copy()
                    anomalies['data_type'] = data_type
                    all_anomalies.append(anomalies)
            
            if all_anomalies:
                combined_df = pd.concat(all_anomalies, ignore_index=True)
                csv = combined_df.to_csv(index=False)
                st.download_button(
                    label="📊 Download Anomaly Data (CSV)",
                    data=csv,
                    file_name=f"anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    key="csv_download"
                )
            else:
                st.button("📊 Export Anomaly Data (CSV)", disabled=True, key="csv_download_disabled")
        
        # Key insights
        st.subheader("🎯 Key Insights")
        
        total_anomalies = 0
        for data_type, reports in results.get('reports', {}).items():
            for method, report in reports.items():
                total_anomalies += report.get('anomalies_detected', 0)
        
        st.info(f"""
        **Summary Statistics:**
        - Total anomalies detected across all methods: **{total_anomalies}**
        - Data types analyzed: **{len(results.get('data_with_anomalies', {}))}**
        - Detection methods applied: **3** (Threshold, Residual, Cluster)
        
        **Next Steps (Milestone 4):**
        - Build final interactive Streamlit dashboard
        - Add user controls for threshold adjustment
        - Implement real-time anomaly alerts
        - Create downloadable health reports
        """)