# File: visualizer.py
# This is the corrected version. All x=['timestamp'] calls
# have been changed to x=df.index or x=slice.index

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict

class AnomalyVisualizer:
    """
    Creates interactive visualizations highlighting detected anomalies.
    """
    
    def __init__(self):
        self.color_scheme = {
            'normal': '#1f77b4',  # Blue
            'threshold': '#ff7f0e',  # Orange
            'residual': '#d62728',  # Red
            'cluster': '#9467bd',  # Purple
            'combined': '#e377c2'  # Pink
        }
    
    def plot_heart_rate_anomalies(self, df: pd.DataFrame, title: str = "Heart Rate Anomaly Detection"):
        """Plot heart rate data with all detected anomalies highlighted."""
        
        fig = go.Figure()
        
        # Check which anomaly columns exist
        has_threshold = 'threshold_anomaly' in df.columns
        has_residual = 'residual_anomaly' in df.columns
        has_cluster = 'cluster_anomaly' in df.columns # Not used in this plot, but good to know
        has_predicted = 'predicted' in df.columns
        
        # Plot normal data (baseline)
        normal_data = df.copy()
        if has_threshold:
            normal_data = normal_data[~normal_data['threshold_anomaly']]
        
        fig.add_trace(go.Scatter(
            x=normal_data.index, # <-- FIX HERE
            y=normal_data['heart_rate'],
            mode='lines',
            name='Normal Heart Rate',
            line=dict(color=self.color_scheme['normal'], width=1.5),
            hovertemplate='<b>Time:</b> %{x}<br><b>HR:</b> %{y} bpm<extra></extra>'
        ))
        
        # Plot predicted values if available
        if has_predicted:
            fig.add_trace(go.Scatter(
                x=df.index, # <-- FIX HERE
                y=df['predicted'],
                mode='lines',
                name='Predicted Trend (Prophet)',
                line=dict(color='lightgreen', width=2, dash='dash'),
                opacity=0.7,
                hovertemplate='<b>Time:</b> %{x}<br><b>Predicted:</b> %{y:.1f} bpm<extra></extra>'
            ))
            
            # Add confidence interval
            if 'yhat_upper' in df.columns and 'yhat_lower' in df.columns:
                fig.add_trace(go.Scatter(
                    x=df.index, # <-- FIX HERE
                    y=df['yhat_upper'],
                    mode='lines',
                    name='Upper Bound',
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ))
                
                fig.add_trace(go.Scatter(
                    x=df.index, # <-- FIX HERE
                    y=df['yhat_lower'],
                    mode='lines',
                    name='Confidence Interval',
                    line=dict(width=0),
                    fill='tonexty',
                    fillcolor='rgba(144, 238, 144, 0.2)',
                    hoverinfo='skip'
                ))
        
        # Plot threshold anomalies
        if has_threshold:
            threshold_anomalies = df[df['threshold_anomaly']]
            if len(threshold_anomalies) > 0:
                fig.add_trace(go.Scatter(
                    x=threshold_anomalies.index, # <-- FIX HERE
                    y=threshold_anomalies['heart_rate'],
                    mode='markers',
                    name='Threshold Anomalies',
                    marker=dict(
                        color=self.color_scheme['threshold'],
                        size=10,
                        symbol='x',
                        line=dict(width=2)
                    ),
                    hovertemplate='<b>⚠️ Threshold Anomaly</b><br>Time: %{x}<br>HR: %{y} bpm<extra></extra>'
                ))
        
        # Plot residual anomalies
        if has_residual:
            residual_anomalies = df[df['residual_anomaly']]
            if len(residual_anomalies) > 0:
                fig.add_trace(go.Scatter(
                    x=residual_anomalies.index, # <-- FIX HERE
                    y=residual_anomalies['heart_rate'],
                    mode='markers',
                    name='Model Deviation Anomalies',
                    marker=dict(
                        color=self.color_scheme['residual'],
                        size=12,
                        symbol='diamond',
                        line=dict(width=2, color='white')
                    ),
                    hovertemplate='<b>🔴 Model Deviation</b><br>Time: %{x}<br>HR: %{y} bpm<extra></extra>'
                ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title="Time",
            yaxis_title="Heart Rate (bpm)",
            hovermode='x unified',
            height=600,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            plot_bgcolor='rgba(240,240,240,0.5)',
            xaxis=dict(showgrid=True, gridwidth=1, gridcolor='white'),
            yaxis=dict(showgrid=True, gridwidth=1, gridcolor='white')
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def plot_steps_anomalies(self, df: pd.DataFrame, title: str = "Step Count Anomaly Detection"):
        """Plot step count data with anomalies."""
        
        fig = go.Figure()
        
        has_threshold = 'threshold_anomaly' in df.columns
        has_predicted = 'predicted' in df.columns
        
        # Normal data
        normal_data = df.copy()
        if has_threshold:
            normal_data = normal_data[~normal_data['threshold_anomaly']]
        
        fig.add_trace(go.Bar(
            x=normal_data.index, # <-- FIX HERE
            y=normal_data['step_count'],
            name='Normal Step Count',
            marker_color=self.color_scheme['normal'],
            opacity=0.7,
            hovertemplate='<b>Time:</b> %{x}<br><b>Steps:</b> %{y}<extra></extra>'
        ))
        
        # Predicted trend
        if has_predicted:
            fig.add_trace(go.Scatter(
                x=df.index, # <-- FIX HERE
                y=df['predicted'],
                mode='lines',
                name='Predicted Trend',
                line=dict(color='orange', width=3, dash='dot'),
                hovertemplate='<b>Predicted:</b> %{y:.0f} steps<extra></extra>'
            ))
        
        # Threshold anomalies
        if has_threshold:
            anomalies = df[df['threshold_anomaly']]
            if len(anomalies) > 0:
                fig.add_trace(go.Scatter(
                    x=anomalies.index, # <-- FIX HERE
                    y=anomalies['step_count'],
                    mode='markers',
                    name='Anomalies',
                    marker=dict(
                        color='red',
                        size=15,
                        symbol='star',
                        line=dict(width=2, color='darkred')
                    ),
                    hovertemplate='<b>⚠️ Anomaly</b><br>Time: %{x}<br>Steps: %{y}<extra></extra>'
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Time",
            yaxis_title="Step Count",
            hovermode='x unified',
            height=500,
            showlegend=True,
            barmode='overlay'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def plot_sleep_anomalies(self, df: pd.DataFrame, title: str = "Sleep Pattern Anomaly Detection"):
        """Plot sleep duration data with anomalies."""
        
        fig = go.Figure()
        
        has_threshold = 'threshold_anomaly' in df.columns
        
        # Create a plot-friendly copy
        df_plot = df.copy()
        
        # Convert minutes to hours for better readability
        df_plot['duration_hours'] = df_plot['duration_minutes'] / 60
        
        # Normal sleep
        normal_data = df_plot.copy()
        if has_threshold:
            normal_data = normal_data[~normal_data['threshold_anomaly']]
        
        fig.add_trace(go.Scatter(
            x=normal_data.index, # <-- FIX HERE
            y=normal_data['duration_hours'],
            mode='lines+markers',
            name='Normal Sleep Duration',
            line=dict(color=self.color_scheme['normal'], width=2),
            marker=dict(size=8),
            fill='tozeroy',
            fillcolor='rgba(31, 119, 180, 0.2)',
            hovertemplate='<b>Date:</b> %{x}<br><b>Sleep:</b> %{y:.1f} hours<extra></extra>'
        ))
        
        # Add reference lines
        fig.add_hline(y=7, line_dash="dash", line_color="green", 
                      annotation_text="Recommended (7h)", annotation_position="right")
        fig.add_hline(y=3, line_dash="dash", line_color="red", 
                      annotation_text="Minimum (3h)", annotation_position="right")
        fig.add_hline(y=12, line_dash="dash", line_color="red", 
                      annotation_text="Maximum (12h)", annotation_position="right")
        
        # Anomalies
        if has_threshold:
            anomalies = df_plot[df_plot['threshold_anomaly']]
            if len(anomalies) > 0:
                fig.add_trace(go.Scatter(
                    x=anomalies.index, # <-- FIX HERE
                    y=anomalies['duration_hours'],
                    mode='markers',
                    name='Sleep Anomalies',
                    marker=dict(
                        color='red',
                        size=15,
                        symbol='circle-open',
                        line=dict(width=3)
                    ),
                    hovertemplate='<b>⚠️ Unusual Sleep</b><br>Date: %{x}<br>Duration: %{y:.1f} hours<extra></extra>'
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Sleep Duration (hours)",
            hovermode='x unified',
            height=500,
            showlegend=True,
            yaxis=dict(range=[0, 14])
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_anomaly_summary_dashboard(self, all_reports: Dict):
        """Create a comprehensive dashboard showing all anomaly detection results."""
        
        st.subheader("📊 Anomaly Detection Summary Dashboard")
        
        # Collect all anomaly counts
        total_anomalies = 0
        detection_methods = []
        
        for data_type, reports in all_reports.items():
            for method, report in reports.items():
                if 'anomalies_detected' in report:
                    total_anomalies += report['anomalies_detected']
                    detection_methods.append({
                        'Data Type': data_type.replace('_', ' ').title(),
                        'Method': report.get('method', method),
                        'Anomalies': report['anomalies_detected'],
                        'Percentage': f"{report.get('anomaly_percentage', 0):.2f}%"
                    })
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Anomalies Detected", total_anomalies)
        
        with col2:
            st.metric("Detection Methods Used", len(set([d['Method'] for d in detection_methods])))
        
        with col3:
            data_types = len(set([d['Data Type'] for d in detection_methods]))
            st.metric("Data Types Analyzed", data_types)
        
        # Detailed table
        if detection_methods:
            st.subheader("Anomaly Detection Breakdown")
            summary_df = pd.DataFrame(detection_methods)
            st.dataframe(summary_df, use_container_width=True)
            
            # Create comparison bar chart
            fig = go.Figure()
            
            for method in summary_df['Method'].unique():
                method_data = summary_df[summary_df['Method'] == method]
                fig.add_trace(go.Bar(
                    name=method,
                    x=method_data['Data Type'],
                    y=method_data['Anomalies'],
                    text=method_data['Anomalies'],
                    textposition='auto'
                ))
            
            fig.update_layout(
                title="Anomalies Detected by Method and Data Type",
                xaxis_title="Data Type",
                yaxis_title="Number of Anomalies",
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)