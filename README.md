# FitPulse Health Anomaly Detection System

## Description
This project implements an end-to-end pipeline in Python to detect health anomalies (heart rate, steps, sleep) from fitness tracker data (CSV/JSON). It uses Streamlit for the dashboard, Pandas for data processing, Prophet for trend modeling, TSFresh/KMeans for behavioral clustering, and multiple methods for anomaly detection.

## How to Run

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-link>
    cd <your-repo-folder>
    ```
2.  **Install dependencies:** (You might need to create this file)
    ```bash
    pip install -r requirements.txt 
    ``` 
    *(Include libraries like streamlit, pandas, numpy, prophet, tsfresh, scikit-learn, plotly)*
3.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```
4.  **Interact with the app:**
    * Use the sidebar to upload your own CSV/JSON files (like `heart .csv` and `sample_fitness_data.json` included) or use the built-in sample data.
    * Click "Run Full Analysis" to see the results.

## File Structure
* `app.py`: Main Streamlit dashboard application (Milestone 4).
* `data_processor.py`: Handles data loading and cleaning (Milestone 1).
* `modeler.py`: Contains ProphetTrendModeler and TsFreshFeatureModeler (Milestone 2).
* `pipeline.py`: Orchestrates the anomaly detection steps (Milestone 3).
* `anomaly_detector.py`: Contains Threshold, Residual, and Cluster anomaly detection logic (Milestone 3).
* `visualizer.py`: Generates plots and the final dashboard summary (Milestone 3 & 4).
* `heart .csv`, `sample_fitness_data.json`: Sample data files for testing.# fitpulse_health_anamoly-detection
