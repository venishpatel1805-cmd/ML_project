# AI House Price Prediction System

An end-to-end Machine Learning web application built with **Python**, **Scikit-learn**, **Pandas**, **Matplotlib**, and **Streamlit** to predict residential house prices and visualize key market valuation drivers.

## Project Files (Submission Checklist)
- `app.py` — Complete Python source code and Streamlit web application.
- `house_prices_dataset.csv` — Housing dataset (1,200 property records across 12 features).
- `requirements.txt` — Required Python packages.
- `House_Price_Prediction_Project_Report.pdf` — Project overview report with UI and output screenshots.

## Features
- **Interactive Price Predictor**: Adjust area, bedrooms, bathrooms, stories, garage spaces, year built, location tier, property condition, city-center distance, and amenities to get an instant valuation and expected price range.
- **Multi-Model Comparison**: Trains and compares **Gradient Boosting Regressor**, **Random Forest Regressor**, and **Linear Regression** using R², MAE, and RMSE.
- **Visual Analytics**: Actual vs. Predicted scatter plots, top feature importance charts, price distribution histograms, and location tier comparisons.
- **Comparable Market Listings**: Displays the top 5 most similar houses from the dataset for price benchmarking.

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the Streamlit web app:
   ```bash
   streamlit run app.py
   ```
