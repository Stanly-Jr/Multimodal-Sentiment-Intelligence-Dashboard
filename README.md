# Multimodal Sentiment Intelligence Dashboard

A comprehensive Business Intelligence (BI) dashboard built with Plotly Dash to visualize multimodal sentiment analysis data. This tool correlates customer sentiment (derived from text and facial expressions) with weekly sales and engagement metrics to automatically generate actionable business recommendations.

## Overview

This project provides a highly interactive web application designed to track and analyze brand performance across multiple product lines (Original, Samsung, and Apple). By aggregating 1,000+ row datasets of continuous synthetic real-world city distributions, the dashboard provides a complete picture of how public sentiment impacts the bottom line. 

It visualizes the outputs of multimodal machine learning models—such as LSTMs for text-based review analysis and fine-tuned MobileNetV2 models for facial expression recognition (FER-2013)—allowing stakeholders to explore data geographically, chronologically, and visually.

## Features

* **Automated Insights Engine:** Dynamically calculates weekly correlation coefficients between sales, engagement, and positive sentiment, generating specific scaling risks or growth recommendations.
* **Multimodal Gallery:** An interactive, zoomable image gallery displaying customer images alongside their respective text reviews and predicted emotion/sentiment.
* **Geographic Heatmap:** A Mapbox-powered visualization mapping aggregate sentiment scores across major cities.
* **Trend Tracking:** Dual-axis line charts comparing revenue and engagement against sentiment shifts over time.
* **Responsive UI:** A clean, dark-mode aesthetic utilizing Dash Bootstrap Components with dynamic filtering by date range, city, and sentiment.

## Installation & Setup

Follow these steps to get the dashboard running on your local machine.

### 1. Clone the Repository and install dependencies

### 2. Prepare the Data Directory
Ensure your datasets are placed in a data/ directory at the root of the project. You will need to update the file paths in MSID.py to point to these relative paths instead of absolute local paths.
You also have to update the paths inside the csv file as well which points to the images

### 3. Run the Application

```bash
python MSID.py

