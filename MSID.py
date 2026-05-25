import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import base64
import re
from dash import Dash, dcc, html, Input, Output, clientside_callback, State, callback_context
import dash_bootstrap_components as dbc

# Fallback placeholder image (1x1 transparent PNG)
FALLBACK_IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGMAAQAABQABDQottAAAAABJRU5ErkJggg=="

# Load data from CSV files for Original, Samsung, and Apple
datasets = {
    'Original': {
        'reviews': r"C:\Users\Stanly\Desktop\Desktop_Files\review_new.csv",
        'sales': r"C:\Users\Stanly\Desktop\Desktop_Files\sales3.csv",
        'images': r"C:\Users\Stanly\Desktop\Desktop_Files\reviews_with_images_new.csv"
    },
    'Samsung': {
        'reviews': r"C:\Users\Stanly\Desktop\Desktop_Files\samsung_reviews.csv",
        'sales': r"C:\Users\Stanly\Desktop\Desktop_Files\samsung_sales.csv",
        'images': r"C:\Users\Stanly\Desktop\Desktop_Files\samsung_reviews_with_images_new.csv"
    },
    'Apple': {
        'reviews': r"C:\Users\Stanly\Desktop\Desktop_Files\apple_reviews.csv",
        'sales': r"C:\Users\Stanly\Desktop\Desktop_Files\apple_sales.csv",
        'images': r"C:\Users\Stanly\Desktop\Desktop_Files\apple_reviews_with_images_new.csv"
    }
}

# Load and process datasets
dataframes = {}
for dataset_name, paths in datasets.items():
    try:
        reviews_df = pd.read_csv(paths['reviews'])
        sales_df = pd.read_csv(paths['sales'])
        reviews_images_df = pd.read_csv(paths['images'])
        
        # Convert date columns to datetime
        reviews_df['date'] = pd.to_datetime(reviews_df['date'], errors='coerce')
        sales_df['date'] = pd.to_datetime(sales_df['date'], errors='coerce')
        reviews_images_df['date'] = pd.to_datetime(reviews_images_df['date'], errors='coerce')
        
        # Drop rows with invalid dates
        reviews_df = reviews_df.dropna(subset=['date'])
        sales_df = sales_df.dropna(subset=['date'])
        reviews_images_df = reviews_images_df.dropna(subset=['date'])
        
        # Add week column for aggregation
        reviews_df['week'] = reviews_df['date'].dt.to_period('W').apply(lambda x: x.start_time)
        sales_df['week'] = sales_df['date'].dt.to_period('W').apply(lambda x: x.start_time)
        reviews_images_df['week'] = reviews_images_df['date'].dt.to_period('W').apply(lambda x: x.start_time)
        
        # Store processed dataframes
        dataframes[dataset_name] = {
            'reviews': reviews_df,
            'sales': sales_df,
            'images': reviews_images_df
        }
    except Exception as e:
        print(f"Error loading CSV files for {dataset_name}: {e}")
        raise

# Function to encode image to base64
def encode_image(image_path):
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode()
    except Exception:
        return None

# Pre-encode images for all datasets
for dataset_name in dataframes:
    df = dataframes[dataset_name]['images']
    df['image_b64'] = df['image_path'].apply(encode_image)
    df = df.dropna(subset=['image_b64'])
    if 'review' not in df.columns:
        df = pd.merge(
            df,
            dataframes[dataset_name]['reviews'][['review_id', 'review']],
            on='review_id',
            how='left'
        ).fillna({'review': 'No review available'})
    dataframes[dataset_name]['images'] = df

# City coordinates for Geo Heatmap
city_coords = {
    'Bangalore': {'lat': 12.9716, 'lon': 77.5946},
    'Delhi': {'lat': 28.7041, 'lon': 77.1025},
    'Mumbai': {'lat': 19.0760, 'lon': 72.8777},
    'Chennai': {'lat': 13.0827, 'lon': 80.2707},
    'Hyderabad': {'lat': 17.3850, 'lon': 78.4867}
}

# Starry Night theme color palette
COLORS = {
    'positive': '#4FD1C7',  # Teal for positive
    'negative': '#F472B6',  # Pink for negative
    'neutral': '#A7A7A7',   # Gray for neutral
    'sales': '#06B6D4',     # Cyan for sales
    'engagement': '#8B5CF6',# Purple for engagement
    'text': '#F3F4F6',      # Off-white for text
    'background': '#111827',# Dark slate for background
    'card': '#1F2937',      # Darker slate for cards
    'accent': '#3B82F6',    # Blue for accents
    'gradient_start': '#1E3A8A',  # Dark blue for gradient
    'gradient_end': '#1E40AF'     # Lighter blue for gradient
}

# Function to generate insights and recommendations
def generate_insights_and_recommendations(filtered_reviews, filtered_sales, selected_city, selected_sentiment):
    if filtered_reviews.empty or filtered_sales.empty:
        return ["No data available for analysis."], ["Cannot provide recommendations without data."]

    insights = []
    recommendations = []

    sentiment_counts = filtered_reviews.groupby(['date', 'sentiment']).size().unstack(fill_value=0).fillna(0)
    sentiment_counts['total_reviews'] = sentiment_counts.sum(axis=1)
    sentiment_counts['positive_percent'] = (sentiment_counts.get('Positive', 0) / sentiment_counts['total_reviews'].replace(0, 1)) * 100
    sentiment_df = sentiment_counts[['positive_percent']].reset_index()

    df_metrics = pd.merge(filtered_sales, sentiment_df, on='date', how='inner')
    df_reviews = filtered_reviews

    if df_metrics.empty:
        return ["No overlapping data between reviews and sales for the selected filters."], ["Cannot provide recommendations due to insufficient data."]

    insights.append("Insight 1 (Weekly Correlation Analysis):")
    df_weekly_grouped = df_metrics.set_index('date')
    weekly_df = df_weekly_grouped.groupby(pd.Grouper(level=0, freq='W')).agg(
        weekly_sales=('total_sales', 'sum'),
        weekly_engagement=('engagement', 'sum'),
        weekly_positive_percent=('positive_percent', 'mean')
    ).reset_index()

    weekly_corr_sales_sentiment = weekly_df['weekly_sales'].corr(weekly_df['weekly_positive_percent'])
    weekly_corr_engagement_sentiment = weekly_df['weekly_engagement'].corr(weekly_df['weekly_positive_percent'])

    insights.append(f"Weekly Sales vs. Sentiment correlation is {weekly_corr_sales_sentiment:.3f}.")
    insights.append(f"Weekly Engagement vs. Sentiment correlation is {weekly_corr_engagement_sentiment:.3f}.")

    if weekly_corr_sales_sentiment < -0.3 and weekly_corr_engagement_sentiment < -0.3:
        insights.append("Structural Warning: A moderate negative correlation suggests a scaling risk.")
        recommendations.append("Implement Scaling Risk Thresholds: Define thresholds to prevent customer churn.")
    elif weekly_corr_sales_sentiment > 0.5 and weekly_corr_engagement_sentiment > 0.5:
        insights.append("Reinforced Growth: High sentiment is driving sales volume.")
        recommendations.append("Amplify Positive Feedback: Increase investment in campaigns leveraging social proof.")
    else:
        recommendations.append("Review Market Drivers: Identify weekly drivers of sales and engagement.")

    if selected_city == 'All':
        city_sentiment_counts = df_reviews.groupby('city')['sentiment'].value_counts().unstack(fill_value=0)
        city_sentiment_counts['Total'] = city_sentiment_counts.sum(axis=1)
        city_sentiment_counts['Net_Sentiment'] = city_sentiment_counts.get('Positive', 0) - city_sentiment_counts.get('Negative', 0)

        most_positive_city = city_sentiment_counts['Positive'].idxmax() if 'Positive' in city_sentiment_counts else None
        most_negative_city = city_sentiment_counts['Negative'].idxmax() if 'Negative' in city_sentiment_counts else None

        insights.append("Insight 2 (Geographic Sentiment Focus):")
        if most_positive_city:
            insights.append(f"Highest Positive Volume: {most_positive_city}.")
        if most_negative_city:
            insights.append(f"Highest Negative Volume: {most_negative_city}.")
        if most_positive_city and most_negative_city and most_positive_city == most_negative_city:
            insights.append(f"High Volatility: {most_positive_city} shows high volume of both sentiments.")
            recommendations.append(f"Action for {most_positive_city}: Deep dive into service inconsistencies.")
        else:
            if most_positive_city:
                recommendations.append(f"Action for {most_positive_city}: Use successful practices as a benchmark.")
            if most_negative_city:
                recommendations.append(f"Action for {most_negative_city}: Launch Quality Improvement Initiative.")

    start_date_report = df_metrics['date'].min().strftime('%Y-%m-%d')
    end_date_report = df_metrics['date'].max().strftime('%Y-%m-%d')
    start_sales = df_metrics['total_sales'].iloc[0] if not df_metrics.empty else 0
    end_sales = df_metrics['total_sales'].iloc[-1] if not df_metrics.empty else 0
    sales_change = ((end_sales - start_sales) / start_sales * 100) if start_sales != 0 else 0
    start_engagement = df_metrics['engagement'].iloc[0] if not df_metrics.empty else 0
    end_engagement = df_metrics['engagement'].iloc[-1] if not df_metrics.empty else 0
    engagement_change = ((end_engagement - start_engagement) / start_engagement * 100) if start_engagement != 0 else 0

    insights.append(f"Insight 3 (Overall Trend: {start_date_report} to {end_date_report}):")
    insights.append(f"Total Sales: {sales_change:+.2f}% change.")
    insights.append(f"Engagement: {engagement_change:+.2f}% change.")

    if sales_change > 0 and engagement_change > 0:
        recommendations.append("Sustained Growth Strategy: Scale successful initiatives.")

    return insights, recommendations

# Initialize Dash app with Bootstrap
app = Dash(__name__, external_stylesheets=[dbc.themes.DARKLY], suppress_callback_exceptions=True)

# Add CSS for Starry Night theme styling with sidebar
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>Multimodal Sentiment Dashboard</title>
        {%favicon%}
        {%css%}
        <style>
            body {
                background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
                background-attachment: fixed;
                color: #f3f4f6;
                font-family: 'Inter', sans-serif;
                margin: 0;
                padding: 0;
            }
            .main-container {
                display: flex;
                min-height: 100vh;
            }
            .sidebar {
                width: 250px;
                background: linear-gradient(180deg, #1f2937, #111827);
                padding: 20px;
                border-right: 1px solid rgba(59, 130, 246, 0.2);
                box-shadow: 2px 0 10px rgba(0,0,0,0.3);
            }
            .sidebar .nav-link {
                color: #f3f4f6 !important;
                background: transparent !important;
                border-radius: 8px !important;
                margin: 5px 0 !important;
                padding: 12px 20px !important;
                transition: all 0.3s ease !important;
                font-weight: 500 !important;
                text-align: left !important;
            }
            .sidebar .nav-link.active {
                background: rgba(59, 130, 246, 0.2) !important;
                color: #3b82f6 !important;
            }
            .sidebar .nav-link:hover {
                background: rgba(59, 130, 246, 0.1) !important;
                color: #3b82f6 !important;
            }
            .content-container {
                flex-grow: 1;
                padding: 30px;
                background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
            }
            .graph-container {
                transition: all 0.3s ease;
                border-radius: 16px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3), 0 0 20px rgba(59, 130, 246, 0.1);
                background: linear-gradient(145deg, #1f2937, #111827);
                padding: 20px;
                border: 1px solid rgba(59, 130, 246, 0.2);
                position: relative;
                overflow: hidden;
            }
            .graph-container::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 1px;
                background: linear-gradient(90deg, transparent, #3b82f6, transparent);
            }
            .graph-container:hover {
                transform: translateY(-5px);
                box-shadow: 0 15px 35px rgba(0,0,0,0.4), 0 0 30px rgba(59, 130, 246, 0.2);
            }
            .image-gallery {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                gap: 15px;
                justify-content: center;
                padding: 20px;
                min-height: 200px;
                height: auto;
                overflow-y: auto;
                background: linear-gradient(145deg, #1f2937, #111827);
                border-radius: 16px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3);
                z-index: 20;
                position: relative;
                margin: 20px auto;
                width: 90%;
                max-width: 1200px;
                border: 1px solid rgba(59, 130, 246, 0.2);
            }
            .image-gallery img {
                width: 100px;
                height: 100px;
                object-fit: cover;
                border-radius: 12px;
                cursor: pointer;
                border: 2px solid transparent;
                transition: all 0.3s ease;
                opacity: 1 !important;
                visibility: visible !important;
                display: block !important;
                z-index: 22;
                pointer-events: auto;
            }
            .image-gallery img:hover {
                border-color: #3b82f6;
                transform: scale(1.05);
                box-shadow: 0 5px 15px rgba(59, 130, 246, 0.3);
            }
            .image-gallery img.zoomed {
                width: 300px;
                height: 300px;
                z-index: 1000;
                position: fixed;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                box-shadow: 0 20px 40px rgba(0,0,0,0.5);
                border-radius: 16px;
                border: 2px solid #3b82f6;
            }
            .image-gallery p {
                color: #f3f4f6;
                font-size: 14px;
                margin-top: 5px;
                text-align: center;
                max-width: 140px;
                white-space: normal;
                overflow: visible;
                text-overflow: unset;
                line-height: 1.4;
            }
            .sentiment-heading {
                color: #f3f4f6;
                font-size: 16px;
                font-weight: bold;
                margin-bottom: 5px;
                padding: 8px 12px;
                border-radius: 8px;
                text-align: center;
                background: rgba(31, 41, 55, 0.8);
                border: 1px solid transparent;
                backdrop-filter: blur(10px);
            }
            .sentiment-heading.positive {
                color: #4fd1c7;
                border-color: #4fd1c7;
                background: rgba(79, 209, 199, 0.2);
            }
            .sentiment-heading.negative {
                color: #f472b6;
                border-color: #f472b6;
                background: rgba(244, 114, 182, 0.2);
            }
            .sentiment-heading.neutral {
                color: #a7a7a7;
                border-color: #a7a7a7;
                background: rgba(167, 167, 167, 0.1);
            }
            .filter-container {
                display: flex;
                justify-content: center;
                align-items: center;
                flex-wrap: wrap;
                gap: 20px;
                margin: 20px;
                background: linear-gradient(145deg, #1f2937, #111827);
                padding: 25px;
                border-radius: 16px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3);
                border: 1px solid rgba(59, 130, 246, 0.2);
            }
            .filter-item {
                display: flex;
                flex-direction: column;
                align-items: flex-start;
            }
            .reset-button, .gallery-button {
                padding: 12px 24px;
                background: linear-gradient(135deg, #3b82f6, #1d4ed8);
                color: #ffffff;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                font-size: 16px;
                font-weight: 500;
                transition: all 0.3s ease;
                margin: 10px;
                box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
            }
            .reset-button:hover, .gallery-button:hover {
                background: linear-gradient(135deg, #2563eb, #1d4ed8);
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4);
            }
            .no-data-message {
                text-align: center;
                color: #f3f4f6;
                padding: 25px;
                font-size: 16px;
                background: linear-gradient(145deg, #1f2937, #111827);
                border-radius: 16px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3);
                z-index: 15;
                width: 90%;
                max-width: 1200px;
                margin: 20px auto;
                border: 1px solid rgba(59, 130, 246, 0.2);
            }
            .section-title {
                font-size: 28px;
                font-weight: 700;
                color: #f3f4f6;
                text-align: center;
                margin: 30px 0;
                text-shadow: 0 2px 4px rgba(0,0,0,0.5);
            }
            .geo-heatmap-container {
                max-height: 500px;
                overflow: hidden;
                border-radius: 16px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3);
                background: linear-gradient(145deg, #1f2937, #111827);
                padding: 15px;
                z-index: 5;
                border: 1px solid rgba(59, 130, 246, 0.2);
            }
            .insights-container {
                background: linear-gradient(145deg, #1f2937, #111827);
                border-radius: 16px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3);
                padding: 25px;
                margin: 20px 0;
                border: 1px solid rgba(59, 130, 246, 0.2);
            }
            .insight-card {
                background: rgba(31, 41, 55, 0.8);
                border-radius: 12px;
                padding: 20px;
                margin-bottom: 15px;
                font-size: 16px;
                color: #f3f4f6;
                border-left: 4px solid #4fd1c7;
                backdrop-filter: blur(10px);
                box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            }
            .insight-card strong {
                font-weight: bold;
                color: #f3f4f6;
            }
            .numeric-value {
                color: #3b82f6;
                font-weight: bold;
                text-shadow: 0 0 8px rgba(59, 130, 246, 0.5);
            }
            .tabs-container {
                margin: 20px;
            }
            div.dash-bootstrap div.nav-tabs {
                border-bottom: 2px solid rgba(59, 130, 246, 0.2) !important;
                background: linear-gradient(145deg, #1f2937, #111827) !important;
                border-radius: 12px !important;
                padding: 5px !important;
            }
            div.dash-bootstrap div.nav-tabs .nav-item .nav-link {
                color: #f3f4f6 !important;
                background: transparent !important;
                border: none !important;
                border-bottom: 2px solid transparent !important;
                padding: 12px 24px !important;
                margin-right: 5px !important;
                border-radius: 8px 8px 0 0 !important;
                transition: all 0.3s ease !important;
                font-weight: 500 !important;
            }
            div.dash-bootstrap div.nav-tabs .nav-item .nav-link.active {
                color: #3b82f6 !important;
                border-bottom-color: #3b82f6 !important;
                background: rgba(31, 41, 55, 0.8) !important;
            }
            div.dash-bootstrap div.nav-tabs .nav-item .nav-link:hover {
                color: #3b82f6 !important;
                background: rgba(59, 130, 246, 0.1) !important;
            }
            .Select-control {
                background-color: #1f2937 !important;
                border: 1px solid #3b82f6 !important;
                border-radius: 8px !important;
                color: #f3f4f6 !important;
            }
            .Select-value-label {
                color: #f3f4f6 !important;
            }
            .Select-placeholder {
                color: #f3f4f6 !important;
            }
            .Select-input > input {
                color: #f3f4f6 !important;
                background: #1f2937 !important;
            }
            .Select-menu-outer {
                background: #1f2937 !important;
                border: 1px solid #3b82f6 !important;
                border-radius: 8px !important;
                box-shadow: 0 10px 25px rgba(0,0,0,0.3) !important;
            }
            .Select-option {
                color: #f3f4f6 !important;
                background: #1f2937 !important;
                border-radius: 4px !important;
                transition: all 0.3s ease !important;
            }
            .Select-option:hover, .Select-option.is-focused {
                background: rgba(59, 130, 246, 0.2) !important;
                color: #3b82f6 !important;
            }
            .Select-option.is-selected {
                background: rgba(59, 130, 246, 0.3) !important;
                color: #f3f4f6 !important;
            }
            .DateInput {
                background-color: #1f2937 !important;
                border: 1px solid #3b82f6 !important;
                border-radius: 8px !important;
            }
            .DateInput_input {
                color: #f3f4f6 !important;
                background-color: #1f2937 !important;
                border: none !important;
                padding: 8px !important;
                font-size: 14px !important;
            }
            .DateInput_input::placeholder {
                color: #f3f4f6 !important;
                opacity: 0.7 !important;
            }
            .CalendarMonth {
                background: #1f2937 !important;
                color: #f3f4f6 !important;
            }
            .CalendarDay {
                background: #1f2937 !important;
                color: #f3f4f6 !important;
                border: 1px solid #3b82f6 !important;
            }
            .CalendarDay__selected, .CalendarDay__selected:hover {
                background: #3b82f6 !important;
                color: #f3f4f6 !important;
                border: 1px solid #3b82f6 !important;
            }
            .CalendarDay__hovered, .CalendarDay:hover {
                background: rgba(59, 130, 246, 0.2) !important;
                color: #f3f4f6 !important;
            }
            .DateRangePickerInput {
                background-color: #1f2937 !important;
                border: 1px solid #3b82f6 !important;
                border-radius: 8px !important;
            }
            .DateRangePickerInput_arrow_svg {
                fill: #f3f4f6 !important;
            }
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Clientside callback for image zoom
app.clientside_callback(
    """
    function(n_clicks, id) {
        if (n_clicks > 1) { // Double-click for zoom
            document.querySelectorAll('.image-gallery img').forEach(img => {
                img.classList.remove('zoomed');
                img.style.opacity = '1';
                img.style.visibility = 'visible';
                img.style.zIndex = '22';
            });
            var img = document.getElementById(id);
            if (img) {
                img.classList.toggle('zoomed');
            }
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output('dummy-output', 'children'),
    [Input(f'img-{i}', 'n_clicks') for i in range(10)],
    [State(f'img-{i}', 'id') for i in range(10)]
)

# Clientside callback for tab switching to gallery
app.clientside_callback(
    """
    function(n_clicks) {
        if (n_clicks > 0) {
            return 'gallery-tab';
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output('tabs', 'value'),
    Input('gallery-button', 'n_clicks')
)

# Combined callback for filter updates and reset
@app.callback(
    [
        Output('date-filter', 'min_date_allowed'),
        Output('date-filter', 'max_date_allowed'),
        Output('date-filter', 'start_date'),
        Output('date-filter', 'end_date'),
        Output('city-filter', 'options'),
        Output('city-filter', 'value'),
        Output('sentiment-filter', 'value')
    ],
    [
        Input('url', 'hash'),
        Input('reset-button', 'n_clicks')
    ],
    [
        State('date-filter', 'min_date_allowed'),
        State('date-filter', 'max_date_allowed')
    ]
)
def update_filters(url_hash, reset_n_clicks, current_min_date, current_max_date):
    ctx = callback_context
    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    # Determine dataset based on URL hash
    dataset_name = 'Original'
    if url_hash:
        hash_value = url_hash.lstrip('#')
        for name in datasets.keys():
            if hash_value.lower() == name.lower() + '-tab':
                dataset_name = name
                break
    
    reviews_df = dataframes[dataset_name]['reviews']
    min_date = reviews_df['date'].min() if not reviews_df.empty else None
    max_date = reviews_df['date'].max() if not reviews_df.empty else None
    city_options = [{'label': 'All Cities', 'value': 'All'}] + \
                   [{'label': city, 'value': city} for city in sorted(reviews_df['city'].unique())]
    
    if triggered_id == 'reset-button' and reset_n_clicks:
        return min_date, max_date, min_date, max_date, city_options, 'All', 'All'
    
    # Default behavior for URL hash change
    start_date = min_date if not current_min_date else current_min_date
    end_date = max_date if not current_max_date else current_max_date
    return min_date, max_date, start_date, end_date, city_options, 'All', 'All'

# Layout with sidebar and tabs
app.layout = html.Div([
    html.Div([
        # Sidebar with dataset selection
        dbc.Nav(
            [
                dbc.NavLink(dataset_name, href=f"#{dataset_name.lower()}-tab", active="exact", id=f"{dataset_name.lower()}-tab-link")
                for dataset_name in datasets.keys()
            ],
            vertical=True,
            pills=True,
            className="sidebar"
        )
    ], style={'width': '250px'}),
    html.Div([
        html.H1("Multimodal Sentiment Intelligence Dashboard", className='section-title'),
        dcc.Tabs(id='tabs', value='main-tab', children=[
            dcc.Tab(label='Main Dashboard', value='main-tab', children=[
                dbc.Row([
                    dbc.Col([
                        html.H3("Total Sales", style={'margin': '10px', 'color': COLORS['text']}),
                        html.P(id='total-sales', style={'margin': '10px', 'fontSize': 24, 'color': COLORS['sales'], 'fontWeight': 'bold', 'textShadow': '0 0 10px rgba(6, 182, 212, 0.5)'})
                    ], style={
                        'background': 'linear-gradient(145deg, #1f2937, #111827)',
                        'borderRadius': '16px', 
                        'boxShadow': '0 10px 25px rgba(0,0,0,0.3), 0 0 20px rgba(59, 130, 246, 0.1)',
                        'padding': '20px', 
                        'margin': '10px',
                        'border': '1px solid rgba(59, 130, 246, 0.2)'
                    }, width=6),
                    dbc.Col([
                        html.H3("Number of Reviews", style={'margin': '10px', 'color': COLORS['text']}),
                        html.P(id='num-reviews', style={'margin': '10px', 'fontSize': 24, 'color': COLORS['text'], 'fontWeight': 'bold'})
                    ], style={
                        'background': 'linear-gradient(145deg, #1f2937, #111827)',
                        'borderRadius': '16px', 
                        'boxShadow': '0 10px 25px rgba(0,0,0,0.3), 0 0 20px rgba(59, 130, 246, 0.1)',
                        'padding': '20px', 
                        'margin': '10px',
                        'border': '1px solid rgba(59, 130, 246, 0.2)'
                    }, width=6)
                ], justify='center', style={'marginBottom': '30px'}),
                html.H2("Filters", className='section-title'),
                dbc.Row([
                    dbc.Col(html.Div(className='filter-item', children=[
                        html.Label("Date Range:", style={'fontSize': 16, 'color': COLORS['text'], 'marginBottom': '8px', 'fontWeight': '500'}),
                        dcc.DatePickerRange(
                            id='date-filter',
                            style={'margin': '5px', 'backgroundColor': '#1f2937', 'border': '1px solid #3b82f6', 'color': '#f3f4f6', 'borderRadius': '8px'}
                        )
                    ], style={'color': '#f3f4f6'}), width=4),
                    dbc.Col(html.Div(className='filter-item', children=[
                        html.Label("City:", style={'fontSize': 16, 'color': COLORS['text'], 'marginBottom': '8px', 'fontWeight': '500'}),
                        dcc.Dropdown(
                            id='city-filter',
                            style={'width': '100%', 'margin': '5px', 'borderRadius': '8px', 'backgroundColor': '#1f2937', 'color': '#f3f4f6', 'border': '1px solid #3b82f6'}
                        )
                    ], style={'color': '#f3f4f6'}), width=4),
                    dbc.Col(html.Div(className='filter-item', children=[
                        html.Label("Sentiment:", style={'fontSize': 16, 'color': COLORS['text'], 'marginBottom': '8px', 'fontWeight': '500'}),
                        dcc.Dropdown(
                            id='sentiment-filter',
                            options=[
                                {'label': 'All Sentiments', 'value': 'All'},
                                {'label': 'Positive', 'value': 'Positive'},
                                {'label': 'Negative', 'value': 'Negative'},
                                {'label': 'Neutral', 'value': 'Neutral'}
                            ],
                            value='All',
                            style={'width': '100%', 'margin': '5px', 'borderRadius': '8px', 'backgroundColor': '#1f2937', 'color': '#f3f4f6', 'border': '1px solid #3b82f6'}
                        )
                    ], style={'color': '#f3f4f6'}), width=4)
                ], justify='center', className='filter-container'),
                dbc.Row([
                    dbc.Col(html.Button("Reset Filters", id='reset-button', className='reset-button'), width=6, style={'textAlign': 'center'}),
                    dbc.Col(html.Button("View Image Gallery", id='gallery-button', className='gallery-button'), width=6, style={'textAlign': 'center'})
                ], style={'margin': '30px 0'}),
                html.H2("Sentiment Analysis", className='section-title'),
                dbc.Row(id='pie-charts-container', style={'marginBottom': '30px'}),
                html.H2("Trends", className='section-title'),
                dbc.Row([
                    dbc.Col(html.Div(id='sentiment-trend-container', children=[
                        dcc.Graph(id='sentiment-trend')
                    ], className='graph-container'), width=6),
                    dbc.Col(dcc.Graph(id='sales-vs-sentiment', className='graph-container'), width=6)
                ], style={'marginBottom': '30px'}),
                dbc.Row([
                    dbc.Col(dcc.Graph(id='engagement-vs-sentiment', className='graph-container'), width=6),
                    dbc.Col(dcc.Graph(id='sales-engagement-trends', className='graph-container'), width=6)
                ], style={'marginBottom': '30px'}),
                html.H2("Geographic Sentiment", className='section-title'),
                dbc.Row([
                    dbc.Col(dcc.Graph(id='geo-heatmap'), width=12, className='geo-heatmap-container')
                ], style={'marginBottom': '30px'}),
                html.H2("Key Insights", className='section-title'),
                dbc.Row([
                    dbc.Col(html.Div(id='insights-container', className='insights-container'), width=12)
                ], style={'marginBottom': '30px'})
            ]),
            dcc.Tab(label='Image Gallery', value='gallery-tab', children=[
                html.H2("Customer Emotion Gallery", className='section-title'),
                html.Div(id='image-gallery', className='image-gallery')
            ])
        ], className='tabs-container'),
        html.Div(id='dummy-output', style={'display': 'none'}),
        dcc.Location(id='url', refresh=False)
    ], className='content-container')
], className='main-container')

# Callback to update dashboard
@app.callback(
    [
        Output('sentiment-trend-container', 'children'),
        Output('sales-vs-sentiment', 'figure'),
        Output('engagement-vs-sentiment', 'figure'),
        Output('sales-engagement-trends', 'figure'),
        Output('pie-charts-container', 'children'),
        Output('geo-heatmap', 'figure'),
        Output('total-sales', 'children'),
        Output('num-reviews', 'children'),
        Output('insights-container', 'children'),
        Output('image-gallery', 'children')
    ],
    [
        Input('date-filter', 'start_date'),
        Input('date-filter', 'end_date'),
        Input('city-filter', 'value'),
        Input('sentiment-filter', 'value'),
        Input('url', 'hash')
    ]
)
def update_dashboard(start_date, end_date, selected_city, selected_sentiment, url_hash):
    # Determine dataset based on URL hash
    dataset_name = 'Original'
    if url_hash:
        hash_value = url_hash.lstrip('#')
        for name in datasets.keys():
            if hash_value.lower() == name.lower() + '-tab':
                dataset_name = name
                break
    
    # Get dataframes for selected dataset
    reviews_df = dataframes[dataset_name]['reviews']
    sales_df = dataframes[dataset_name]['sales']
    reviews_images_df = dataframes[dataset_name]['images']

    # Filter data
    start_date = pd.to_datetime(start_date) if start_date else reviews_df['date'].min()
    end_date = pd.to_datetime(end_date) if end_date else reviews_df['date'].max()
    filtered_reviews = reviews_df[(reviews_df['date'] >= start_date) & (reviews_df['date'] <= end_date)]
    filtered_sales = sales_df[(sales_df['date'] >= start_date) & (sales_df['date'] <= end_date)]
    filtered_images = reviews_images_df[(reviews_images_df['date'] >= start_date) & (reviews_images_df['date'] <= end_date)]

    if selected_city != 'All':
        filtered_reviews = filtered_reviews[filtered_reviews['city'] == selected_city]
        filtered_images = filtered_images[filtered_images['city'] == selected_city]

    if selected_sentiment != 'All':
        filtered_reviews = filtered_reviews[filtered_reviews['sentiment'] == selected_sentiment]
        filtered_images = filtered_images[filtered_images['sentiment'] == selected_sentiment]

    # Handle empty data
    if filtered_reviews.empty:
        empty_fig = go.Figure().update_layout(
            title={'text': 'No Data Available', 'x': 0.5, 'xanchor': 'center', 'font': {'color': '#f3f4f6'}},
            annotations=[dict(text='No reviews match the selected filters.', x=0.5, y=0.5, showarrow=False, font={'color': '#f3f4f6'})],
            template='plotly_dark', 
            paper_bgcolor='#1f2937', 
            plot_bgcolor='#111827',
            font={'color': '#f3f4f6'}
        )
        empty_pie = dbc.Row([
            dbc.Col("No data available for sentiment analysis.", className='no-data-message', width=12)
        ])
        return (
            html.Div("No data available.", className='no-data-message'),
            empty_fig, empty_fig, empty_fig,
            empty_pie,
            empty_fig,
            "$0.00",
            "0",
            html.Div("No insights available.", className='no-data-message'),
            html.Div("No images match the selected filters.", className='no-data-message')
        )

    # Total sales and number of reviews
    total_sales = filtered_sales['total_sales'].sum()
    num_reviews = len(filtered_reviews)

    # Generate Insights and Recommendations
    insights, recommendations = generate_insights_and_recommendations(filtered_reviews, filtered_sales, selected_city, selected_sentiment)

    # Style insights and recommendations
    styled_insights = []
    styled_recommendations = []
    for insight in insights:
        if insight.startswith("Insight"):
            styled_insights.append(html.Li(html.Strong(insight, style={'fontSize': '18px', 'color': COLORS['text']})))
        else:
            parts = []
            num_pattern = r'([-+]?\d*\.?\d+%?|[-+]?\d+)'
            last_pos = 0
            for match in re.finditer(num_pattern, insight):
                start, end = match.span()
                parts.append(html.Span(insight[last_pos:start]))
                parts.append(html.Span(match.group(), className='numeric-value'))
                last_pos = end
            parts.append(html.Span(insight[last_pos:]))
            styled_insights.append(html.Li(parts, style={'fontSize': '16px', 'marginLeft': '20px'}))
    for rec in recommendations:
        parts = []
        num_pattern = r'([-+]?\d*\.?\d+%?|[-+]?\d+)'
        last_pos = 0
        for match in re.finditer(num_pattern, rec):
            start, end = match.span()
            parts.append(html.Span(rec[last_pos:start]))
            parts.append(html.Span(match.group(), className='numeric-value'))
            last_pos = end
        parts.append(html.Span(rec[last_pos:]))
        styled_recommendations.append(html.Li(parts, style={'fontSize': '16px', 'marginLeft': '20px'}))

    insights_content = [
        html.H3("📈 Key Insights from Data Analysis", style={'color': COLORS['text'], 'marginBottom': '20px', 'fontWeight': '600'}),
        html.Ul(styled_insights, style={'marginBottom': '25px'}),
        html.H3("🛠️ Data-Driven Recommendations", style={'color': COLORS['text'], 'marginBottom': '20px', 'fontWeight': '600'}),
        html.Ul(styled_recommendations)
    ]

    # Image Gallery: Up to 10 recent images with sentiment heading and full review text
    recent_images = filtered_images.sort_values('date', ascending=False).head(10)
    gallery_items = []
    if recent_images.empty:
        gallery_items = [html.Div("No images match the selected filters.", className='no-data-message')]
    else:
        for i, row in enumerate(recent_images.itertuples()):
            img_format = 'png' if hasattr(row, 'image_path') and row.image_path.lower().endswith('.png') else 'jpeg'
            img_src = f"data:image/{img_format};base64,{row.image_b64}" if row.image_b64 else FALLBACK_IMAGE
            review_text = row.review if hasattr(row, 'review') and pd.notna(row.review) else "No review available"
            sentiment = row.sentiment.lower() if hasattr(row, 'sentiment') and pd.notna(row.sentiment) else 'neutral'
            img_div = html.Div([
                html.H4(
                    row.sentiment,
                    className=f'sentiment-heading {sentiment}',
                    style={'color': COLORS.get(sentiment, COLORS['neutral'])}
                ),
                html.Img(
                    src=img_src,
                    id=f"img-{i}",
                    alt=f"{row.sentiment} emotion image",
                    style={
                        'width': '100px', 
                        'height': '100px', 
                        'objectFit': 'cover', 
                        'borderRadius': '12px', 
                        'cursor': 'pointer', 
                        'opacity': 1, 
                        'visibility': 'visible', 
                        'display': 'block', 
                        'zIndex': 22,
                        'pointerEvents': 'auto'
                    }
                ),
                html.P(
                    review_text,
                    style={
                        'color': COLORS['text'], 
                        'fontSize': '14px', 
                        'marginTop': '8px', 
                        'textAlign': 'center', 
                        'maxWidth': '140px', 
                        'whiteSpace': 'normal', 
                        'overflow': 'visible', 
                        'textOverflow': 'unset', 
                        'lineHeight': '1.4'
                    }
                )
            ], style={'display': 'flex', 'flexDirection': 'column', 'alignItems': 'center'})
            gallery_items.append(img_div)

    # Aggregate sentiment data by week
    sentiment_agg = filtered_reviews
    sentiment_counts = sentiment_agg.groupby(['week', 'sentiment']).size().unstack(fill_value=0)
    sentiment_counts['total'] = sentiment_counts.get('Positive', 0) + sentiment_counts.get('Negative', 0)
    sentiment_counts['positive_pct'] = sentiment_counts.get('Positive', 0) / sentiment_counts['total'].replace(0, 1) * 100
    sentiment_counts['selected_count'] = sentiment_counts.get(selected_sentiment, 0) if selected_sentiment != 'All' else sentiment_counts.get('Positive', 0)
    sentiment_counts = sentiment_counts.reset_index()

    # Aggregate sales data by week
    sales_agg = filtered_sales.groupby('week').agg({'total_sales': 'sum', 'engagement': 'sum'}).reset_index()

    # Merge data
    merged_df = pd.merge(sentiment_counts, sales_agg, on='week', how='outer').fillna(0)

    # 1. Sentiment Trend Over Time
    if selected_sentiment != 'All':
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=merged_df['week'], y=merged_df['selected_count'],
            mode='lines+markers', name=f'{selected_sentiment} Reviews', line={'color': COLORS.get(selected_sentiment.lower(), COLORS['neutral']), 'width': 3},
            marker={'size': 8, 'color': COLORS.get(selected_sentiment.lower(), COLORS['neutral'])}, 
            hovertemplate='Week: %{x|%Y-%m-%d}<br>Count: %{y}<extra></extra>'
        ))
        fig1.update_layout(
            title={'text': f'{selected_sentiment} Reviews Over Time', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
            xaxis_title='Week', yaxis_title=f'Number of {selected_sentiment} Reviews',
            xaxis=dict(showgrid=True, tickangle=45, titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
            yaxis=dict(showgrid=True, titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
            template='plotly_dark', height=400,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5, font={'color': '#f3f4f6'}),
            paper_bgcolor='#1f2937', plot_bgcolor='#111827',
            margin=dict(l=50, r=50, t=80, b=50),
            font={'color': '#f3f4f6'}
        )
        sentiment_trend = dcc.Graph(id='sentiment-trend', figure=fig1)
    else:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=merged_df['week'], y=merged_df['positive_pct'],
            mode='lines+markers', name='% Positive Reviews', line={'color': COLORS['positive'], 'width': 3},
            marker={'size': 8, 'color': COLORS['positive']}, hovertemplate='Week: %{x|%Y-%m-%d}<br>% Positive: %{y:.1f}%<extra></extra>'
        ))
        fig1.update_layout(
            title={'text': 'Sentiment Trend Over Time', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
            xaxis_title='Week', yaxis_title='% Positive Reviews',
            xaxis=dict(showgrid=True, tickangle=45, titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
            yaxis=dict(showgrid=True, titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
            template='plotly_dark', height=400,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5, font={'color': '#f3f4f6'}),
            paper_bgcolor='#1f2937', plot_bgcolor='#111827',
            margin=dict(l=50, r=50, t=80, b=50),
            font={'color': '#f3f4f6'}
        )
        sentiment_trend = dcc.Graph(id='sentiment-trend', figure=fig1)

    # 2. Sales vs Sentiment
    fig2 = go.Figure()
    if selected_sentiment != 'All':
        fig2.add_trace(go.Scatter(
            x=merged_df['week'], y=merged_df['selected_count'],
            mode='lines+markers', name=f'{selected_sentiment} Reviews', line={'color': COLORS.get(selected_sentiment.lower(), COLORS['neutral']), 'width': 3},
            marker={'size': 8, 'color': COLORS.get(selected_sentiment.lower(), COLORS['neutral'])}, yaxis='y1', hovertemplate='Week: %{x|%Y-%m-%d}<br>Count: %{y}<extra></extra>'
        ))
    else:
        fig2.add_trace(go.Scatter(
            x=merged_df['week'], y=merged_df['positive_pct'],
            mode='lines+markers', name='% Positive Reviews', line={'color': COLORS['positive'], 'width': 3},
            marker={'size': 8, 'color': COLORS['positive']}, yaxis='y1', hovertemplate='Week: %{x|%Y-%m-%d}<br>% Positive: %{y:.1f}%<extra></extra>'
        ))
    fig2.add_trace(go.Scatter(
        x=merged_df['week'], y=merged_df['total_sales'],
        mode='lines+markers', name='Total Sales', line={'color': COLORS['sales'], 'width': 3},
        marker={'size': 8, 'color': COLORS['sales']}, yaxis='y2', hovertemplate='Week: %{x|%Y-%m-%d}<br>Sales: $%{y}<extra></extra>'
    ))
    fig2.update_layout(
        title={'text': 'Sales vs Sentiment', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
        xaxis_title='Week',
        yaxis=dict(
            title=f'{"Number of Reviews" if selected_sentiment != "All" else "% Positive Reviews"}',
            titlefont=dict(color=COLORS.get(selected_sentiment.lower(), COLORS['positive']), size=16),
            tickfont=dict(color=COLORS.get(selected_sentiment.lower(), COLORS['positive']), size=12),
            showgrid=True, gridcolor='rgba(75, 85, 99, 0.3)'
        ),
        yaxis2=dict(
            title='Total Sales ($)', titlefont=dict(color=COLORS['sales'], size=16),
            tickfont=dict(color=COLORS['sales'], size=12), overlaying='y', side='right', showgrid=False
        ),
        template='plotly_dark', height=400,
        xaxis=dict(showgrid=True, tickangle=45, titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5, font={'color': '#f3f4f6'}),
        paper_bgcolor='#1f2937', plot_bgcolor='#111827',
        margin=dict(l=50, r=50, t=80, b=50),
        font={'color': '#f3f4f6'}
    )

    # 3. Engagement vs Sentiment
    fig3 = go.Figure()
    if selected_sentiment != 'All':
        fig3.add_trace(go.Scatter(
            x=merged_df['week'], y=merged_df['selected_count'],
            mode='lines+markers', name=f'{selected_sentiment} Reviews', line={'color': COLORS.get(selected_sentiment.lower(), COLORS['neutral']), 'width': 3},
            marker={'size': 8, 'color': COLORS.get(selected_sentiment.lower(), COLORS['neutral'])}, yaxis='y1', hovertemplate='Week: %{x|%Y-%m-%d}<br>Count: %{y}<extra></extra>'
        ))
    else:
        fig3.add_trace(go.Scatter(
            x=merged_df['week'], y=merged_df['positive_pct'],
            mode='lines+markers', name='% Positive Reviews', line={'color': COLORS['positive'], 'width': 3},
            marker={'size': 8, 'color': COLORS['positive']}, yaxis='y1', hovertemplate='Week: %{x|%Y-%m-%d}<br>% Positive: %{y:.1f}%<extra></extra>'
        ))
    fig3.add_trace(go.Scatter(
        x=merged_df['week'], y=merged_df['engagement'],
        mode='lines+markers', name='Engagement', line={'color': COLORS['engagement'], 'width': 3},
        marker={'size': 8, 'color': COLORS['engagement']}, yaxis='y2', hovertemplate='Week: %{x|%Y-%m-%d}<br>Engagement: %{y}<extra></extra>'
    ))
    fig3.update_layout(
        title={'text': 'Engagement vs Sentiment', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
        xaxis_title='Week',
        yaxis=dict(
            title=f'{"Number of Reviews" if selected_sentiment != "All" else "% Positive Reviews"}',
            titlefont=dict(color=COLORS.get(selected_sentiment.lower(), COLORS['positive']), size=16),
            tickfont=dict(color=COLORS.get(selected_sentiment.lower(), COLORS['positive']), size=12),
            showgrid=True, gridcolor='rgba(75, 85, 99, 0.3)'
        ),
        yaxis2=dict(
            title='Engagement', titlefont=dict(color=COLORS['engagement'], size=16),
            tickfont=dict(color=COLORS['engagement'], size=12), overlaying='y', side='right', showgrid=False
        ),
        template='plotly_dark', height=400,
        xaxis=dict(showgrid=True, tickangle=45, titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5, font={'color': '#f3f4f6'}),
        paper_bgcolor='#1f2937', plot_bgcolor='#111827',
        margin=dict(l=50, r=50, t=80, b=50),
        font={'color': '#f3f4f6'}
    )

    # 4. Sales & Engagement Trends
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=sales_agg['week'], y=sales_agg['total_sales'],
        mode='lines+markers', name='Total Sales', line={'color': COLORS['sales'], 'width': 3},
        marker={'size': 8, 'color': COLORS['sales']}, yaxis='y1', hovertemplate='Week: %{x|%Y-%m-%d}<br>Sales: $%{y}<extra></extra>'
    ))
    fig4.add_trace(go.Scatter(
        x=sales_agg['week'], y=sales_agg['engagement'],
        mode='lines+markers', name='Engagement', line={'color': COLORS['engagement'], 'width': 3},
        marker={'size': 8, 'color': COLORS['engagement']}, yaxis='y2', hovertemplate='Week: %{x|%Y-%m-%d}<br>Engagement: %{y}<extra></extra>'
    ))
    fig4.update_layout(
        title={'text': 'Sales & Engagement Trends', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
        xaxis_title='Week',
        yaxis=dict(title='Total Sales ($)', titlefont=dict(color=COLORS['sales'], size=16), tickfont=dict(color=COLORS['sales'], size=12), showgrid=True, gridcolor='rgba(75, 85, 99, 0.3)'),
        yaxis2=dict(title='Engagement', titlefont=dict(color=COLORS['engagement'], size=16), tickfont=dict(color=COLORS['engagement'], size=12), overlaying='y', side='right', showgrid=False),
        template='plotly_dark', height=400,
        xaxis=dict(showgrid=True, tickangle=45, titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5, font={'color': '#f3f4f6'}),
        paper_bgcolor='#1f2937', plot_bgcolor='#111827',
        margin=dict(l=50, r=50, t=80, b=50),
        font={'color': '#f3f4f6'}
    )

    # 5 & 6. Sentiment Distribution
    pie_charts = []
    if selected_sentiment == 'All':
        overall_sentiment = filtered_reviews['sentiment'].value_counts().reset_index()
        overall_sentiment.columns = ['sentiment', 'count']
        fig5 = px.pie(
            overall_sentiment, names='sentiment', values='count',
            title='Overall Sentiment Distribution',
            color='sentiment', color_discrete_map={'Positive': COLORS['positive'], 'Negative': COLORS['negative'], 'Neutral': COLORS['neutral']},
            template='plotly_dark'
        )
        fig5.update_traces(textinfo='percent+label', hovertemplate='%{label}: %{value} (%{percent})', textfont={'color': '#f3f4f6'})
        fig5.update_layout(
            title={'text': 'Overall Sentiment Distribution', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
            showlegend=True, paper_bgcolor='#1f2937', plot_bgcolor='#111827',
            margin=dict(l=50, r=50, t=80, b=50),
            font={'color': '#f3f4f6'},
            legend={'font': {'color': '#f3f4f6'}}
        )
        if selected_city == 'All':
            city_sentiment = filtered_reviews.groupby(['city', 'sentiment']).size().unstack(fill_value=0).reset_index()
            city_sentiment = city_sentiment.melt(id_vars='city', value_vars=['Positive', 'Negative', 'Neutral'], var_name='sentiment', value_name='count')
            fig6 = px.bar(
                city_sentiment, x='city', y='count', color='sentiment',
                title='Sentiment Distribution by City',
                color_discrete_map={'Positive': COLORS['positive'], 'Negative': COLORS['negative'], 'Neutral': COLORS['neutral']},
                template='plotly_dark', barmode='group'
            )
            fig6.update_layout(
                title={'text': 'Sentiment Distribution by City', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
                xaxis_title='City', yaxis_title='Number of Reviews',
                xaxis=dict(titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, tickangle=45, gridcolor='rgba(75, 85, 99, 0.3)'),
                yaxis=dict(titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
                legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5, font={'color': '#f3f4f6'}),
                paper_bgcolor='#1f2937', plot_bgcolor='#111827',
                margin=dict(l=50, r=50, t=80, b=50),
                font={'color': '#f3f4f6'}
            )
        else:
            city_sentiment = filtered_reviews['sentiment'].value_counts().reset_index()
            city_sentiment.columns = ['sentiment', 'count']
            fig6 = px.bar(
                city_sentiment, x='sentiment', y='count', color='sentiment',
                title=f'Sentiment Distribution in {selected_city}',
                color_discrete_map={'Positive': COLORS['positive'], 'Negative': COLORS['negative'], 'Neutral': COLORS['neutral']},
                template='plotly_dark'
            )
            fig6.update_layout(
                title={'text': f'Sentiment Distribution in {selected_city}', 'font': {'size': 22, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
                xaxis_title='Sentiment', yaxis_title='Number of Reviews',
                xaxis=dict(titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
                yaxis=dict(titlefont={'size': 16, 'color': '#d1d5db'}, tickfont={'size': 12, 'color': '#d1d5db'}, gridcolor='rgba(75, 85, 99, 0.3)'),
                paper_bgcolor='#1f2937', plot_bgcolor='#111827',
                margin=dict(l=50, r=50, t=80, b=50),
                font={'color': '#f3f4f6'}
            )
        pie_charts = [
            dbc.Col(dcc.Graph(id='sentiment-distribution-overall', figure=fig5), width=6, className='graph-container'),
            dbc.Col(dcc.Graph(id='sentiment-distribution-city', figure=fig6), width=6, className='graph-container')
        ]
    else:
        pie_charts = [
            dbc.Col("Sentiment analysis hidden when a specific sentiment is selected.", className='no-data-message', width=12)
        ]

    # 7. Geo Heatmap
    sentiment_scores = filtered_reviews.copy()
    sentiment_scores['score'] = sentiment_scores['sentiment'].map({'Positive': 1, 'Negative': -1, 'Neutral': 0})
    avg_sentiment = sentiment_scores.groupby('city')['score'].mean().reset_index()
    avg_sentiment['lat'] = avg_sentiment['city'].map(lambda x: city_coords.get(x, {}).get('lat'))
    avg_sentiment['lon'] = avg_sentiment['city'].map(lambda x: city_coords.get(x, {}).get('lon'))
    avg_sentiment = avg_sentiment.dropna(subset=['lat', 'lon'])
    avg_sentiment['size'] = 10 + (avg_sentiment['score'] * 4)
    if selected_city != 'All':
        avg_sentiment = avg_sentiment[avg_sentiment['city'] == selected_city]
    color_scale = [[0, COLORS['negative']], [0.5, COLORS['neutral']], [1, COLORS['positive']]] if selected_sentiment == 'All' else (
        [[0, COLORS['negative']], [1, COLORS['negative']]] if selected_sentiment == 'Negative' else
        [[0, COLORS['neutral']], [1, COLORS['neutral']]] if selected_sentiment == 'Neutral' else
        [[0, COLORS['positive']], [1, COLORS['positive']]]
    )
    if avg_sentiment.empty:
        fig7 = go.Figure().update_layout(
            title={'text': 'No Data Available for Geographic Sentiment', 'x': 0.5, 'xanchor': 'center', 'font': {'color': '#f3f4f6'}},
            annotations=[dict(text='No cities match the selected filters.', x=0.5, y=0.5, showarrow=False, font={'color': '#f3f4f6'})],
            template='plotly_dark', paper_bgcolor='#1f2937', plot_bgcolor='#111827', font={'color': '#f3f4f6'}
        )
    else:
        fig7 = px.scatter_mapbox(
            avg_sentiment, lat='lat', lon='lon', color='score', size='size',
            color_continuous_scale=color_scale,
            title='Geographic Sentiment by City',
            zoom=3,
            center={'lat': 20.5937, 'lon': 78.9629},
            hover_data={'city': True, 'score': ':.2f'},
            opacity=0.8,
            height=500
        )
        fig7.update_traces(
            marker=dict(sizemin=8, sizemode='area'),
            hovertemplate='%{customdata[0]}<br>Score: %{customdata[1]:.2f}<extra></extra>'
        )
        fig7.update_layout(
            mapbox_style='carto-positron',
            template='plotly_dark',
            title={'text': 'Geographic Sentiment by City', 'font': {'size': 18, 'color': '#f3f4f6'}, 'x': 0.5, 'xanchor': 'center'},
            paper_bgcolor='#1f2937', plot_bgcolor='#111827',
            margin=dict(l=30, r=30, t=60, b=30),
            mapbox=dict(accesstoken=None, style='carto-positron', zoom=3, center={'lat': 20.5937, 'lon': 78.9629}),
            font={'color': '#f3f4f6'}
        )

    return (
        sentiment_trend,
        fig2,
        fig3,
        fig4,
        dbc.Row(pie_charts),
        fig7,
        f"${total_sales:,.2f}",
        f"{num_reviews:,}",
        html.Div(insights_content),
        gallery_items
    )


if __name__ == '__main__':
    app.run(debug=True)
