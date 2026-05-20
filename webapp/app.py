from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from scipy import stats
import os

app = Flask(__name__)

# Load models
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
model = joblib.load(os.path.join(MODEL_DIR, 'weather_model.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
feature_columns = joblib.load(os.path.join(MODEL_DIR, 'feature_columns.pkl'))

# Load all available models
available_models = {}
for file in os.listdir(MODEL_DIR):
    if file.endswith('_model.pkl') and file != 'weather_model.pkl':
        name = file.replace('_model.pkl', '').title()
        available_models[name] = joblib.load(os.path.join(MODEL_DIR, file))
available_models['Best (Default)'] = model


def create_features_from_window(window_data):
    """Create features from a 14-day window of weather data."""
    features = {}
    
    feature_cols = ['max_temp', 'min_temp', 'precipitation', 'snow', 'snow_depth']
    col_mapping = {
        'max_temp': 'Maximum',
        'min_temp': 'Minimum', 
        'precipitation': 'Precipitation',
        'snow': 'Snow',
        'snow_depth': 'Snow'
    }
    
    for col, col_short in zip(feature_cols, ['Maximum', 'Minimum', 'Precipitation', 'Snow', 'Snow']):
        vals = np.array(window_data[col], dtype=float)
        
        # Basic statistical features
        features[f'{col_short}_mean'] = np.mean(vals)
        features[f'{col_short}_std'] = np.std(vals)
        features[f'{col_short}_min'] = np.min(vals)
        features[f'{col_short}_max'] = np.max(vals)
        features[f'{col_short}_range'] = np.max(vals) - np.min(vals)
        features[f'{col_short}_median'] = np.median(vals)
        features[f'{col_short}_skew'] = stats.skew(vals) if np.std(vals) > 0 else 0
        features[f'{col_short}_kurtosis'] = stats.kurtosis(vals) if np.std(vals) > 0 else 0
        
        # Percentiles
        features[f'{col_short}_p25'] = np.percentile(vals, 25)
        features[f'{col_short}_p75'] = np.percentile(vals, 75)
        features[f'{col_short}_iqr'] = features[f'{col_short}_p75'] - features[f'{col_short}_p25']
        
        # Trend features
        features[f'{col_short}_first'] = vals[0]
        features[f'{col_short}_last'] = vals[-1]
        features[f'{col_short}_trend'] = vals[-1] - vals[0]
        
        # Linear regression slope
        x = np.arange(len(vals))
        if np.std(vals) > 0:
            slope, _, r_value, _, _ = stats.linregress(x, vals)
            features[f'{col_short}_slope'] = slope
            features[f'{col_short}_r2'] = r_value ** 2
        else:
            features[f'{col_short}_slope'] = 0
            features[f'{col_short}_r2'] = 0
        
        # Recent window features
        features[f'{col_short}_last3_mean'] = np.mean(vals[-3:])
        features[f'{col_short}_last5_mean'] = np.mean(vals[-5:])
        features[f'{col_short}_last7_mean'] = np.mean(vals[-7:])
        features[f'{col_short}_first7_mean'] = np.mean(vals[:7])
        
        # Volatility features
        diffs = np.diff(vals)
        features[f'{col_short}_avg_change'] = np.mean(diffs)
        features[f'{col_short}_max_change'] = np.max(np.abs(diffs)) if len(diffs) > 0 else 0
        features[f'{col_short}_volatility'] = np.std(diffs) if len(diffs) > 0 else 0
        features[f'{col_short}_pos_changes'] = np.sum(diffs > 0)
        features[f'{col_short}_neg_changes'] = np.sum(diffs < 0)
    
    # Interaction features
    max_temp = np.array(window_data['max_temp'], dtype=float)
    min_temp = np.array(window_data['min_temp'], dtype=float)
    precip = np.array(window_data['precipitation'], dtype=float)
    snow = np.array(window_data['snow'], dtype=float)
    
    features['temp_spread_mean'] = np.mean(max_temp - min_temp)
    features['temp_spread_last'] = max_temp[-1] - min_temp[-1]
    features['temp_spread_trend'] = (max_temp[-1] - min_temp[-1]) - (max_temp[0] - min_temp[0])
    features['precip_days'] = np.sum(precip > 0.01)
    features['snow_days'] = np.sum(snow > 0.01)
    features['total_precip'] = np.sum(precip)
    features['total_snow'] = np.sum(snow)
    
    return features


def generate_synthetic_history(today_data, days=14):
    """Generate 14-day synthetic history based on today's weather."""
    np.random.seed(42)  # For consistency
    history = []
    
    for i in range(days):
        variation = (days - i) / days
        noise_temp = np.random.uniform(-3, 3) * variation
        
        day_data = {
            'max_temp': today_data['max_temp'] + noise_temp + np.random.uniform(-2, 2),
            'min_temp': today_data['min_temp'] + noise_temp + np.random.uniform(-2, 2),
            'precipitation': max(0, today_data['precipitation'] * np.random.uniform(0.5, 1.5)),
            'snow': max(0, today_data['snow'] * np.random.uniform(0.5, 1.5)),
            'snow_depth': max(0, today_data['snow_depth'] + np.random.uniform(-0.3, 0.3))
        }
        history.append(day_data)
    
    return history


@app.route('/')
def home():
    return render_template('index.html', models=list(available_models.keys()))


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        selected_model_name = data.get('model', 'Best (Default)')
        
        # Get today's weather input (simple form)
        today = {
            'max_temp': float(data.get('max_temp', 50)),
            'min_temp': float(data.get('min_temp', 35)),
            'precipitation': float(data.get('precipitation', 0)),
            'snow': float(data.get('snow', 0)),
            'snow_depth': float(data.get('snow_depth', 0))
        }
        
        # Generate synthetic 14-day history
        history = generate_synthetic_history(today)
        
        window_data = {
            'max_temp': [d['max_temp'] for d in history],
            'min_temp': [d['min_temp'] for d in history],
            'precipitation': [d['precipitation'] for d in history],
            'snow': [d['snow'] for d in history],
            'snow_depth': [d['snow_depth'] for d in history]
        }
        
        features = create_features_from_window(window_data)
        X = pd.DataFrame([features])
        
        for col in feature_columns:
            if col not in X.columns:
                X[col] = 0
        X = X[feature_columns]
        
        X_scaled = scaler.transform(X)
        
        selected_model = available_models.get(selected_model_name, model)
        prediction = selected_model.predict(X_scaled)[0]
        
        return jsonify({
            'prediction': round(prediction, 1),
            'model_used': selected_model_name,
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
