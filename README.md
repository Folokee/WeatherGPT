# Weather Analysis System

An AI-powered weather forecasting and analysis system for Algiers that combines Machine Learning predictions with LLM-based insights.

## System Architecture

The system consists of:

1. **ML Forecasting Model** (LSTM-based)
   - Forecasts temperature and ET0 (evapotranspiration) for upcoming days
   - Trained on 20+ years of Algiers weather data
   - Uses 14 weather features including temperature, precipitation, wind, and solar radiation

2. **Specialized LLM Agents** (Using OpenRouter API)
   - **Temperature Trends Analyzer**: Analyzes temperature patterns and trends
   - **ET0 Trends Analyzer**: Analyzes evapotranspiration and irrigation needs
   - **Preventive Measures Generator**: Creates comprehensive PDF reports with charts, tables, and actionable recommendations

3. **Routing Agent**
   - Intelligently routes user queries to the most appropriate specialist agent
   - Extracts forecast duration from natural language queries

4. **REST API** (FastAPI)
   - Exposes the system through HTTP endpoints
   - Handles user queries and returns structured analysis

## Features

- 📊 **Accurate Forecasting**: LSTM-based predictions for temperature and ET0
- 🤖 **Intelligent Routing**: Automatically selects the right agent for each query
- 💬 **Natural Language Interface**: Ask questions in plain English
- 📈 **Trend Analysis**: Comprehensive analysis of weather patterns
- 🌾 **Agricultural Insights**: Irrigation and crop management recommendations
- 🚨 **Preventive Measures**: PDF reports with charts and tables for temperature and water management
- 🌐 **RESTful API**: Easy integration with other applications

## Prerequisites

- Python 3.8+
- OpenRouter API key (get one at https://openrouter.ai)
- CUDA-capable GPU (recommended for training)

## Installation

### Step 1: Clone or Navigate to Project Directory

### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Create Environment Configuration File

Create a `.env` file in the project root directory:

```bash
# For Windows
type nul > .env

# For Linux/Mac
touch .env
```

Then add your OpenRouter API credentials to the `.env` file:

```env
MISTRAL_API_KEY=your_openrouter_api_key_here
MISTRAL_API_BASE=https://openrouter.ai/api/v1
MISTRAL_MODEL_NAME=mistralai/devstral-2512:free
```

**To get your API key:**
1. Visit https://openrouter.ai
2. Sign up or log in
3. Go to "Keys" section
4. Create a new API key
5. Copy and paste it into your `.env` file

**Important:** Never commit your `.env` file to version control. It's already included in `.gitignore`.

## Usage

### Step 1: Train the ML Model

Before using the system, train the ML model on the weather data:

```bash
python train_model.py
```

This script will:
- Load and process the Algiers weather data from `Algiers_Weather_Data.csv.csv`
- Split data into training (80%) and validation (20%) sets
- Train an LSTM model on 20+ years of historical data
- Save the trained model and scalers to the `models/` directory
- Display training progress with loss metrics
- Generate visualizations of training performance

**Expected outputs:**
- `models/weather_forecaster.keras` - The trained LSTM model
- `models/scaler_features.pkl` - Feature scaler
- `models/scaler_temp.pkl` - Temperature scaler
- `models/scaler_et0.pkl` - ET0 scaler
- `models/metadata.json` - Model metadata and parameters

**Training time:** Approximately 30-60 minutes depending on your hardware (GPU recommended).

**Note:** The training script will automatically create the `models/` directory if it doesn't exist.

### Step 2: Start the API Server

```bash
python api.py
```

The API will be available at:
- API endpoint: `http://localhost:8000`
- Interactive docs: `http://localhost:8000/docs`
- Alternative docs: `http://localhost:8000/redoc`

### Step 3: Make Requests

#### Using Python:

```python
import requests

response = requests.post(
    "http://localhost:8000/analyze",
    json={
        "query": "What will the temperature be like next week?"
    }
)

result = response.json()
print(result['temperature_analysis'])
```

#### Using cURL:

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{"query": "Give me a complete weather analysis for the next 5 days"}'
```

#### Using the Interactive Docs:

Visit `http://localhost:8000/docs` and use the Swagger UI to test endpoints interactively.

## API Endpoints

### POST `/analyze`

Main endpoint for weather analysis.

**Request Body**:
```json
{
  "query": "What are the temperature trends for next week?",
  "forecast_days": 7  // Optional, will be extracted from query if not provided
}
```

**Response**:
```json
{
  "query": "What are the temperature trends for next week?",
  "agent_used": "TEMPERATURE_ANALYSIS",
  "forecast_days": 7,
  "predictions": {
    "temperature": [22.5, 23.1, 24.2, ...],
    "et0": [3.2, 3.5, 3.8, ...]
  },
  "temperature_analysis": "Detailed temperature analysis...",
  "et0_analysis": "ET0 analysis if applicable...",
  "preventive_measures_report": "Path to generated PDF report...",
  "timestamp": "2026-01-08T10:30:00"
}
```

### POST `/forecast`

Simple forecast endpoint without LLM analysis.

**Parameters**:
- `days` (query parameter): Number of days to forecast (default: 7)

### GET `/health`

Health check endpoint to verify system status.

### GET `/`

Root endpoint with API information.

## Example Queries

The routing agent intelligently handles various types of queries:

- **Temperature Analysis**: 
  - "What will the temperature be like next week?"
  - "Show me temperature trends for the next 5 days"
  - "Will it get hotter in the coming days?"

- **ET0 Analysis**:
  - "What are the irrigation needs for next week?"
  - "Show me ET0 trends for the next 3 days"
  - "How much water will crops need?"

- **Preventive Measures**:
  - "Give me recommendations for managing rising temperatures"
  - "What actions should I take for the upcoming heat?"
  - "Provide preventive measures for the next week"

- **Full Analysis**:
  - "Give me a complete weather analysis for next week"
  - "I need a comprehensive report with recommendations"
  - "Analyze everything for the next 5 days"

## Project Structure

```
prj/
├── Algiers_Weather_Data.csv.csv  # Weather dataset (2002-present)
├── train_model.py                # ML model training script
├── llm_agents.py                 # LLM agents implementation
├── routing_agent.py              # Query routing logic
├── api.py                        # FastAPI application
├── .env                          # Environment variables (create this!)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── models/                       # Saved models (created after training)
    ├── weather_forecaster.keras
    ├── scaler_features.pkl
    ├── scaler_temp.pkl
    ├── scaler_et0.pkl
    └── metadata.json
```

## Model Details

### ML Forecasting Model

- **Architecture**: LSTM (Long Short-Term Memory)
- **Lookback Window**: 30 days
- **Input Features** (14):
  - Weather code
  - Temperature (max, min, apparent max/min/mean)
  - Precipitation (sum, rain, snowfall, hours)
  - Wind (speed, gusts, direction)
  - Solar radiation

- **Output**: 
  - Temperature (°C)
  - ET0 evapotranspiration (mm)

- **Training Data**: 7,900+ daily records from 2002-2024

### LLM Agents

- **Base Model**: Mistral Devstral 2512 (via OpenRouter)
- **Framework**: LangChain
- **Temperature Settings**: 
  - Routing: 0.7 (balanced)
  - Analysis: 0.7 (balanced)
  - Report Generation: 0.8 (creative)

## Troubleshooting

### "Model not found" error
- Make sure you've run `python train_model.py` first
- Check that the `models/` directory exists and contains the model files
- Verify all four files are present: `weather_forecaster.keras`, `scaler_features.pkl`, `scaler_temp.pkl`, `scaler_et0.pkl`

### "KeyError: 'MISTRAL_API_KEY'" or environment variable errors
- Ensure you've created the `.env` file in the project root
- Verify the `.env` file contains all required variables
- Make sure `python-dotenv` is installed: `pip install python-dotenv`
- Check that there are no spaces around the `=` sign in `.env`
- Restart your terminal/IDE after creating the `.env` file

### "API key invalid" or authentication errors
- Verify your OpenRouter API key is correct
- Check if your API key has sufficient credits
- Visit https://openrouter.ai to manage your account

### "CUDA out of memory" during training
- Reduce `batch_size` in `train_model.py` (try 16 or 8)
- Use a smaller `lookback_days` value (try 20 instead of 30)
- Train on CPU (slower but will work): Set `CUDA_VISIBLE_DEVICES=-1` environment variable

### Slow API responses
- LLM inference can take 10-30 seconds depending on the model and network
- For production, consider using a faster model
- Check your internet connection as requests go through OpenRouter API

### Training script fails or produces poor results
- Ensure the CSV file `Algiers_Weather_Data.csv.csv` is in the project directory
- Check that the CSV has all required columns
- Verify you have enough disk space (at least 500MB free)

## Performance Considerations

- **Model Training**: 30-60 minutes (depends on hardware)
- **Prediction Generation**: <1 second
- **LLM Analysis**: 10-30 seconds per agent (depends on network and API)
- **Full Analysis**: 30-90 seconds (runs 3 agents sequentially)
- **PDF Generation**: 5-15 seconds (includes chart generation)

## Future Enhancements

- [ ] Add caching for frequently requested forecasts
- [ ] Support for multiple cities/regions
- [ ] Real-time weather data integration
- [ ] Model retraining pipeline with automated updates
- [ ] Support for additional LLM providers (OpenAI, Anthropic, etc.)
- [ ] Web interface for easier interaction
- [ ] Historical analysis capabilities
- [ ] Email/SMS alerts for critical conditions
- [ ] Multi-language support
- [ ] Export reports in multiple formats (PDF, DOCX, HTML)

## License

This project is provided as-is for educational and research purposes.

## Support

For issues or questions, please refer to the documentation or create an issue in the project repository.

## Credits

- Weather data: Open-Meteo Historical Weather API
- LLM Provider: OpenRouter
- ML Framework: TensorFlow/Keras
- API Framework: FastAPI
- PDF Generation: ReportLab