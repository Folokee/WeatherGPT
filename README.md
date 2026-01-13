# Weather Analysis System

An AI-powered weather forecasting and analysis system for Algiers that combines Machine Learning predictions with LLM-based insights.

## System Architecture

The system consists of:

1. **ML Forecasting Model** (LSTM-based)
   - Forecasts temperature and ET0 (evapotranspiration) for upcoming days
   - Trained on 20+ years of Algiers weather data
   - Uses 14 weather features including temperature, precipitation, wind, and solar radiation

2. **Specialized LLM Agents** (Using Ollama)
   - **Temperature Trends Analyzer**: Analyzes temperature patterns and trends
   - **ET0 Trends Analyzer**: Analyzes evapotranspiration and irrigation needs
   - **Preventive Measures Generator**: Creates comprehensive reports with actionable recommendations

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
- 🚨 **Preventive Measures**: Actionable reports for temperature and water management
- 🌐 **RESTful API**: Easy integration with other applications

## Prerequisites

- Python 3.8+
- Ollama (for LLM agents)
- CUDA-capable GPU (recommended for training)

## Installation

1. **Clone or navigate to the project directory**

2. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

3. **Install and setup Ollama**:
```bash
# Install Ollama from https://ollama.ai
# Then pull the required model
ollama pull llama2
```

4. **Start Ollama server**:
```bash
ollama serve
```

## Usage

### Step 1: Train the Model

Before using the system, train the ML model on the weather data:

```bash
python train_model.py
```

This will:
- Load and process the Algiers weather data
- Train an LSTM model on 20+ years of data
- Save the trained model to the `models/` directory
- Takes approximately 30-60 minutes depending on your hardware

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
  "preventive_measures_report": "Full report if applicable...",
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

- **Base Model**: Llama 2 (via Ollama)
- **Framework**: LangChain
- **Temperature Settings**: 
  - Routing: 0.3 (deterministic)
  - Analysis: 0.7 (balanced)
  - Report Generation: 0.8 (creative)

## Troubleshooting

### "Model not found" error
- Make sure you've run `python train_model.py` first
- Check that the `models/` directory exists and contains the model files

### "Ollama connection refused"
- Ensure Ollama is running: `ollama serve`
- Verify the llama2 model is installed: `ollama pull llama2`

### "CUDA out of memory" during training
- Reduce `batch_size` in `train_model.py`
- Use a smaller `lookback_days` value
- Train on CPU (slower but will work)

### Slow API responses
- LLM inference can take 10-30 seconds depending on hardware
- Consider using a smaller model or GPU acceleration
- For production, consider using a hosted LLM API

## Performance Considerations

- **Model Training**: 30-60 minutes (depends on hardware)
- **Prediction Generation**: <1 second
- **LLM Analysis**: 10-30 seconds per agent
- **Full Analysis**: 30-90 seconds (runs 3 agents sequentially)

## Future Enhancements

- [ ] Add caching for frequently requested forecasts
- [ ] Support for multiple cities/regions
- [ ] Real-time weather data integration
- [ ] Model retraining pipeline
- [ ] Support for additional LLM providers
- [ ] Web interface for easier interaction
- [ ] Historical analysis capabilities
- [ ] Email/SMS alerts for critical conditions

## License

This project is provided as-is for educational and research purposes.

## Support

For issues or questions, please refer to the documentation or create an issue in the project repository.
