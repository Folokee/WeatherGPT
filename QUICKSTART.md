# Quick Start Guide

## Prerequisites
1. Python 3.8 or higher
2. Ollama installed (https://ollama.ai)
3. At least 8GB RAM (16GB recommended for training)

## Installation & Setup

### Option 1: Automated Setup (Windows)
```bash
# Run the automated setup script
setup.bat
```

### Option 2: Manual Setup

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Install and setup Ollama**:
```bash
# Install from https://ollama.ai, then:
ollama serve
# In another terminal:
ollama pull llama2
```

## Training the Model

### Windows:
```bash
train.bat
```

### Manual:
```bash
python train_model.py
```

Training takes 30-60 minutes and creates a `models/` directory with trained model files.

## Running the System

### Windows:
```bash
run_system.bat
```

### Manual:
```bash
# Make sure Ollama is running in another terminal:
ollama serve

# Start the API:
python api.py
```

The API will be available at `http://localhost:8000`

## Testing the System

### Using the Example Client:
```bash
python example_client.py
```

### Using cURL:
```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"What will the temperature be like next week?\"}"
```

### Using Python:
```python
import requests

response = requests.post(
    "http://localhost:8000/analyze",
    json={"query": "Give me a complete weather analysis for the next 5 days"}
)

print(response.json())
```

### Using the Interactive Docs:
Visit `http://localhost:8000/docs` in your browser for Swagger UI

## Example Queries

Try these queries with the system:

1. **Temperature Analysis**:
   - "What will the temperature be like next week?"
   - "Show me temperature trends for the next 5 days"

2. **ET0/Irrigation Analysis**:
   - "What are the irrigation needs for next week?"
   - "Show me ET0 trends for the next 3 days"

3. **Preventive Measures**:
   - "Give me recommendations for managing rising temperatures"
   - "What actions should I take for the upcoming heat?"

4. **Complete Analysis**:
   - "Give me a complete weather analysis for next week"
   - "I need a comprehensive report with recommendations"

## API Endpoints

- `POST /analyze` - Main analysis endpoint (takes natural language queries)
- `POST /forecast` - Simple forecast without LLM analysis
- `GET /health` - Check system health
- `GET /` - API information
- `GET /docs` - Interactive API documentation

## Troubleshooting

**Model not found error:**
- Run `python train_model.py` or `train.bat` first

**Ollama connection error:**
- Make sure Ollama is running: `ollama serve`
- Check llama2 is installed: `ollama pull llama2`

**Slow responses:**
- LLM analysis takes 10-30 seconds (normal)
- Use GPU for faster inference if available

**Memory errors during training:**
- Reduce `batch_size` in `train_model.py` (line with `batch_size=32`)
- Reduce `lookback_days` to 15 or 20

## System Architecture

```
User Query
    ↓
Routing Agent (determines which specialist to use)
    ↓
ML Forecasting Model (generates predictions)
    ↓
Specialized LLM Agents (analyze predictions)
    ├─ Temperature Analyzer
    ├─ ET0 Analyzer
    └─ Report Generator
    ↓
Structured Response
```

## Files Overview

- `train_model.py` - Trains the LSTM forecasting model
- `llm_agents.py` - LLM agents for analysis
- `routing_agent.py` - Query routing logic
- `api.py` - FastAPI server
- `example_client.py` - Example usage
- `requirements.txt` - Python dependencies
- `*.bat` - Windows automation scripts

## Next Steps

1. ✅ Install dependencies
2. ✅ Setup Ollama
3. ⏳ Train the model (30-60 min)
4. 🚀 Start the API
5. 🧪 Test with example queries

For more details, see [README.md](README.md)
