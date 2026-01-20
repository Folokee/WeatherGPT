"""
FastAPI application that exposes the weather analysis system through REST endpoints.
Main endpoint receives user prompts and returns intelligent analysis.
"""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from dotenv import load_dotenv
import os

load_dotenv()

from train_model import WeatherForecaster
from llm_agents import (
    TemperatureTrendsAnalyzer,
    ET0TrendsAnalyzer,
    PreventiveMeasuresReportGenerator,
    WeatherAnalysisOrchestrator,
)
from routing_agent import RoutingAgent, QueryInterpreter


# Initialize FastAPI app
app = FastAPI(
    title="Weather Analysis System",
    description="AI-powered weather forecasting and analysis system for Algiers",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated PDF reports
os.makedirs("reports", exist_ok=True)
app.mount("/reports", StaticFiles(directory="reports"), name="reports")


# Request/Response models
class QueryRequest(BaseModel):
    """User query request model."""

    query: str = Field(..., description="User's question or request")
    forecast_days: Optional[int] = Field(
        None,
        description="Number of days to forecast (1-30). If not provided, will be extracted from query or default to 7",
    )


class AnalysisResponse(BaseModel):
    """Analysis response model."""

    query: str
    agent_used: str
    forecast_days: int
    predictions: Optional[Dict[str, list]] = None
    temperature_analysis: Optional[str] = None
    et0_analysis: Optional[str] = None
    preventive_measures_report: Optional[str] = None
    timestamp: str


# Global variables for models and agents
forecaster: Optional[WeatherForecaster] = None
routing_agent: Optional[RoutingAgent] = None
query_interpreter: Optional[QueryInterpreter] = None
temp_analyzer: Optional[TemperatureTrendsAnalyzer] = None
et0_analyzer: Optional[ET0TrendsAnalyzer] = None
report_generator: Optional[PreventiveMeasuresReportGenerator] = None
orchestrator: Optional[WeatherAnalysisOrchestrator] = None
recent_data: Optional[pd.DataFrame] = None


@app.on_event("startup")
async def startup_event():
    """Load models and agents on startup."""
    global forecaster, routing_agent, query_interpreter
    global temp_analyzer, et0_analyzer, report_generator, orchestrator
    global recent_data

    print("🚀 Starting Weather Analysis System...")

    try:
        # Load forecasting model
        print("📊 Loading ML forecasting model...")
        forecaster = WeatherForecaster()
        forecaster.load(model_dir="models")

        # Load recent data for forecasting
        print("📁 Loading recent weather data...")
        df = pd.read_csv("Algiers_Weather_Data.csv.csv")
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time")
        recent_data = df.tail(30)  # Last 30 days

        # Initialize LLM agents
        print("🤖 Initializing LLM agents...")
        routing_agent = RoutingAgent()
        query_interpreter = QueryInterpreter()
        temp_analyzer = TemperatureTrendsAnalyzer()
        et0_analyzer = ET0TrendsAnalyzer()
        report_generator = PreventiveMeasuresReportGenerator()
        orchestrator = WeatherAnalysisOrchestrator()

        print("✅ System ready!")

    except Exception as e:
        print(f"❌ Error during startup: {e}")
        print("⚠️  Please ensure:")
        print("   1. Model is trained (run train_model.py)")
        print("   2. Ollama is running with llama2 model")
        print("   3. CSV data file exists")
        raise


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Weather Analysis System API",
        "version": "1.0.0",
        "endpoints": {
            "/analyze": "POST - Main analysis endpoint",
            "/health": "GET - Health check",
            "/docs": "GET - API documentation",
        },
        "status": "running",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "forecaster_loaded": forecaster is not None,
        "agents_loaded": routing_agent is not None,
        "data_loaded": recent_data is not None,
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_query(request: QueryRequest):
    """
    Main analysis endpoint. Receives user query and returns appropriate analysis.

    The system will:
    1. Route the query to the appropriate specialized agent
    2. Generate weather forecasts using ML model
    3. Perform LLM-based analysis based on the routing decision
    4. Return comprehensive results
    """
    try:
        # Extract forecast days
        forecast_days = request.forecast_days
        if forecast_days is None:
            forecast_days = query_interpreter.extract_forecast_days(request.query)

        forecast_days = max(1, min(forecast_days, 30))

        # Route query to appropriate agent
        print(f"📝 Query: {request.query}")
        agent_used = routing_agent.route(request.query)
        print(f"🎯 Routed to: {agent_used}")

        # Generate predictions
        print(f"🔮 Generating {forecast_days}-day forecast...")
        predictions = forecaster.predict(recent_data, forecast_days=forecast_days)

        # Initialize response
        response_data = {
            "query": request.query,
            "agent_used": agent_used,
            "forecast_days": forecast_days,
            "predictions": predictions,
            "timestamp": datetime.now().isoformat(),
        }

        # Execute appropriate analysis based on routing
        if agent_used == "TEMPERATURE_ANALYSIS":
            print("🌡️  Running temperature analysis...")
            temp_analysis = temp_analyzer.analyze(
                predictions["temperature"], forecast_days
            )
            response_data["temperature_analysis"] = temp_analysis

        elif agent_used == "ET0_ANALYSIS":
            print("💧 Running ET0 analysis...")
            et0_analysis = et0_analyzer.analyze(predictions["et0"], forecast_days)
            response_data["et0_analysis"] = et0_analysis

        elif agent_used == "PREVENTIVE_MEASURES":
            print("📊 Generating full analysis for preventive measures...")
            # Need both analyses for the report
            temp_analysis = temp_analyzer.analyze(
                predictions["temperature"], forecast_days
            )
            et0_analysis = et0_analyzer.analyze(predictions["et0"], forecast_days)
            report = report_generator.generate_report(
                temp_analysis=temp_analysis,
                et0_analysis=et0_analysis,
                temp_predictions=predictions["temperature"],
                et0_predictions=predictions["et0"],
                forecast_days=forecast_days,
            )
            response_data["temperature_analysis"] = temp_analysis
            response_data["et0_analysis"] = et0_analysis
            response_data["preventive_measures_report"] = report

        else:  # FULL_ANALYSIS
            print("🔍 Running complete analysis...")
            analyses = orchestrator.run_full_analysis(predictions, forecast_days)
            response_data["temperature_analysis"] = analyses.get("temperature_analysis")
            response_data["et0_analysis"] = analyses.get("et0_analysis")
            response_data["preventive_measures_report"] = analyses.get(
                "preventive_measures_report"
            ) or analyses.get("pdf_report")

        print("✅ Analysis complete!")
        return AnalysisResponse(**response_data)

    except Exception as e:
        print(f"❌ Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/forecast")
async def get_forecast(days: int = 7):
    """
    Simple forecast endpoint that returns raw predictions without LLM analysis.

    Args:
        days: Number of days to forecast (1-30)
    """
    try:
        days = max(1, min(days, 30))
        predictions = forecaster.predict(recent_data, forecast_days=days)

        return {
            "forecast_days": days,
            "predictions": predictions,
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error generating forecast: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("WEATHER ANALYSIS SYSTEM API")
    print("=" * 60)
    print("\n🌐 Starting server...")
    print("📍 Access the API at: http://localhost:8000")
    print("📖 API documentation: http://localhost:8000/docs")
    print("\n⚠️  Make sure:")
    print("   1. ML model is trained (models/ directory exists)")
    print("   2. Ollama is running: ollama serve")
    print("   3. Llama2 model is available: ollama pull llama2")
    print("\n" + "=" * 60 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
