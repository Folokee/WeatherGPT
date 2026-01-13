"""
Example client script demonstrating how to interact with the Weather Analysis API.
"""

import requests
import json
from typing import Dict, Any


class WeatherAnalysisClient:
    """Client for interacting with the Weather Analysis API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
    
    def analyze(self, query: str, forecast_days: int = None) -> Dict[str, Any]:
        """
        Send a query to the analysis endpoint.
        
        Args:
            query: Natural language question or request
            forecast_days: Optional number of days to forecast
        
        Returns:
            Analysis response
        """
        url = f"{self.base_url}/analyze"
        payload = {"query": query}
        
        if forecast_days:
            payload["forecast_days"] = forecast_days
        
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
    
    def get_forecast(self, days: int = 7) -> Dict[str, Any]:
        """
        Get raw forecast without LLM analysis.
        
        Args:
            days: Number of days to forecast
        
        Returns:
            Forecast data
        """
        url = f"{self.base_url}/forecast"
        response = requests.post(url, params={"days": days})
        response.raise_for_status()
        return response.json()
    
    def health_check(self) -> Dict[str, Any]:
        """Check API health status."""
        url = f"{self.base_url}/health"
        response = requests.get(url)
        response.raise_for_status()
        return response.json()
    
    def print_analysis(self, result: Dict[str, Any]):
        """Pretty print analysis results."""
        print("\n" + "="*70)
        print(f"QUERY: {result['query']}")
        print("="*70)
        print(f"Agent Used: {result['agent_used']}")
        print(f"Forecast Days: {result['forecast_days']}")
        print(f"Timestamp: {result['timestamp']}")
        
        if result.get('predictions'):
            print("\n" + "-"*70)
            print("PREDICTIONS:")
            print("-"*70)
            temps = result['predictions']['temperature']
            et0s = result['predictions']['et0']
            
            print(f"{'Day':<6} {'Temperature (°C)':<20} {'ET0 (mm)':<15}")
            print("-"*70)
            for i, (temp, et0) in enumerate(zip(temps, et0s), 1):
                print(f"{i:<6} {temp:<20.1f} {et0:<15.2f}")
        
        if result.get('temperature_analysis'):
            print("\n" + "-"*70)
            print("TEMPERATURE ANALYSIS:")
            print("-"*70)
            print(result['temperature_analysis'])
        
        if result.get('et0_analysis'):
            print("\n" + "-"*70)
            print("ET0 ANALYSIS:")
            print("-"*70)
            print(result['et0_analysis'])
        
        if result.get('preventive_measures_report'):
            print("\n" + "-"*70)
            print("PREVENTIVE MEASURES REPORT:")
            print("-"*70)
            print(result['preventive_measures_report'])
        
        print("\n" + "="*70 + "\n")


def main():
    """Run example queries."""
    client = WeatherAnalysisClient()
    
    # Check API health
    print("Checking API health...")
    health = client.health_check()
    print(f"API Status: {health['status']}")
    
    if not health.get('forecaster_loaded'):
        print("⚠️  Warning: Model not loaded. Please train the model first.")
        return
    
    # Example queries
    queries = [
        "What will the temperature be like next week?",
        "Show me ET0 trends for the next 5 days",
        "Give me a complete analysis with recommendations for the next 3 days"
    ]
    
    for query in queries:
        print(f"\n📝 Processing: {query}")
        try:
            result = client.analyze(query)
            client.print_analysis(result)
        except requests.exceptions.RequestException as e:
            print(f"❌ Error: {e}")
        
        input("Press Enter to continue...")


if __name__ == "__main__":
    print("="*70)
    print("WEATHER ANALYSIS SYSTEM - CLIENT EXAMPLE")
    print("="*70)
    print("\n⚠️  Make sure the API server is running: python api.py\n")
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExiting...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
