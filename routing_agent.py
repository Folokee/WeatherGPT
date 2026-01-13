"""
Routing Agent that determines which LLM agent should handle the user's request.
Uses an LLM to intelligently route queries to the appropriate specialist agent.
"""

from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from typing import Dict, Any
import json
import os

from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv

load_dotenv()


class RoutingAgent:
    """
    Intelligent routing agent that determines which specialized agent should handle a request.
    """
    
    def __init__(self, model_name: str = "llama2"):
        self.llm = ChatMistralAI(
            model=os.environ["MISTRAL_MODEL_NAME"],
            api_key=os.environ["MISTRAL_API_KEY"],
            base_url=os.environ["MISTRAL_API_BASE"],
            temperature=0.7
        )
        
        self.routing_prompt = PromptTemplate(
            input_variables=["user_query"],
            template="""You are a routing assistant for a weather analysis system. 

The system has the following specialized agents:
1. TEMPERATURE_ANALYSIS - Analyzes temperature trends, patterns, and forecasts
2. ET0_ANALYSIS - Analyzes evapotranspiration trends and irrigation needs
3. PREVENTIVE_MEASURES - Generates reports on preventive measures for rising temperatures and water management
4. FULL_ANALYSIS - Runs complete analysis including all three above

User query: "{user_query}"

Based on the user's query, determine which agent should handle it. Consider:
- If they ask about temperature specifically -> TEMPERATURE_ANALYSIS
- If they ask about evapotranspiration, irrigation, or water demand -> ET0_ANALYSIS
- If they ask about recommendations, actions, or preventive measures -> PREVENTIVE_MEASURES
- If they want a comprehensive report or multiple analyses -> FULL_ANALYSIS

Respond with ONLY the agent name (TEMPERATURE_ANALYSIS, ET0_ANALYSIS, PREVENTIVE_MEASURES, or FULL_ANALYSIS).

Agent:"""
        )
        
        self.chain = self.routing_prompt | self.llm
    
    def route(self, user_query: str) -> str:
        """
        Route user query to appropriate agent.
        
        Args:
            user_query: The user's question or request
        
        Returns:
            Agent name (TEMPERATURE_ANALYSIS, ET0_ANALYSIS, PREVENTIVE_MEASURES, or FULL_ANALYSIS)
        """
        result = self.chain.invoke({"user_query": user_query}).content.strip().upper()
        
        # Clean up the result
        if "TEMPERATURE" in result:
            return "TEMPERATURE_ANALYSIS"
        elif "ET0" in result or "EVAPOTRANSPIRATION" in result:
            return "ET0_ANALYSIS"
        elif "PREVENTIVE" in result or "MEASURES" in result:
            return "PREVENTIVE_MEASURES"
        else:
            return "FULL_ANALYSIS"


class QueryInterpreter:
    """
    Interprets user queries to extract forecast duration and other parameters.
    """
    
    def __init__(self, model_name: str = "llama2"):
        self.llm = ChatMistralAI(
            model=os.environ["MISTRAL_MODEL_NAME"],
            api_key=os.environ["MISTRAL_API_KEY"],
            base_url=os.environ["MISTRAL_API_BASE"],
            temperature=0.7
        )
        
        self.extraction_prompt = PromptTemplate(
            input_variables=["user_query"],
            template="""Extract the forecast duration from the user query.

User query: "{user_query}"

Look for mentions of:
- Number of days (e.g., "next 7 days", "5 days", "one week")
- Time periods (e.g., "this week" = 7 days, "next 3 days" = 3 days)

If no duration is specified, default to 7 days.

Respond with ONLY a number representing the number of days.

Days:"""
        )
        
        self.chain = self.extraction_prompt | self.llm
    
    def extract_forecast_days(self, user_query: str, default_days: int = 7) -> int:
        """
        Extract forecast duration from user query.
        
        Args:
            user_query: The user's question
            default_days: Default forecast duration
        
        Returns:
            Number of forecast days
        """
        try:
            result = self.chain.invoke({"user_query": user_query}).content.strip()
            # Extract first number from result
            import re
            match = re.search(r'\d+', result)
            if match:
                days = int(match.group())
                # Reasonable bounds
                return max(1, min(days, 30))
        except:
            pass
        
        return default_days


# Test the routing agent
if __name__ == "__main__":
    router = RoutingAgent()
    interpreter = QueryInterpreter()
    
    test_queries = [
        "What will the temperature be like next week?",
        "Show me ET0 trends for the next 5 days",
        "Give me recommendations for managing rising temperatures",
        "I need a complete weather analysis and action plan",
        "How should I adjust irrigation in the coming days?"
    ]
    
    print("="*60)
    print("ROUTING AGENT TESTS")
    print("="*60)
    
    for query in test_queries:
        agent = router.route(query)
        days = interpreter.extract_forecast_days(query)
        print(f"\nQuery: {query}")
        print(f"→ Routed to: {agent}")
        print(f"→ Forecast days: {days}")
