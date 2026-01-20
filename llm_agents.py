"""
LLM Agents using OpenRouter API and LangChain for weather analysis and PDF report generation.
This module defines specialized agents for:
1. Temperature trends analysis
2. ET0 trends analysis
3. PDF preventive measures report generation with charts and tables
"""

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import PromptTemplate
from typing import Dict, List, Optional
import json
import os
import re
from datetime import datetime
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from dotenv import load_dotenv

load_dotenv()


class TemperatureTrendsAnalyzer:
    """LLM agent for analyzing temperature trends."""

    def __init__(self):
        self.llm = ChatMistralAI(
            model=os.environ["MISTRAL_MODEL_NAME"],
            api_key=os.environ["MISTRAL_API_KEY"],
            base_url=os.environ["MISTRAL_API_BASE"],
            temperature=0.7,
        )

        self.prompt = PromptTemplate(
            input_variables=["predictions", "forecast_days"],
            template="""You are a meteorological expert analyzing temperature trends.

Given the following temperature predictions for the next {forecast_days} days:
{predictions}

Analyze the temperature trends and provide:
1. Overall trend (increasing, decreasing, or stable)
2. Average temperature
3. Temperature range (min to max)
4. Any notable patterns or fluctuations
5. Comparison to normal seasonal patterns for Algiers

Be concise but informative. Focus on actionable insights.

Analysis:""",
        )

        self.chain = self.prompt | self.llm

    def analyze(self, predictions: List[float], forecast_days: int) -> str:
        """Analyze temperature predictions and return insights."""
        predictions_str = "\n".join(
            [f"Day {i+1}: {temp:.1f}°C" for i, temp in enumerate(predictions)]
        )

        result = self.chain.invoke(
            {"predictions": predictions_str, "forecast_days": forecast_days}
        )

        return result.content.strip()


class ET0TrendsAnalyzer:
    """LLM agent for analyzing ET0 (evapotranspiration) trends."""

    def __init__(self):
        self.llm = ChatMistralAI(
            model=os.environ["MISTRAL_MODEL_NAME"],
            api_key=os.environ["MISTRAL_API_KEY"],
            base_url=os.environ["MISTRAL_API_BASE"],
            temperature=0.7,
        )

        self.prompt = PromptTemplate(
            input_variables=["predictions", "forecast_days"],
            template="""You are an agricultural and irrigation expert analyzing evapotranspiration (ET0) trends.

Given the following ET0 predictions for the next {forecast_days} days:
{predictions}

Analyze the ET0 trends and provide:
1. Overall trend in water demand
2. Average daily ET0
3. Range of ET0 values
4. Implications for irrigation needs
5. Water stress assessment for crops

Be concise but informative. Focus on practical agricultural implications.

Analysis:""",
        )

        self.chain = self.prompt | self.llm

    def analyze(self, predictions: List[float], forecast_days: int) -> str:
        """Analyze ET0 predictions and return insights."""
        predictions_str = "\n".join(
            [f"Day {i+1}: {et0:.2f} mm" for i, et0 in enumerate(predictions)]
        )

        result = self.chain.invoke(
            {"predictions": predictions_str, "forecast_days": forecast_days}
        )

        return result.content.strip()


class PreventiveMeasuresReportGenerator:
    """LLM agent for generating PDF preventive measures reports with charts and tables."""

    def __init__(self):
        self.llm = ChatMistralAI(
            model=os.environ["MISTRAL_MODEL_NAME"],
            api_key=os.environ["MISTRAL_API_KEY"],
            base_url=os.environ["MISTRAL_API_BASE"],
            temperature=0.8,
        )

        # Structure definition prompt
        self.structure_prompt = PromptTemplate(
            input_variables=["temp_analysis", "et0_analysis", "forecast_days"],
            template="""You are an expert in climate adaptation and agricultural management for the Algiers region.

Based on the following analyses:

TEMPERATURE TRENDS:
{temp_analysis}

EVAPOTRANSPIRATION (ET0) TRENDS:
{et0_analysis}

Create a report structure for preventive measures for the next {forecast_days} days.

Return ONLY valid JSON in this format:
{{
  "title": "Preventive Measures Report - Weather Forecast Analysis",
  "sections": [
    {{
      "heading": "Executive Summary",
      "subsections": ["Key Risks Identified", "Priority Actions"]
    }},
    {{
      "heading": "Temperature Management",
      "subsections": ["Heat Stress Mitigation", "Public Health Advisories", "Agricultural Protection"]
    }},
    {{
      "heading": "Water Management Strategies",
      "subsections": ["Irrigation Scheduling", "Water Conservation", "Crop-Specific Guidance"]
    }},
    {{
      "heading": "Immediate Actions",
      "subsections": ["Next 24-48 Hours"]
    }},
    {{
      "heading": "Short-Term Actions",
      "subsections": ["Next Week Planning"]
    }},
    {{
      "heading": "Monitoring Recommendations",
      "subsections": ["Key Indicators to Track"]
    }}
  ]
}}""",
        )

        # Content generation prompt
        self.content_prompt = PromptTemplate(
            input_variables=[
                "structure",
                "temp_analysis",
                "et0_analysis",
                "temp_data",
                "et0_data",
                "forecast_days",
            ],
            template="""Generate detailed content for ALL subsections of this preventive measures report.

REPORT STRUCTURE:
{structure}

TEMPERATURE ANALYSIS:
{temp_analysis}

TEMPERATURE DATA:
{temp_data}

ET0 ANALYSIS:
{et0_analysis}

ET0 DATA:
{et0_data}

FORECAST PERIOD: {forecast_days} days

Generate comprehensive content for EVERY subsection. Include:
- 2-4 paragraphs per subsection
- Specific data and statistics
- Actionable recommendations
- Use markdown tables where appropriate
- Use chart syntax: [CHART:bar] {{"Day 1": 22.5, "Day 2": 23.1}}
- Use chart syntax: [CHART:line] {{"Day 1": 3.2, "Day 2": 3.5}}

Return ONLY a JSON object where keys are subsection names and values are the content:
{{
  "Key Risks Identified": "Content here...\\n\\nMore content...",
  "Priority Actions": "Content here with table:\\n\\n| Action | Priority |\\n|--------|----------|\\n| Action 1 | High |",
  "Heat Stress Mitigation": "Content with chart...\\n\\n[CHART:line] {{...}}"
}}""",
        )

    def _create_chart(self, data_dict: dict, chart_type: str = "bar") -> str:
        """Create a chart image and return the file path."""
        fig, ax = plt.subplots(figsize=(8, 5))

        labels = list(data_dict.keys())
        values = [float(v) for v in data_dict.values()]

        if chart_type == "bar":
            ax.bar(labels, values, color="#3498db")
            ax.set_ylabel("Value")
        elif chart_type == "line":
            ax.plot(labels, values, marker="o", color="#e74c3c", linewidth=2)
            ax.set_ylabel("Value")
        elif chart_type == "pie":
            ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
            ax.axis("equal")

        if chart_type != "pie":
            plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        temp_path = f"temp_chart_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
        plt.savefig(temp_path, dpi=150, bbox_inches="tight")
        plt.close()

        return temp_path

    def _parse_markdown_table(self, table_text: str) -> list:
        """Parse markdown table into list of lists."""
        lines = [
            line.strip() for line in table_text.strip().split("\n") if line.strip()
        ]
        lines = [line for line in lines if not re.match(r"^\|[\s\-\|:]+\|$", line)]

        table_data = []
        for line in lines:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            table_data.append(cells)

        return table_data

    def _create_pdf(
        self,
        structure: dict,
        content_map: dict,
        filename: str,
        temp_data: List[float],
        et0_data: List[float],
    ) -> str:
        """Create the PDF report with charts and tables."""
        doc = SimpleDocTemplate(
            filename,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18,
        )

        elements = []
        styles = getSampleStyleSheet()

        # Custom styles
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Heading1"],
            fontSize=24,
            textColor=colors.HexColor("#2C3E50"),
            spaceAfter=30,
            alignment=TA_CENTER,
            bold=True,
        )

        heading_style = ParagraphStyle(
            "CustomHeading",
            parent=styles["Heading2"],
            fontSize=16,
            textColor=colors.HexColor("#34495E"),
            spaceAfter=12,
            spaceBefore=20,
            bold=True,
        )

        subheading_style = ParagraphStyle(
            "CustomSubHeading",
            parent=styles["Heading3"],
            fontSize=14,
            textColor=colors.HexColor("#5D6D7E"),
            spaceAfter=10,
            spaceBefore=15,
            bold=True,
        )

        body_style = ParagraphStyle(
            "CustomBody",
            parent=styles["BodyText"],
            fontSize=11,
            alignment=TA_JUSTIFY,
            spaceAfter=12,
            leading=16,
        )

        # Title and date
        elements.append(Paragraph(structure.get("title", "Report"), title_style))
        elements.append(Spacer(1, 0.2 * inch))

        date_text = f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}"
        elements.append(Paragraph(date_text, styles["Italic"]))
        elements.append(Spacer(1, 0.5 * inch))

        temp_chart_files = []

        # Process sections
        for section in structure.get("sections", []):
            section_heading = section.get("heading", "")
            elements.append(Paragraph(section_heading, heading_style))

            for subsection in section.get("subsections", []):
                subsection_heading = (
                    subsection
                    if isinstance(subsection, str)
                    else subsection.get("heading", "")
                )
                elements.append(Paragraph(subsection_heading, subheading_style))

                subsection_content = content_map.get(subsection_heading, "")

                if not subsection_content:
                    elements.append(
                        Paragraph(
                            f"[Content pending for {subsection_heading}]", body_style
                        )
                    )
                    continue

                # Parse content for tables/charts
                parts = re.split(
                    r"(\|[^\n]+\|(?:\n\|[^\n]+\|)+|\[CHART:\w+\]\s*\{[^}]+\})",
                    subsection_content,
                )

                for part in parts:
                    part = part.strip()
                    if not part:
                        continue

                    # Markdown table
                    if part.startswith("|") and "\n|" in part:
                        table_data = self._parse_markdown_table(part)
                        if table_data:
                            t = Table(table_data, hAlign="LEFT")
                            t.setStyle(
                                TableStyle(
                                    [
                                        (
                                            "BACKGROUND",
                                            (0, 0),
                                            (-1, 0),
                                            colors.HexColor("#3498db"),
                                        ),
                                        (
                                            "TEXTCOLOR",
                                            (0, 0),
                                            (-1, 0),
                                            colors.whitesmoke,
                                        ),
                                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                        ("FONTSIZE", (0, 0), (-1, 0), 11),
                                        ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                                        ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                                        ("GRID", (0, 0), (-1, -1), 1, colors.black),
                                        ("FONTSIZE", (0, 1), (-1, -1), 10),
                                    ]
                                )
                            )
                            elements.append(t)
                            elements.append(Spacer(1, 0.2 * inch))

                    # Chart
                    elif part.startswith("[CHART:"):
                        match = re.match(r"\[CHART:(\w+)\]\s*(\{[^}]+\})", part)
                        if match:
                            chart_type = match.group(1).lower()
                            data_json = match.group(2)
                            try:
                                data_dict = json.loads(data_json)
                                chart_path = self._create_chart(data_dict, chart_type)
                                temp_chart_files.append(chart_path)

                                img = Image(chart_path, width=5 * inch, height=3 * inch)
                                elements.append(img)
                                elements.append(Spacer(1, 0.2 * inch))
                            except Exception as e:
                                print(f"[ERROR] Chart generation failed: {e}")
                                elements.append(
                                    Paragraph(f"[Chart: {data_json}]", body_style)
                                )

                    # Regular text
                    else:
                        paragraphs = part.split("\n\n")
                        for para in paragraphs:
                            if para.strip():
                                elements.append(Paragraph(para.strip(), body_style))
                                elements.append(Spacer(1, 0.1 * inch))

            elements.append(Spacer(1, 0.3 * inch))

        # Build PDF
        doc.build(elements)

        # Cleanup temp files
        for temp_file in temp_chart_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except Exception as e:
                print(f"[WARNING] Could not delete temp file {temp_file}: {e}")

        return filename

    def generate_report(
        self,
        temp_analysis: str,
        et0_analysis: str,
        temp_predictions: List[float],
        et0_predictions: List[float],
        forecast_days: int,
        filename: Optional[str] = None,
    ) -> str:
        """Generate comprehensive PDF preventive measures report."""

        # Step 1: Define structure
        print("📋 Defining report structure...")
        structure_result = self.llm.invoke(
            self.structure_prompt.format(
                temp_analysis=temp_analysis,
                et0_analysis=et0_analysis,
                forecast_days=forecast_days,
            )
        )

        structure_content = structure_result.content.strip()
        if "```json" in structure_content:
            structure_content = (
                structure_content.split("```json")[1].split("```")[0].strip()
            )
        elif "```" in structure_content:
            structure_content = (
                structure_content.split("```")[1].split("```")[0].strip()
            )

        structure = json.loads(structure_content)

        # Step 2: Generate content for all sections
        print("✍️  Generating report content...")

        # Format data for context
        temp_data_str = ", ".join(
            [f"Day {i+1}: {t:.1f}°C" for i, t in enumerate(temp_predictions)]
        )
        et0_data_str = ", ".join(
            [f"Day {i+1}: {e:.2f}mm" for i, e in enumerate(et0_predictions)]
        )

        content_result = self.llm.invoke(
            self.content_prompt.format(
                structure=json.dumps(structure, indent=2),
                temp_analysis=temp_analysis,
                et0_analysis=et0_analysis,
                temp_data=temp_data_str,
                et0_data=et0_data_str,
                forecast_days=forecast_days,
            )
        )

        content_text = content_result.content.strip()
        if "```json" in content_text:
            content_text = content_text.split("```json")[1].split("```")[0].strip()
        elif "```" in content_text:
            content_text = content_text.split("```")[1].split("```")[0].strip()

        content_map = json.loads(content_text)

        # Step 3: Create PDF
        print("📄 Creating PDF report...")
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"preventive_measures_report_{timestamp}.pdf"

        if not filename.endswith(".pdf"):
            filename += ".pdf"

        # Ensure reports directory and write inside it
        os.makedirs("reports", exist_ok=True)
        out_path = os.path.join("reports", os.path.basename(filename))

        pdf_path = self._create_pdf(
            structure, content_map, out_path, temp_predictions, et0_predictions
        )

        # Return URL path to be served by FastAPI static mount
        return f"/reports/{os.path.basename(pdf_path)}"


class WeatherAnalysisOrchestrator:
    """Orchestrates the complete weather analysis workflow with PDF generation."""

    def __init__(self):
        self.temp_analyzer = TemperatureTrendsAnalyzer()
        self.et0_analyzer = ET0TrendsAnalyzer()
        self.report_generator = PreventiveMeasuresReportGenerator()

    def run_full_analysis(
        self,
        predictions: Dict,
        forecast_days: int,
        output_filename: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Run complete analysis workflow with PDF generation.

        Args:
            predictions: Dict with 'temperature' and 'et0' lists
            forecast_days: Number of days forecasted
            output_filename: Optional PDF filename

        Returns:
            Dict with analyses and PDF path
        """
        print("🌡️  Analyzing temperature trends...")
        temp_analysis = self.temp_analyzer.analyze(
            predictions["temperature"], forecast_days
        )

        print("💧 Analyzing ET0 trends...")
        et0_analysis = self.et0_analyzer.analyze(predictions["et0"], forecast_days)

        print("📊 Generating PDF preventive measures report...")
        pdf_path = self.report_generator.generate_report(
            temp_analysis,
            et0_analysis,
            predictions["temperature"],
            predictions["et0"],
            forecast_days,
            output_filename,
        )

        return {
            "temperature_analysis": temp_analysis,
            "et0_analysis": et0_analysis,
            "preventive_measures_report": pdf_path,
        }


# Quick test function
if __name__ == "__main__":
    # Test with dummy predictions
    test_predictions = {
        "temperature": [22.5, 23.1, 24.2, 25.0, 24.8, 23.9, 23.2],
        "et0": [3.2, 3.5, 3.8, 4.1, 4.0, 3.7, 3.4],
    }

    orchestrator = WeatherAnalysisOrchestrator()
    results = orchestrator.run_full_analysis(
        test_predictions,
        forecast_days=7,
        output_filename="weather_preventive_measures.pdf",
    )

    print("\n" + "=" * 60)
    print("TEMPERATURE ANALYSIS")
    print("=" * 60)
    print(results["temperature_analysis"])

    print("\n" + "=" * 60)
    print("ET0 ANALYSIS")
    print("=" * 60)
    print(results["et0_analysis"])

    print("\n" + "=" * 60)
    print("PDF REPORT")
    print("=" * 60)
    print(results["pdf_report"])
