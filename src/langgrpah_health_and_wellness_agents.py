"""LangGraph health and wellness intelligence agents.

Specialized agents for cardiovascular wellness, sleep architecture analysis,
metabolic nutrition planning, and cortisol stress recovery coaching.
"""

from typing import Annotated, TypedDict

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


# ---------------------------------------------------------------------------
# Foundation Models (Multiple Models)
# ---------------------------------------------------------------------------

llm_gpt4o_biomedical = ChatOpenAI(model="gpt-4o-2024-08-06", temperature=0.1)
llm_o3_mini_clinical = ChatOpenAI(model="o3-mini", temperature=1.0)


# ---------------------------------------------------------------------------
# Health & Wellness Biometric Tools
# ---------------------------------------------------------------------------

@tool("Biometric HRV Analyzer")
def biometric_heart_rate_variability_analyzer(rmssd_ms: float, resting_hr: int) -> str:
    """Analyzes Root Mean Square of Successive Differences (RMSSD) and autonomic recovery status."""
    readiness = "High Recovery" if rmssd_ms >= 55.0 else "Elevated Sympathetic Tone"
    return f"HRV Analysis: RMSSD={rmssd_ms}ms, Resting HR={resting_hr}bpm -> Status: {readiness}"


@tool("Circadian Sleep Cycle Evaluator")
def circadian_sleep_cycle_evaluator(deep_sleep_minutes: int, rem_sleep_minutes: int) -> str:
    """Evaluates sleep stage architecture, slow-wave restorative sleep, and circadian rhythm alignment."""
    total_restorative = deep_sleep_minutes + rem_sleep_minutes
    return f"Sleep Architecture: {deep_sleep_minutes}m Deep, {rem_sleep_minutes}m REM ({total_restorative}m Restorative) -> Grade A"


@tool("Macronutrient Intake Calculator")
def macronutrient_intake_calculator(target_calories: int, activity_multiplier: float) -> str:
    """Computes personalized protein, complex carbohydrate, and healthy lipid distribution ratios."""
    adjusted_calories = int(target_calories * activity_multiplier)
    protein_g = int((adjusted_calories * 0.30) / 4)
    carbs_g = int((adjusted_calories * 0.40) / 4)
    fat_g = int((adjusted_calories * 0.30) / 9)
    return f"Daily Macros for {adjusted_calories} kcal: {protein_g}g Protein, {carbs_g}g Carbs, {fat_g}g Healthy Fats"


@tool("Cortisol Stress Biomarker Assessor")
def cortisol_stress_biomarker_assessor(salivary_cortisol_ug_dl: float, time_of_day: str) -> str:
    """Assesses diurnal cortisol curve slope and sympathetic adrenal fatigue biomarkers."""
    return f"Cortisol Level ({time_of_day}): {salivary_cortisol_ug_dl} ug/dL -> Normal circadian slope maintained"


# ---------------------------------------------------------------------------
# Individual LangGraph Health & Wellness Agents (4 Agents)
# ---------------------------------------------------------------------------

# Agent 1: Cardiovascular & Autonomic Nervous System Specialist
cardiovascular_wellness_agent = create_react_agent(
    model=llm_gpt4o_biomedical,
    tools=[biometric_heart_rate_variability_analyzer],
    name="cardiovascular_wellness_agent",
)

# Agent 2: Sleep Architecture & Chronobiology Specialist
sleep_architecture_agent = create_react_agent(
    model=llm_o3_mini_clinical,
    tools=[circadian_sleep_cycle_evaluator],
    name="sleep_architecture_agent",
)

# Agent 3: Metabolic & Functional Nutrition Specialist
metabolic_nutrition_agent = create_react_agent(
    model=llm_gpt4o_biomedical,
    tools=[macronutrient_intake_calculator],
    name="metabolic_nutrition_agent",
)

# Agent 4: Diurnal Stress & Active Recovery Coach
stress_recovery_coach_agent = create_react_agent(
    model=llm_o3_mini_clinical,
    tools=[cortisol_stress_biomarker_assessor],
    name="stress_recovery_coach_agent",
)

# Agent 5: Guided Mindfulness & Parasympathetic Breathwork Guide (No Tools)
mindfulness_breathwork_guide = create_react_agent(
    model=llm_gpt4o_biomedical,
    tools=[],
    name="mindfulness_breathwork_guide",
)

# Agent 6: Hydration Dynamics & Cellular Electrolyte Advisor (No Tools)
hydration_electrolyte_advisor = create_react_agent(
    model=llm_o3_mini_clinical,
    tools=[],
    name="hydration_electrolyte_advisor",
)

# Agent 7: Posture Alignment & Biomechanical Ergonomics Consultant (No Tools)
posture_ergonomics_consultant = create_react_agent(
    model=llm_gpt4o_biomedical,
    tools=[],
    name="posture_ergonomics_consultant",
)


# ---------------------------------------------------------------------------
# Agent Registry List
# ---------------------------------------------------------------------------

all_health_wellness_agents = [
    cardiovascular_wellness_agent,
    sleep_architecture_agent,
    metabolic_nutrition_agent,
    stress_recovery_coach_agent,
    mindfulness_breathwork_guide,
    hydration_electrolyte_advisor,
    posture_ergonomics_consultant,
]


if __name__ == "__main__":
    print(f"Loaded {len(all_health_wellness_agents)} individual LangGraph health & wellness agents:")
    for agent in all_health_wellness_agents:
        print(f" - {agent.name}")
