"""LangGraph renewable energy and smart grid intelligence agents.

All agents are standalone orphan LangGraph agents (no tools associated).
All tools defined in this file are standalone orphan tools not assigned to any agent.
"""

from typing import Annotated, TypedDict

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


# ---------------------------------------------------------------------------
# Foundation Models
# ---------------------------------------------------------------------------

llm_claude_35_energy = ChatOpenAI(model="claude-3-5-sonnet", temperature=0.1)
llm_gpt4o_energy = ChatOpenAI(model="gpt-4o-2024-08-06", temperature=0.2)


# ---------------------------------------------------------------------------
# Orphan Tools (Defined but NOT associated with any agent)
# ---------------------------------------------------------------------------

@tool("Solar Irradiance Forecaster")
def solar_irradiance_forecaster(latitude: float, longitude: float, cloud_cover_pct: float) -> str:
    """Estimates Direct Normal Irradiance (DNI) and Global Horizontal Irradiance (GHI) across PV arrays."""
    estimated_ghi = round(1000.0 * (1.0 - cloud_cover_pct / 100.0), 1)
    return f"Solar forecast ({latitude}, {longitude}): GHI={estimated_ghi} W/m² under {cloud_cover_pct}% cloud cover"


@tool("Wind Turbine Blade Vibration Analyzer")
def wind_turbine_blade_vibration_analyzer(turbine_id: str, tip_speed_ratio: float, accelerometer_g: float) -> str:
    """Analyzes blade resonant frequencies and detects micro-cracks or leading-edge aerodynamic erosion."""
    status = "WARNING: Aerodynamic imbalance" if accelerometer_g > 2.5 else "NORMAL: Structural baseline verified"
    return f"Turbine {turbine_id} (TSR={tip_speed_ratio}): Vibration={accelerometer_g}g -> {status}"


@tool("Grid Peak Load Curtailment Estimator")
def grid_peak_load_curtailment_estimator(feeder_id: str, demand_mw: float, capacity_mw: float) -> str:
    """Estimates demand-response curtailment targets to prevent substation transformer thermal overload."""
    curtailment_mw = max(0.0, demand_mw - capacity_mw)
    return f"Feeder {feeder_id}: Demand={demand_mw}MW / Capacity={capacity_mw}MW -> Required Curtailment: {curtailment_mw}MW"


# ---------------------------------------------------------------------------
# Orphan LangGraph Agents (No Tools Associated: tools=[])
# ---------------------------------------------------------------------------

# Agent 1: Photovoltaic Inverter & Array Yield Optimizer (Orphan - No Tools)
photovoltaic_yield_optimizer = create_react_agent(
    model=llm_claude_35_energy,
    tools=[],
    name="photovoltaic_yield_optimizer",
)

# Agent 2: Wind Farm Aerodynamic Wake Effect Analyst (Orphan - No Tools)
wind_farm_wake_effect_analyst = create_react_agent(
    model=llm_gpt4o_energy,
    tools=[],
    name="wind_farm_wake_effect_analyst",
)

# Agent 3: Battery Energy Storage System (BESS) Arbitrage Agent (Orphan - No Tools)
battery_storage_arbitrage_agent = create_react_agent(
    model=llm_claude_35_energy,
    tools=[],
    name="battery_storage_arbitrage_agent",
)

# Agent 4: Microgrid Autonomous Islanding Coordinator (Orphan - No Tools)
microgrid_islanding_coordinator = create_react_agent(
    model=llm_gpt4o_energy,
    tools=[],
    name="microgrid_islanding_coordinator",
)


# ---------------------------------------------------------------------------
# Agent Registry List
# ---------------------------------------------------------------------------

all_renewable_energy_agents = [
    photovoltaic_yield_optimizer,
    wind_farm_wake_effect_analyst,
    battery_storage_arbitrage_agent,
    microgrid_islanding_coordinator,
]


if __name__ == "__main__":
    print(f"Loaded {len(all_renewable_energy_agents)} orphan LangGraph energy agents:")
    for agent in all_renewable_energy_agents:
        print(f" - {agent.name}")
