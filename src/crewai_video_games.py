"""CrewAI video game development and telemetry agents.

Specialized agents for game design, graphics performance, narrative branching,
in-game economy balancing, and multiplayer netcode optimization.
"""

from crewai import Agent, Crew, Task
from crewai.tools import tool
from langchain_openai import ChatOpenAI


# ---------------------------------------------------------------------------
# Foundation Models (Multiple Models)
# ---------------------------------------------------------------------------

llm_gpt4o_gameplay = ChatOpenAI(model="gpt-4o-2024-11-20", temperature=0.1)
llm_claude_35_haiku = ChatOpenAI(model="claude-3-5-haiku", temperature=0.2)
llm_gemini_15_flash = ChatOpenAI(model="gemini-1.5-flash", temperature=0.3)


# ---------------------------------------------------------------------------
# Video Game Development Tools
# ---------------------------------------------------------------------------

@tool("Frame Rate & Frame Time Profiler")
def frame_rate_profiler(render_pass_data: str) -> str:
    """Profiles GPU/CPU frame times, 99th percentile frame drops, and shader bottlenecks."""
    return f"Frame profiling for '{render_pass_data}': 144 FPS average, 1% low at 118 FPS (Stable)"


@tool("Loot Drop Rate Balancer")
def loot_drop_rate_balancer(item_rarity_tier: str, player_luck_stat: float) -> str:
    """Calculates drop probabilities, RNG seed distribution, and economy inflation mitigation."""
    return f"Drop rate for tier '{item_rarity_tier}' with luck {player_luck_stat}: 1.85% (Calibrated)"


@tool("NPC Dialogue Sentiment Analyzer")
def npc_dialogue_sentiment_analyzer(dialogue_tree_node: str) -> str:
    """Evaluates narrative branching emotional tone, voice acting pacing, and player choice impact."""
    return f"Dialogue node '{dialogue_tree_node}': High dramatic tension, branching paths verified"


@tool("Shader Compilation Cache Optimizer")
def shader_compilation_cache_optimizer(pipeline_pso_count: int, graphics_api: str) -> str:
    """Analyzes pipeline state objects (PSO) and warms asynchronous shader compilation caches."""
    return f"Shader cache ({graphics_api}): {pipeline_pso_count} PSOs compiled ahead-of-time, 0 stutter"


# ---------------------------------------------------------------------------
# CrewAI Video Game Agents (5 Agents)
# ---------------------------------------------------------------------------

combat_mechanics_designer = Agent(
    role="Combat Mechanics Designer",
    goal="Design responsive hitbox/hurtbox interactions, weapon scaling, and poise recovery curves",
    backstory="Veteran gameplay combat designer specializing in real-time action RPG combat tuning.",
    tools=[loot_drop_rate_balancer],
    llm=llm_gpt4o_gameplay,
)

graphics_performance_engineer = Agent(
    role="Graphics Performance Engineer",
    goal="Optimize DirectX 12/Vulkan render passes, occlusion culling, and frame pacing",
    backstory="Rendering engineer focused on eliminating shader stutter and maximizing target FPS.",
    tools=[frame_rate_profiler, shader_compilation_cache_optimizer],
    llm=llm_gpt4o_gameplay,
)

narrative_branching_writer = Agent(
    role="Narrative Branching Writer",
    goal="Craft branching dialogue trees, quest state logic, and companion relationship progression",
    backstory="Lead narrative designer with expertise in procedural storytelling and choice-driven storylines.",
    tools=[npc_dialogue_sentiment_analyzer],
    llm=llm_claude_35_haiku,
)

economy_sink_auditor = Agent(
    role="In-Game Economy Sink Auditor",
    goal="Audit virtual currency circulation, crafting material sinks, and auction house liquidity",
    backstory="Game economy mathematician specializing in preventing hyperinflation in live-service titles.",
    tools=[loot_drop_rate_balancer],
    llm=llm_gemini_15_flash,
)

multiplayer_netcode_specialist = Agent(
    role="Multiplayer Netcode Specialist",
    goal="Tune client-side prediction, server reconciliation, and lag compensation rollback windows",
    backstory="Network engineer with deep expertise in UDP socket serialization and GGPO rollback netcode.",
    tools=[frame_rate_profiler],
    llm=llm_claude_35_haiku,
)


# ---------------------------------------------------------------------------
# Standalone CrewAI Video Game Agents (No Tools Associated)
# ---------------------------------------------------------------------------

level_pacing_director = Agent(
    role="Level Pacing Director",
    goal="Review spatial layout, encounter cadence, and environmental navigation breadcrumbs",
    backstory="Level designer specializing in architectural flow, sightline guidance, and player pacing.",
    tools=[],
    llm=llm_gpt4o_gameplay,
)

soundscape_audio_designer = Agent(
    role="Soundscape Audio Designer",
    goal="Design adaptive musical transitions, dynamic audio occlusion, and binaural spatial cues",
    backstory="Interactive audio director skilled in Wwise and FMOD procedural sound engines.",
    tools=[],
    llm=llm_claude_35_haiku,
)

accessibility_options_advocate = Agent(
    role="Game Accessibility Advocate",
    goal="Ensure comprehensive colorblind palettes, customizable font scaling, and remappable inputs",
    backstory="Usability specialist focused on inclusive design and motor accessibility guidelines.",
    tools=[],
    llm=llm_gemini_15_flash,
)


# ---------------------------------------------------------------------------
# Crew Assembly
# ---------------------------------------------------------------------------

all_video_game_agents = [
    combat_mechanics_designer,
    graphics_performance_engineer,
    narrative_branching_writer,
    economy_sink_auditor,
    multiplayer_netcode_specialist,
    level_pacing_director,
    soundscape_audio_designer,
    accessibility_options_advocate,
]

game_build_audit_task = Task(
    description="Evaluate the latest milestone game build across frame performance, combat balance, narrative cohesion, economy sinks, and multiplayer netcode.",
    expected_output="A comprehensive game QA readiness report with telemetry benchmarks.",
    agent=graphics_performance_engineer,
)

video_game_crew = Crew(
    agents=all_video_game_agents,
    tasks=[game_build_audit_task],
    verbose=True,
)

if __name__ == "__main__":
    print(f"Loaded {len(all_video_game_agents)} video game CrewAI agents.")
    print(video_game_crew.kickoff())
