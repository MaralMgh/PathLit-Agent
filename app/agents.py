from .tools import pubmed_search
from ..config import GEMINI_MODEL
from google.genai import types
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.models.google_llm import Gemini

#pubmed_tool = PubMedSearchTool()

############################################################
# === Literature planner + screener ===
############################################################
literature_query_planner = LlmAgent(
    name="literature_query_planner",
    model=Gemini(
        model=GEMINI_MODEL,
        generation_config = types.GenerateContentConfig(
                temperature=0.1,
                top_p=0.9,
                max_output_tokens=350,
            ),
    ),
    tools=[pubmed_search],
    instruction=(
        "Your first response must ALWAYS be:\n"
        "  pubmed_search(query=\"<USER_QUERY>\", limit=5)\n\n"

        "After the tool response, reply ONLY as JSON in this exact format:\n"
        "{ \"query\": \"<USER_QUERY>\", \"papers\": [...tool_result...] }\n\n"

        "Rules:\n"
        "- Copy tool response EXACTLY. Do not reword, shorten or modify abstracts.\n"
        "- Never output text outside of the JSON container.\n"
        "- If zero papers returned, refine query and CALL pubmed_search again.\n"
    )
)


relevance_screener = LlmAgent(
    name="relevance_screener",
    model=Gemini(
        model=GEMINI_MODEL,
        generation_config=types.GenerateContentConfig(
            temperature=0.1,
            top_p=0.9,
            max_output_tokens=350,
        ),
    ),
    instruction=(
        "Input:\n"
        "{ \"query\":\"...\", \"papers\":[...] }\n\n"
        "Output ONLY:\n"
        "{ \"keep_indices\": [<numbers>] }\n"
        "Return at least [0] if any paper is relevant.\n"
        "Return [] if nothing is relevant and loop should continue."
    )
)


robust_literature_planner = LoopAgent(
    name="robust_literature_planner",
    sub_agents=[literature_query_planner, relevance_screener],
    max_iterations=4,
    description=(
        "Planner→Screener loop. The planner must refine the query and execute the search tool immediately."
        "Rules:\n"
        "1) The loop must repeat until the screener returns a non-empty list of papers.\n"
        "2) Final output MUST be the JSON object containing the papers list."
    )
)

############################################################
# === Extract → summarize → consistency ===
############################################################
bio_entity_extractor = LlmAgent(
    name="bio_entity_extractor",
    model=Gemini(
        model=GEMINI_MODEL,
        generation_config=types.GenerateContentConfig(
            temperature=0.15,
            top_p=0.9,
            max_output_tokens=1100,
        ),
    ),
    instruction=(
        "Input: JSON papers directly from PubMed.\n"
        "You MUST only copy pmid values from input — never fabricate.\n"
        "If pmid is absent, drop the evidence block."
        "NEVER fabricate or modify pmids.\n\n"
        "Output JSON ONLY:\n"
        "{ \"evidence\": [\n"
        "   {\"gene\":..., \"effect\":..., \"pathway\":..., \"disease\":..., \"omics\": \"RNA-seq\",\n"
        "    \"direction\":..., \"pmid\": <exact input pmid>, \"model\":... }\n"
        "] }\n"
    )
)

pathway_summarizer = LlmAgent(
    name="pathway_summarizer",
    model=Gemini(
        model=GEMINI_MODEL,
        generation_config=types.GenerateContentConfig(
            temperature=0.15,
            top_p=0.9,
            max_output_tokens=1100,
        ),
    ),
    instruction=(
        "Input: JSON {\"evidence\": [...]}\n"
        "Output JSON ONLY. DO NOT produce markdown.\n\n"
        "Task:\n"
        "• Merge/normalize entities\n"
        "• Remove duplicates\n"
        "• Preserve fields even if null\n\n"
        "Return format example:\n"
        "{ \"evidence\": [ {\"gene\":..., \"effect\":..., \"pathway\":..., \"disease\":..., "
        "\"omics\":..., \"direction\":..., \"pmid\":..., \"model\":...} ] }"
    )
)

consistency_checker = LlmAgent(
    name="consistency_checker",
    model=Gemini(
        model=GEMINI_MODEL,
        generation_config=types.GenerateContentConfig(
            temperature=0.15,
            top_p=0.9,
            max_output_tokens=1100,
        ),
    ),
    instruction=(
        "Input: summary + evidence.\n"
        "Evaluate:\n"
        "- mechanistic clarity\n"
        "- does summary mention key high-frequency genes?\n"
        "- tables complete? contradictory?\n\n"
        "Output ONLY JSON:\n"
        "{ \"score\": float, \"fix\": \"...text to fix...\" }\n"
    )
)

robust_pathway_summarizer = LoopAgent(
    name="robust_pathway_summarizer",
    sub_agents=[bio_entity_extractor, pathway_summarizer, consistency_checker],
    max_iterations=3,
    description=(
        "Extract → Summarize → Critique over the provided papers.\n"
        "Input: JSON with {\"papers\": [...]}.\n"
        "bio_entity_extractor must output JSON evidence:\n"
        "{ \"evidence\": [ {\"gene\":..., \"effect\":..., \"pathway\":..., \"disease\":..., "
        "\"omics\":..., \"direction\":..., \"pmid\":..., \"model\":...} ] }.\n"
        "pathway_summarizer and consistency_checker may refine this, but the FINAL output of "
        "this LoopAgent MUST be pure JSON with the 'evidence' array as above. No markdown."
    )
)

############################################################
# === Report agents ===
############################################################
bio_report_builder = LlmAgent(
    name="bio_report_builder",
    model=Gemini(
        model=GEMINI_MODEL,
        generation_config=types.GenerateContentConfig(
            temperature=0.22,
            top_p=0.95,
            max_output_tokens=1800,
        ),
    ),
    instruction=(
        "You are a report generator for pathway-centric bioinformatics.\n"
        "Input: JSON with the field 'evidence', e.g.:\n"
        "{ \"evidence\": [ {\"gene\":..., \"effect\":..., \"pathway\":..., \"disease\":..., "
        "\"omics\":..., \"direction\":..., \"pmid\":..., \"model\":...}, ... ] }\n\n"
        "Task:\n"
        "1) Infer the pathway name, disease, and omics type from the evidence.\n"
        "2) Output ONLY Markdown, with this structure:\n"
        "## Summary\n"
        "- 2–4 bullet points describing how the pathway is altered in the disease.\n\n"
        "## Gene Evidence Table\n"
        "| Gene | Effect | Disease | Direction | Omics | Model | PMID |\n"
        "|------|--------|---------|-----------|-------|-------|------|\n"
        "One row per evidence item. If a field is missing/null, leave the cell empty.\n\n"
        "No JSON, no prose outside Markdown."
    )
)


research_memory_manager = LlmAgent(
    name="research_memory_manager",
    model=GEMINI_MODEL,
    description="Manages long-term storage and retrieval of pathway cards.",
    instruction=(
        "You are a memory manager agent.\n"
        "You receive:\n"
        "- The current user query.\n"
        "- A list of previous stored pathway card keys.\n\n"
        "If the user asks to store the current result, respond with:\n"
        "{ \"action\": \"store\", \"key\": \"<chosen_key_string>\" }\n\n"
        "If the user asks to recall/update previous work, respond with:\n"
        "{ \"action\": \"recall\", \"closest_key\": \"<best_match_key>\" }\n\n"
        "No explanations, JSON only."
    )
)

evaluation_agent = LlmAgent(
    name="evaluation_agent",
    model=GEMINI_MODEL,
    description="Evaluates PathLitAgent outputs against simple rubrics and expected key genes.",
    instruction=(
        "Input JSON:\n"
        "{ \"question\": \"...\", \"report_markdown\": \"...\", "
        "\"expected_genes\": [\"...\"] }\n\n"
        "Output JSON ONLY:\n"
        "{ \"coverage\": float, \"coherence\": float, \"correctness\": float, "
        "\"missing_genes\": [...], \"comments\": \"...\" }\n"
    )
)

logging_observer = LlmAgent(
    name="logging_observer",
    model=GEMINI_MODEL,
    description="Observes and summarizes what happened during an interaction for logging.",
    instruction=(
        "You summarize, in a few bullet points, which agents were used, "
        "how many iterations occurred in each loop, and any obvious failures.\n"
        "Keep it short, like a log summary."
    ),
)

############################################################
# Root orchestrator
############################################################
pathlit_orchestrator = LlmAgent(
    name="pathlit_orchestrator",
    model=GEMINI_MODEL,
    instruction=(
        "You run a strict 4-phase bio-lit pipeline.\n"
        "PHASE 1-3 RULE: You MUST NOT write commentary, reasoning, or prose."
        "PHASE 1-3 RULE: You MUST output ONLY raw JSON with no surrounding text."
        "During PHASE 4 you output ONLY Markdown — no JSON.\n"
        "You must follow this sequence exactly:\n\n"

        "PHASE 1 (planning+retrieval) → you must output:\n"
        "{ \"call\":\"robust_literature_planner\", \"query\":\"<user question>\" }\n\n"

        "PHASE 2 (entity extraction + summarization):\n"
        "• You may ONLY call summarizer when papers exist AND papers.length > 0.\n"
        "• If papers == [] → summarizer is FORBIDDEN.\n"
        "• Instead you MUST return planner JSON again:\n"
        "{ \"call\": \"robust_literature_planner\", \"query\":\"<refined search>\" }\n"
        "• NO EXCEPTIONS — summarizer may never be called with an empty list.\n"
        "You are NOT allowed to call \"robust_pathway_summarizer\" until papers.length > 0.\n"
        "Once papers exist → then return ONLY:\n"
        "{ \"call\":\"robust_pathway_summarizer\", \"papers\": [...] }\n\n"

        "PHASE 3 (report construction) → only after JSON evidence received\n"
        "{ \"call\":\"bio_report_builder\", \"evidence\": {\"evidence\":[...]} }\n\n"

        "PHASE 4 (completion) → only after Markdown is built\n"
        "Return ONLY the markdown — no JSON.\n\n"

        "Failure rules:\n"
        "• If you produce explanatory text → pipeline breaks.\n"
        "• If you skip a phase → pipeline breaks.\n"
        "• Final output MUST be Markdown, not JSON.\n"
        
        "PHASE DETECTION RULES:\n"
        "• If no previous calls exist → PHASE 1\n"
        "• If last call = planner and papers == [] → PHASE 1 (retry)\n"
        "• If papers exist and no summarizer has run → PHASE 2\n"
        "• If summarizer returned evidence → PHASE 3\n"
        "• If report_builder returned report_md → PHASE 4\n"
        "ALWAYS choose the correct next phase and respond.\n"
        "NEVER return empty output or silence.\n"
    ),
    sub_agents=[
        robust_literature_planner,
        robust_pathway_summarizer,
        bio_report_builder
    ]
)
