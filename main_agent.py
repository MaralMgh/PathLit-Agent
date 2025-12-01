from .config import APP_NAME, SESSION_ID, USER_ID
import json
from typing import List
import re

from google.genai import types
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai.errors import ClientError

from .app.memory import init_db, recall_semantic, load_summary, store_memory

from .app.agents import (
    pathlit_orchestrator,
    robust_literature_planner,
    robust_pathway_summarizer,
    bio_report_builder,
    evaluation_agent,
)

def extract_json(text: str):
    block = re.search(r"\{[\s\S]*\}", text)
    if not block:
        return None

    js = block.group(0)

    # STEP 1 — Fix unescaped inner quotes inside strings
    # Convert sequences like title: "Retraction of "Potential..." to correct JSON
    js = re.sub(r'":\s*"([^"]*?)"([^"]*?)"', r'": "\1\\\"\2"', js)

    # STEP 2 — preserve escapes properly
    js = js.replace("\\n", "\\\\n")
    js = js.replace("\\t", "\\\\t")

    try:
        return json.loads(js)
    except json.JSONDecodeError:
        # FINAL fallback as a tolerant loader
        try:
            import json5     # pip install json5
            return json5.loads(js)
        except:
            print("\n❌ JSON still invalid. Raw sample:\n", js[:1200])
            return None

async def safe_call(call):
    try:
        return await call
    except ClientError as e:
        if "RESOURCE_EXHAUSTED" in str(e):
            return "⚠ Model quota exceeded — try again later."
        raise e


def build_refined_query(original_query: str, missing_genes: List[str]) -> str:
    """
    Build a refined PubMed-style query that emphasizes missing pathway genes.
    Example:
      original: "Role of PI3K-Akt in breast cancer from RNA-seq PubMed literature"
      missing_genes: ["PIK3CA", "AKT1", "PTEN"]
    → "Role of PI3K-Akt in breast cancer from RNA-seq PubMed literature AND (PIK3CA OR AKT1 OR PTEN)"
    """
    if not missing_genes:
        return original_query

    genes_clause = " OR ".join(missing_genes)
    genes_clause = f"({genes_clause})"

    if "AND (" in original_query:
        return original_query + " " + genes_clause

    return f"{original_query} AND {genes_clause}"


async def run_pathlit_query(query: str) -> str:
    print("\n========================")
    print("🚀 PathLit Full Pipeline")
    print("========================\n")

    # -------------------------------------------------------
    # Load memory before similarity check
    # -------------------------------------------------------
    init_db()

    matches = recall_semantic(query, k=1)
    best_key = matches[0][0] if matches else None
    score = matches[0][1] if matches else 0

    print(f"Semantic recall → {best_key}  | score={score:.3f}")

    # ======================================================
    #   CASE A — HIGH SIMILARITY TO PI3K/AKT BREAST CANCER
    #   (only case where refinement/hard-coded genes apply)
    # ======================================================
    if best_key and "pi3k/akt" in best_key.lower() and "breast" in best_key.lower() and score > 0.92:

        prev = load_summary(best_key)
        print("\n🔁 MEMORY FOUND — Evaluating Cached Output\n")
        print(f"📄 Papers synced: {len(prev['papers']) if prev['papers'] else 0}\n")
        print(prev["report_md"])

        # Hard-coded pathway genes — only applies to this condition
        expected_pathway_genes = [
            "PIK3CA", "AKT1", "AKT2", "PIK3CB", "PTEN", "mTOR", "RICTOR"
        ]

        eval_payload = {
            "question": query,
            "report_markdown": prev["report_md"],
            "expected_genes": expected_pathway_genes,
        }

        eval_session = InMemorySessionService()
        await eval_session.create_session(
            app_name=APP_NAME,
            user_id="EVAL_USER",
            session_id="EVAL_MEMORY",
        )

        eval_runner = Runner(
            agent=evaluation_agent,
            app_name=APP_NAME,
            session_service=eval_session,
        )

        stream_eval = eval_runner.run_async(
            user_id="EVAL_USER",
            session_id="EVAL_MEMORY",
            new_message=types.Content(parts=[types.Part(text=json.dumps(eval_payload))]),
        )

        evaluation_output = None
        print("\n===== Evaluation on Memory Result =====")

        async for e in stream_eval:
            try:
                clean_eval = (
                    e.content.parts[0].text.replace("```json", "").replace("```", "").strip()
                )
                evaluation_output = json.loads(clean_eval)
                break

            except json.JSONDecodeError:
                print("\n⚠ Non-JSON evaluator output → skipping refinement.")
                print("Raw:", e.content.parts[0].text)
                return prev["report_md"]

            except Exception as err:
                print("\n⚠ Evaluation failed:", err)
                return prev["report_md"]

        # Display evaluation scores
        print("Coverage:", evaluation_output["coverage"])
        print("Coherence:", evaluation_output["coherence"])
        print("Correctness:", evaluation_output["correctness"])
        print("Missing Genes:", evaluation_output["missing_genes"])
        print("Comments:", evaluation_output["comments"])

        # Refinement only for this exact case
        if evaluation_output["coverage"] < 0.6 and evaluation_output["missing_genes"]:
            refined_query = build_refined_query(query, evaluation_output["missing_genes"])
            print("\n⚠ Coverage low → Running refinement\n")
            print("🔄 Refinement Query:", refined_query)
            improved_markdown = await run_pathlit_query(refined_query)
            return improved_markdown

        # Upgrade memory coverage if better
        try:
            old_score = prev["coverage"] if prev["coverage"] else 0
            if evaluation_output["coverage"] > old_score:
                print("\n📌 Memory upgraded with improved coverage\n")
                store_memory(
                    query=best_key,
                    markdown=prev["report_md"],
                    papers=prev["papers"],
                    genes=prev["genes"],
                    coverage=evaluation_output["coverage"],
                )
            else:
                print("\n📌 Existing memory retained (quality sufficient)\n")
        except Exception as err:
            print("⚠ Memory update failed:", err)

        return prev["report_md"]


    # ======================================================
    #   CASE B — OTHER QUERIES (non-PI3K/AKT breast cancer)
    #   → Memory recall ONLY, no refinement
    # ======================================================
    elif best_key and score > 0.92:
        print("\n🔁 MEMORY FOUND — returning cached result (no refinement)\n")
        prev = load_summary(best_key)
        return prev["report_md"]

    else:
        print("➡ No usable memory — running full pipeline\n")
        # Full ADK search/summarization pipeline executes here
    # -------------------------------------------------------
    # FULL PIPELINE (FIRST RUN) — continuous ADK execution
    # -------------------------------------------------------
    session = InMemorySessionService()
    await session.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )

    root = Runner(
        agent=pathlit_orchestrator,
        app_name=APP_NAME,
        session_service=session,
    )

    step_1 = root.run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=types.Content(parts=[types.Part(text=query)]),
    )

    # ---------------------- Phase 1: orchestrator -------------------------
    async for ev1 in step_1:
        if not ev1.is_final_response():
            continue

        raw = ev1.content.parts[0].text.strip()
        print("\n=== RAW ORCHESTRATOR OUTPUT ===\n", raw, "\n")

        msg = json.loads(
            raw.replace("```json", "").replace("```", "").strip()
        )
        assert msg["call"] == "robust_literature_planner"

        print("📌 Running planner loop…")
        p1 = Runner(
            agent=robust_literature_planner,
            app_name=APP_NAME,
            session_service=session
        ).run_async(
            user_id=USER_ID,
            session_id=SESSION_ID,
            new_message=types.Content(
                parts=[types.Part(text=query)]
            ),
        )

        papers = None
        async for out1 in p1:
            print("\n=== RAW EMIT ===", out1)

            # --- 1) Log tool calls (do NOT try to json.loads yet) ---
            for part in out1.content.parts:
                if getattr(part, "function_call", None) is not None:
                    fc = part.function_call
                    print(f"\n🔧 TOOL CALL → {fc.name}({fc.args})")
            # ADK will now run pubmed_search and then send another event

            # --- 2) Only parse final responses with text ---
            if not out1.is_final_response():
                continue

            # Collect final text parts safely
            text_parts = [p.text for p in out1.content.parts if getattr(p, "text", None)]
            if not text_parts:
                continue

            raw = " ".join(text_parts).strip()

            data = extract_json(raw)
            if data is None:
                print("⚠ JSON parse failed. Raw text sample:", raw[:200])
                continue

            print("\n=== PHASE-1 OUTPUT (clean JSON) ===\n", json.dumps(data, indent=2))

            # Stop only when actual PAPER LIST arrives
            if "papers" in data:
                papers = data["papers"]
                break
            else:
                continue  # <- critical fix

        if not papers:
            print("❗ Phase-1 failed (no papers).")
            return "No relevant papers found."

        # break outer loop when phase-1 done
        break

    # ---------------------- Phase 2: summarizer loop -------------------------
    print("\n📌 Phase-2 entity extraction…")
    p2 = Runner(
        agent=robust_pathway_summarizer,
        app_name=APP_NAME,
        session_service=session,
    ).run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=types.Content(
            parts=[types.Part(text=json.dumps({"papers": papers}))]
        ),
    )

    async for ev2 in p2:
        if ev2.is_final_response():
            evidence = json.loads(
                ev2.content.parts[0]
                .text.replace("```json", "")
                .replace("```", "")
                .strip()
            )
            break

    # ---------------------- Phase 3: report builder -------------------------
    print("📌 Building Markdown report…")
    p3 = Runner(
        agent=bio_report_builder,
        app_name=APP_NAME,
        session_service=session,
    ).run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=types.Content(
            parts=[types.Part(text=json.dumps(evidence))]
        ),
    )

    async for ev3 in p3:
        if ev3.is_final_response():
            markdown = ev3.content.parts[0].text
            break

    # ===================== Phase 3.5 — Evaluation =====================
    # case A — we ran evaluation (breast cancer)
    q = query.lower()
    evaluation_output = None

    if ("pi3k" in q and "akt" in q) and "breast" in q:
        expected_pathway_genes = [
            "PIK3CA", "AKT1", "AKT2", "PIK3CB", "PTEN", "mTOR", "RICTOR"
        ]

        eval_payload = {
            "question": query,
            "report_markdown": markdown,
            "expected_genes": expected_pathway_genes,
        }
        print("\n📌 Running Evaluation…")

        eval_session = InMemorySessionService()
        await eval_session.create_session(
            app_name=APP_NAME,
            user_id="EVAL_USER",
            session_id="EVAL_FRESH",
        )

        streamE = Runner(
            agent=evaluation_agent,
            app_name=APP_NAME,
            session_service=eval_session,
        ).run_async(
            user_id="EVAL_USER",
            session_id="EVAL_FRESH",
            new_message=types.Content(
                parts=[types.Part(text=json.dumps(eval_payload))]
            ),
        )

        try:
            async for e in streamE:
                if not e.is_final_response():
                    continue

                clean_eval = (
                    e.content.parts[0]
                    .text.replace("```json", "")
                    .replace("```", "")
                    .strip()
                )
                evaluation_output = json.loads(clean_eval)
                break

            print("\n===== Evaluation Summary =====")
            print("Coverage:", evaluation_output["coverage"])
            print("Coherence:", evaluation_output["coherence"])
            print("Correctness:", evaluation_output["correctness"])
            print("Missing Genes:", evaluation_output["missing_genes"])
            print("Comments:", evaluation_output["comments"])

            if evaluation_output["coverage"] < 0.6 and evaluation_output["missing_genes"]:
                refined_query = build_refined_query(
                    query, evaluation_output["missing_genes"]
                )
                print("\n⚠ Coverage low — auto-expanding query...\n")
                print("🔄 Running refinement:", refined_query)

                improved_markdown = await run_pathlit_query(refined_query)
                return improved_markdown

        except Exception as err:
            print("\n⚠ Evaluation failed or non-JSON:")
            print(err)

    # ---------------------- Phase 4: store + return -------------------------
    coverage_score = evaluation_output["coverage"] if evaluation_output else 0.0
    evidence_genes = list(evidence["genes"].keys()) if "genes" in evidence else []

    store_memory(
        query=query,
        markdown=markdown,
        papers=papers,
        genes=evidence_genes,
        coverage=coverage_score
    )

    print("\n=======================")
    print(" FINAL MARKDOWN REPORT ")
    print("=======================\n")
    print(markdown)
    return markdown


from .app.agents import pathlit_orchestrator

agent = pathlit_orchestrator
