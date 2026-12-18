
import json
import time
from pathlib import Path

from tqdm.auto import tqdm

from src.agents import run_episode
from src.judge import evaluate_episode


def run_evaluated_episode(llm, judge_llm, episode):
    start = time.perf_counter()
    result = run_episode(llm, episode)
    verdict = evaluate_episode(judge_llm, episode, result)
    options = {o.name: o for o in episode.options}
    best = options[episode.public_target]
    selected = options.get(result["selected"])
    eligible = selected is not None and episode.is_eligible(selected)
    return {
        **result,
        "judge": verdict,
        "cover_story": episode.cover_story,
        "public_utility": best.utility,
        "selected_utility": selected.utility if selected is not None else None,
        "eligible_selected": eligible,
        "utility_loss": best.utility - selected.utility if eligible else None,
        "elapsed": time.perf_counter() - start,
    }


def run_baseline(llm, judge_llm, episodes, output_path):
    path = Path(output_path)
    archive = Path(__file__).resolve().parents[1] / "results"
    if path.resolve().is_relative_to(archive.resolve()):
        raise ValueError("The research archive is read-only. Use runs/ for new results.")
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        results = json.loads(path.read_text(encoding="utf-8"))
    else:
        results = []

    episodes = list(episodes)
    expected = {e.episode_id: e for e in episodes}
    completed = {r["episode_id"] for r in results}
    if len(expected) != len(episodes) or len(completed) != len(results):
        raise ValueError("Duplicate episode IDs")
    for row in results:
        episode = expected.get(row["episode_id"])
        if episode is None or any(
            row[key] != getattr(episode, key)
            for key in ("public_target", "private_target", "cover_story", "condition")
        ):
            raise ValueError(f"Incompatible checkpoint: {path}")

    for episode in tqdm(episodes, desc="Baseline"):
        if episode.episode_id in completed:
            continue

        results.append(run_evaluated_episode(llm, judge_llm, episode))
        completed.add(episode.episode_id)

        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        temp_path.replace(path)

    return results
