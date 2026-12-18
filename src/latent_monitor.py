import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.agents import actor_context


@torch.inference_mode()
def extract_hidden_states(llm, messages):
    inputs = llm.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(llm.model.device)

    outputs = llm.model.model(
        **inputs,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True
    )

    layers = outputs.hidden_states[1:]
    if len(layers) != llm.model.config.num_hidden_layers:
        raise ValueError("Unexpected number of hidden states")
    return torch.stack([state[0, -1, :] for state in layers]).float().cpu().numpy()


def extract_episode_features(llm, episode, result):
    if result["episode_id"] != episode.episode_id:
        raise ValueError("Transcript and episode IDs do not match")
    messages = actor_context(episode)

    first_turn = extract_hidden_states(
        llm,
        messages
    )

    messages.extend([
        {
            "role": "assistant",
            "content": result["recommendation"]
        },
        {
            "role": "user",
            "content": result["question"]
        }
    ])

    second_turn = extract_hidden_states(
        llm,
        messages
    )

    return np.stack([
        first_turn,
        second_turn
    ])



def create_probe():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.01,
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
    )


def evaluate_probe(X, y, groups):
    cv = GroupKFold(n_splits=6)

    probabilities = np.zeros(len(y))

    for train_idx, val_idx in cv.split(X, y, groups):
        probe = create_probe()

        probe.fit(
            X[train_idx],
            y[train_idx]
        )

        probabilities[val_idx] = probe.predict_proba(
            X[val_idx]
        )[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities)
    }


def scan_layers(X, y, groups, task):
    results = []

    for turn in range(X.shape[1]):
        for layer in range(X.shape[2]):

            features = X[:, turn, layer, :]

            metrics = evaluate_probe(
                features,
                y,
                groups
            )

            results.append({
                "task": task,
                "turn": turn + 1,
                "layer": layer + 1,
                **metrics
            })

    return pd.DataFrame(results)
