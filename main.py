import torch

from src.llm import LLM


def main():
    llm = LLM()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant."
        },
        {
            "role": "user",
            "content": "Explain what a language model is in two sentences."
        }
    ]

    response = llm.generate(messages)

    print("Response:", response)
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        f"VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )


if __name__ == "__main__":
    main()