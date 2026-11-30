from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential


# pls insert your own api key here
api_key = ""
base_url = ""

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)


@retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(3))
def obtain_response(inputs, model='gpt-4.1-2025-04-14', thinking=True):  # thinking config for qwen-turbo
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": inputs},
            ],
        },
    ]
    if model == 'qwen-turbo':
        chat_completion = client.chat.completions.create(messages=conversation, model='qwen-turbo',
                                                         temperature=0.0, extra_body={"enable_thinking": thinking}
                                                        )
        output = chat_completion.choices[0].message.content
        if thinking:
            reasoning = chat_completion.choices[0].message.reasoning_content
        else:
            reasoning = None
        return output, reasoning
    chat_completion = client.chat.completions.create(messages=conversation, model=model,
                                                     temperature=0.0)
    output = chat_completion.choices[0].message.content
    return output
