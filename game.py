import random


def extract_concepts(client, text):

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": f"""
Extract 10 important concepts from this document.

For each concept return:

Concept | Short Hint

Example:

Neural Network | Inspired by the human brain
Machine Learning | Learns patterns from data

Return ONLY the list.

{text[:8000]}
"""
            }
        ]
    )

    lines = response.choices[0].message.content.split("\n")

    concepts = []

    for line in lines:

        if "|" in line:

            concept, hint = line.split("|", 1)

            concepts.append({
                "concept": concept.strip(),
                "hint": hint.strip()
            })

    return concepts


def select_random_concept(concepts):
    return random.choice(concepts)


def check_guess(guess, answer):
    return guess.strip().lower() == answer.strip().lower()

def generate_hint(client, concept):

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": f"""
Give a short educational hint for the concept:

{concept}

Do NOT reveal the concept name.
Use only 1 sentence.
"""
            }
        ]
    )

    return response.choices[0].message.content