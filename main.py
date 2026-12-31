
import math
import os
import random
from collections import defaultdict
from typing import Any


def softmax(logits: list[float], temp: float) -> list[float]:
    if not (temp > 0.0):
        raise ValueError("Temperature must be positive")
    c = max(logits)
    exps = [math.exp((z - c) / temp) for z in logits]
    total = sum(exps)
    return [exp / total for exp in exps]

# --- Load the data ---
def read_book(file: str):
    if not os.path.isfile(file):
        raise ValueError("Book file does not exist")
    with open(file, encoding="utf-8")as f:
        book = f.read()
    return book

# --- Count pairs ("training") ---
# Make a dictionary where each key is a character, and each value
# is another dictionary: {next_character: times_seen}.
# Loop over every adjacent pair in the text and update the counts.
def count_pairs(book: str, n: int = 1):
    pairs = defaultdict(lambda: defaultdict(int))
    keys = dict()
    n += 1
    for i in range(len(book) - n + 1):
        curr_str = book[i:i+n]
        next_char = curr_str[-1:]

        # directly add/increment the nested key-value pair
        pairs[curr_str[:-1]][next_char] += 1
    return pairs


# --- Predict the next character ---
# Write a function taking (counts, current_char, temp).
# Get the possible next characters and their counts.
# Turn each count into a logit using math.log(count).
# Pass the logits to softmax.
# Pick one character at random, weighted by those probabilities.
# Return it.
def predict_next(counts: dict, current_char: str, temp: float):
    logits = []
    for next_char, count in counts[current_char].items():
        logits.append(math.log(count))

    probs = softmax(logits, temp)
    return random.choices(list(counts[current_char].keys()), weights=probs)[0]

# --- Generate text ---
# Choose a starting character.
# Repeatedly predict the next one and append it (say, 200 times).
# Handle the case where a character has no known successor.
def generate(pairs: dict, start: str, temperature: float = 0.8, depth: int = 200):
    output = start
    current = start
    for i in range (depth):
        if current not in pairs:
            break
        next_char: str = predict_next(pairs, current, temperature)
        output += next_char
        current = output[-len(start):]
    return output

def forced_fraction(counts: dict) -> float:
    forced = sum(1 for successors in counts.values() if len(successors) == 1)
    return forced / len(counts)

if __name__ == '__main__':
    # Load, count, then generate at a few temperatures and compare.
    book = read_book("sherlock.txt")
    count1 = count_pairs(book, 1)
    count2 = count_pairs(book, 2)
    count3 = count_pairs(book, 4)
    count4 = count_pairs(book, 10)
    count5 = count_pairs(book, 20)

    print("\n\n n=1 \n\n")

    choice = random.choice(list(count1.keys()))
    print(generate(count1, choice, 0.5, 2000))

    print("\n\n n=2 \n\n")

    choice = random.choice(list(count2.keys()))
    print(generate(count2, choice, 0.5, 2000))

    print("\n\n n=4 \n\n")

    choice = random.choice(list(count3.keys()))
    print(generate(count3, choice, 0.5, 2000))

    print("\n\n n=10 \n\n")

    choice = random.choice(list(count4.keys()))
    print(generate(count4, choice, 0.5, 2000))

    print("\n\n n=20 \n\n")

    choice = random.choice(list(count5.keys()))
    print(generate(count5, choice, 0.5, 2000))

    print(forced_fraction(count1))
    print(forced_fraction(count2))
    print(forced_fraction(count3))
    print(forced_fraction(count4))
    print(forced_fraction(count5))