import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import random
import json


# Load Questions

with open("questions.json", "r") as f:
    questions = json.load(f)

levels = ["easy", "medium", "hard"]

def get_question(level):
    return random.choice(questions[level])

# Simulate Student Dataset

np.random.seed(42)
n_samples = 500

data = {
    "student_id": np.random.randint(1, 6, n_samples),
    "difficulty": np.random.choice([0, 1, 2], n_samples),
    "time_taken": np.random.normal(10, 3, n_samples).clip(3, 20),
}

data["correct"] = [
    1 if (d == 0 and random.random() > 0.2) or
         (d == 1 and random.random() > 0.5) or
         (d == 2 and random.random() > 0.7)
    else 0
    for d in data["difficulty"]
]

df = pd.DataFrame(data)

# Train Model

X = df[["student_id", "difficulty", "time_taken"]]
y = df["correct"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("✅ Model trained with accuracy:", model.score(X_test, y_test))

#  Adaptive Quiz Engine

def run_adaptive_quiz(student_id=1):
    score = 0
    difficulty = 0  # start easy
    print("\n📘AaptLearn:A place for adaptive learning\n")

    for i in range(10):  # 10 ques
        level_name = levels[difficulty]
        q = get_question(level_name)

        print(f"\nQ{i+1} ({level_name.upper()}): {q['question']}")
        for idx, option in enumerate(q["options"], 1):
            print(f"{idx}. {option}")

        try:
            choice = int(input("Enter choice (1-3): "))
            user_answer = q["options"][choice - 1]
        except (ValueError, IndexError):
            print("Invalid choice! Moving on.")
            user_answer = None

        correct = 1 if user_answer == q["answer"] else 0
        score += correct

        # Predict next difficulty 
        sample = pd.DataFrame([[student_id, difficulty, random.uniform(5, 15)]],
                              columns=["student_id", "difficulty", "time_taken"])
        prob = model.predict_proba(sample)[0][1]

        print("Model predicts success probability on this level:", round(prob, 2))

        if correct and prob > 0.6 and difficulty < 2:
            difficulty += 1
        elif not correct and prob < 0.5 and difficulty > 0:
            difficulty -= 1

    print(f"\n🎯 Final Score: {score}/10")

if __name__ == "__main__":
    run_adaptive_quiz(student_id=1)
