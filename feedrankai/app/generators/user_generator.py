from typing import Any, Dict
import random

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()


TOPICS = [
    "AI",
    "Machine Learning",
    "Backend",
    "Frontend",
    "DevOps",
    "Cloud",
    "Cybersecurity",
    "Data Science",
    "Mobile",
    "Gaming",
    "Finance",
    "Startups",
    "Blockchain",
    "Design",
]


PERSONALITIES = {
    "Explorer": {
        "exploration_score": (0.75, 1.0),
        "quality_sensitivity": (0.4, 0.8),
        "freshness_sensitivity": (0.4, 0.8),
    },
    "Professional": {
        "exploration_score": (0.2, 0.5),
        "quality_sensitivity": (0.8, 1.0),
        "freshness_sensitivity": (0.6, 0.9),
    },
    "Student": {
        "exploration_score": (0.5, 0.9),
        "quality_sensitivity": (0.5, 0.8),
        "freshness_sensitivity": (0.5, 0.8),
    },
    "Creator": {
        "exploration_score": (0.6, 0.9),
        "quality_sensitivity": (0.7, 1.0),
        "freshness_sensitivity": (0.7, 1.0),
    },
    "Passive": {
        "exploration_score": (0.1, 0.4),
        "quality_sensitivity": (0.3, 0.6),
        "freshness_sensitivity": (0.2, 0.5),
    },
}


LANGUAGES = [
    "English",
    "Hindi",
]

DEVICES = [
    "Android",
    "iOS",
    "Desktop",
]

SESSIONS = [
    "Morning",
    "Afternoon",
    "Evening",
    "Night",
]

EXPERIENCE = [
    "Beginner",
    "Intermediate",
    "Advanced",
]

PROFESSIONS = [
    "Student",
    "Software Engineer",
    "ML Engineer",
    "Backend Developer",
    "Data Scientist",
    "Researcher",
    "Designer",
]


def random_float(low: float, high: float) -> float:
    return round(random.uniform(low, high), 3)


def generate_users(
    n: int,
    config: Dict[str, Any],
) -> pd.DataFrame:

    users = []

    for user_id in range(1, n + 1):

        personality = random.choice(
            list(PERSONALITIES.keys())
        )

        profile = PERSONALITIES[personality]

        users.append(
            {
                "user_id": user_id,
                "username": fake.user_name(),
                "age": random.randint(18, 55),
                "country": fake.country(),
                "profession": random.choice(PROFESSIONS),
                "experience_level": random.choice(EXPERIENCE),
                "language": random.choice(LANGUAGES),
                "device": random.choice(DEVICES),
                "preferred_session": random.choice(SESSIONS),
                "personality": personality,
                "activity_score": random_float(0.2, 1.0),
                "daily_sessions": random.randint(1, 12),
                "average_session_length": random.randint(5, 40),
                "average_watch_time": random.randint(5, 120),
                "exploration_score": random_float(
                    *profile["exploration_score"]
                ),
                "quality_sensitivity": random_float(
                    *profile["quality_sensitivity"]
                ),
                "freshness_sensitivity": random_float(
                    *profile["freshness_sensitivity"]
                ),
                "creator_affinity": random_float(0, 1),
                "like_probability": random_float(0.1, 0.9),
                "comment_probability": random_float(0.02, 0.3),
                "share_probability": random_float(0.01, 0.2),
                "save_probability": random_float(0.05, 0.4),
                "interests": random.sample(
                    TOPICS,
                    random.randint(3, 6),
                ),
            }
        )

    return pd.DataFrame(users)