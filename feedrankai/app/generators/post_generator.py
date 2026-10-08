"""
Post Generation Logic.

Algorithm:
The generate_posts function creates synthetic post items.
1. It assigns each post a unique integer ID.
2. It randomly selects an author from the pool of generated user IDs.
3. It assigns a category (topic) to the post to allow for interest-based matching during simulation.
4. It sets a content type (Image, Video, Text, Carousel).
5. It uses a Beta distribution to sample quality_score and popularity_score. 
   - A Beta(2, 5) distribution skews towards lower values, simulating that most content is average, 
     but a few posts achieve very high quality/popularity. This is more realistic than a uniform distribution.
6. It assigns a creation timestamp over the last 30 days to simulate freshness.

Time Complexity: O(N) where N is the number of posts to generate. We iterate N times, doing O(1) random sampling per post.
Space Complexity: O(N) since we hold the list of N dictionaries in memory to construct the DataFrame.

Why this approach:
We use a dictionary list construction followed by a single DataFrame creation. This is significantly faster 
than appending rows to a DataFrame one by one (which would be O(N^2)). 
The use of the Faker library allows for realistic textual data if needed, while numpy/random distributions 
provide mathematically sound synthetic scores (like Beta for quality).
"""

import random
from typing import Any, Dict, List
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Topics should match the user generator to ensure intersection in interests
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

CONTENT_TYPES = [
    "Image",
    "Video",
    "Text",
    "Carousel",
]

LANGUAGES = [
    "English",
    "Hindi",
]


def random_float(low: float, high: float) -> float:
    """Helper to generate a rounded random float within bounds."""
    return round(random.uniform(low, high), 3)


def generate_posts(n: int, user_ids: List[int], config: Dict[str, Any]) -> pd.DataFrame:
    """
    Generate synthetic posts with realistic attributes.

    Args:
        n: Number of posts to generate.
        user_ids: List of available user IDs to serve as authors.
        config: Configuration dictionary for potential overrides.

    Returns:
        pd.DataFrame: DataFrame containing generated posts.
    """
    posts = []
    
    # We define a base time to calculate relative creation times
    now = datetime.now()

    # Pre-generate random distributions using numpy for better performance
    # Beta(2, 5) represents a right-skewed distribution (most values are low/medium, few are high)
    quality_scores = np.random.beta(2, 5, n)
    popularity_scores = np.random.beta(2, 6, n)
    
    # Random days ago (up to 30 days) for freshness simulation
    days_ago = np.random.uniform(0, 30, n)

    for i in range(n):
        post_id = i + 1
        
        # Pick a random user to be the author
        author_id = random.choice(user_ids)
        
        # Determine content type to assign properties like length
        content_type = random.choice(CONTENT_TYPES)
        length_seconds = 0
        if content_type == "Video":
            length_seconds = random.randint(15, 600)  # 15s to 10m video
        
        creation_time = now - timedelta(days=float(days_ago[i]))
        
        posts.append({
            "post_id": post_id,
            "author_id": author_id,
            "category": random.choice(TOPICS),
            "content_type": content_type,
            "language": random.choice(LANGUAGES),
            "quality_score": round(float(quality_scores[i]), 3),
            "popularity_score": round(float(popularity_scores[i]), 3),
            "creation_time": creation_time,
            "length_seconds": length_seconds,
        })
        
    return pd.DataFrame(posts)
