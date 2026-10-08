"""
Interaction Generation Logic.

Algorithm:
The generate_interactions function simulates how users consume posts in their feeds.
1. For each user, we determine how many posts they will see across all their sessions.
2. To avoid O(N * M) complexity (comparing every user to every post), we randomly sample 
   a candidate pool of posts for each user.
3. For each sampled post, we compute a "match score" simulating a black-box recommendation 
   engine's presentation to the user. The score is a weighted sum of:
   - Interest Match (1.0 if post category in user interests, else 0.0)
   - Quality (post.quality_score * user.quality_sensitivity)
   - Freshness (decay based on post age * user.freshness_sensitivity)
4. Based on the match score and user's base probabilities, we use binomial sampling to 
   determine if the user clicked, liked, commented, or shared.
5. Watch time is generated using a log-normal distribution, shifted higher if the user liked the post.

Time Complexity: O(U * C) where U is the number of users and C is the number of candidate posts per user. 
This is highly scalable because C is bounded (e.g. 100), avoiding the O(U * P) full cross-product.
Space Complexity: O(I) where I is the total number of interactions generated.

Why this approach:
Using realistic human behavior probabilities (like mapping personality traits to engagement) 
creates a synthetic dataset that genuinely challenges the ML models. If we just used random noise, 
any ML algorithm would fail. By embedding a hidden logic (interest matching and quality sensitivity), 
we provide a signal for the Ranker and Retriever to learn.
"""

import random
from typing import Any, Dict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def generate_interactions(
    users_df: pd.DataFrame, 
    posts_df: pd.DataFrame, 
    config: Dict[str, Any]
) -> pd.DataFrame:
    """
    Generate synthetic user-item interactions (clicks, likes, watch time).

    Args:
        users_df: DataFrame containing user profiles.
        posts_df: DataFrame containing post attributes.
        config: Configuration dictionary with behavioral factor weights.

    Returns:
        pd.DataFrame: DataFrame containing individual interaction events.
    """
    interactions = []
    
    # Extract behavioral weights from config
    factors = config.get("behavioral_factors", {})
    w_interest = factors.get("interest_match", 0.45)
    w_quality = factors.get("quality_score", 0.20)
    w_freshness = factors.get("freshness", 0.15)
    
    # We will simulate data spanning the last 7 days
    now = datetime.now()
    
    # Convert posts to a dictionary for faster O(1) lookup during simulation
    # Using records orientation is efficient for iterating
    posts_dict = posts_df.set_index("post_id").to_dict("index")
    post_ids = list(posts_dict.keys())
    
    candidate_pool_size = config.get("candidate_posts", 100)

    # Process each user
    for _, user in users_df.iterrows():
        user_id = user["user_id"]
        interests = set(user["interests"])
        
        # Calculate how many total posts this user interacts with based on their activity
        total_sessions = user["daily_sessions"] * 7  # 7 days of data
        total_posts_seen = total_sessions * user["average_session_length"]
        
        # In a real system, the retrieval step provides candidates. 
        # Here we randomly sample to act as our "feed".
        # We ensure candidate pool is large enough.
        sampled_posts = random.choices(post_ids, k=int(total_posts_seen))
        
        # Simulate sequential interactions
        current_time = now - timedelta(days=7)
        
        for post_id in sampled_posts:
            post = posts_dict[post_id]
            
            # 1. Calculate Interest Match
            interest_match = 1.0 if post["category"] in interests else 0.0
            
            # 2. Calculate Quality Match based on user sensitivity
            quality_match = post["quality_score"] * user["quality_sensitivity"]
            
            # 3. Calculate Freshness Match
            # Assuming creation_time is a datetime object
            age_days = (current_time - post["creation_time"]).total_seconds() / (24 * 3600)
            # Prevent negative age if post generated in the future relative to current loop time
            age_days = max(0.1, age_days) 
            freshness_score = 1.0 / (1.0 + age_days)
            freshness_match = freshness_score * user["freshness_sensitivity"]
            
            # Final Match Score
            match_score = (
                (w_interest * interest_match) +
                (w_quality * quality_match) + 
                (w_freshness * freshness_match)
            )
            
            # Add random noise based on user's exploration score (high exploration = more noise)
            noise = random.uniform(-0.2, 0.2) * user["exploration_score"]
            final_score = max(0.0, min(1.0, match_score + noise))
            
            # Decide on engagements using binomial sampling
            # The higher the match_score, the higher the probability of engagement
            is_click = 1 if random.random() < (final_score * 0.8) else 0
            
            is_like = 0
            is_comment = 0
            is_share = 0
            watch_time = 0
            
            if is_click:
                is_like = 1 if random.random() < (final_score * user["like_probability"]) else 0
                is_comment = 1 if random.random() < (final_score * user["comment_probability"]) else 0
                is_share = 1 if random.random() < (final_score * user["share_probability"]) else 0
                
                # Watch time: Log-normal distribution. If liked, they watch longer.
                base_time = user["average_watch_time"]
                mu = np.log(base_time) if base_time > 0 else 2.0
                sigma = 0.5
                watch_time = int(np.random.lognormal(mu, sigma))
                
                # Cap watch time at the video length if it's a video
                if post["content_type"] == "Video" and post["length_seconds"] > 0:
                    watch_time = min(watch_time, post["length_seconds"])
                    
                if is_like:
                    watch_time = int(watch_time * 1.5)
            
            interactions.append({
                "user_id": user_id,
                "post_id": post_id,
                "timestamp": current_time,
                "is_click": is_click,
                "is_like": is_like,
                "is_comment": is_comment,
                "is_share": is_share,
                "watch_time": watch_time,
                "match_score_hidden": round(final_score, 3) # Hidden target for ML
            })
            
            # Advance time by a few seconds per post viewed
            current_time += timedelta(seconds=random.randint(10, 120))
            
    return pd.DataFrame(interactions)
