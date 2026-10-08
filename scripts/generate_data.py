"""
Data Generation Script.

Algorithm:
1. Loads simulation configurations from YAML.
2. Calls the User Generator to create `num_users` profiles.
3. Calls the Post Generator to create `num_posts` contents.
4. Calls the Interaction Generator to simulate user sessions and clicks/likes over time.
5. Exports the three resulting pandas DataFrames to CSV files in the data/raw/ directory.

Time Complexity: O(U + P + I) where U is users, P is posts, I is interactions.
The entire generation should take roughly 10-30 seconds for 10,000 users and 100,000 posts.

Why this approach:
We decouple the generation script from the underlying generator logic to maintain separation of concerns.
Exporting to CSV allows for easy manual inspection by humans (since this is a portfolio project), 
even though Parquet would be faster for purely machine pipelines.
"""

import argparse
import logging
from pathlib import Path

from feedrankai.app.config.settings import Settings
from feedrankai.app.config.logging import setup_logging
from feedrankai.app.generators.user_generator import generate_users
from feedrankai.app.generators.post_generator import generate_posts
from feedrankai.app.generators.interaction_generator import generate_interactions

logger = logging.getLogger("simulation")


def main() -> None:
    """
    Main entry point for generating synthetic user profiles, post parameters,
    and session interaction sets.
    """
    parser = argparse.ArgumentParser(description="Synthetic Data Generation Pipeline CLI")
    parser.add_argument(
        "--config",
        type=str,
      default="simulation.yaml",
        help="Path mapping simulation properties YAML profiles"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/",
        help="Directory saving raw generated CSV frames"
    )
    args = parser.parse_args()

    settings = Settings()
    setup_logging(log_level_str=settings.log_level, log_dir=settings.logs_dir)

    logger.info("Initializing synthetic data generation parameters...")
    
    # 1. Load config
    try:
        config = settings.load_yaml_config(args.config)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return

    num_users = config.get("num_users", 1000)
    num_posts = config.get("num_posts", 5000)

    # Ensure target output directory structure exists
    out_path = Path(args.output)
    out_path.mkdir(parents=True, exist_ok=True)

    # 2. Generate Users
    logger.info(f"Generating {num_users} users...")
    users_df = generate_users(num_users, config)
    logger.info(f"Generated users DataFrame of shape: {users_df.shape}")

    # 3. Generate Posts
    logger.info(f"Generating {num_posts} posts...")
    user_ids = users_df["user_id"].tolist()
    posts_df = generate_posts(num_posts, user_ids, config)
    logger.info(f"Generated posts DataFrame of shape: {posts_df.shape}")

    # 4. Generate Interactions
    logger.info("Simulating sessions and interactions (this may take a moment)...")
    interactions_df = generate_interactions(users_df, posts_df, config)
    logger.info(f"Generated interactions DataFrame of shape: {interactions_df.shape}")

    # 5. Export to CSV
    logger.info(f"Exporting datasets to {out_path}...")
    
    users_file = out_path / "users.csv"
    posts_file = out_path / "posts.csv"
    interactions_file = out_path / "interactions.csv"
    
    users_df.to_csv(users_file, index=False)
    posts_df.to_csv(posts_file, index=False)
    interactions_df.to_csv(interactions_file, index=False)
    
    logger.info("Data generation and export complete.")


if __name__ == "__main__":
    main()
