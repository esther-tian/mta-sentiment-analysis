"""
NYC Subway Data Engine
Collects real-time MTA service status and social media sentiment data
"""

import os
import requests
import json
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import pandas as pd
import praw
import tweepy
from dotenv import load_dotenv
import time

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class MTADataCollector:
    """Collects real-time MTA service status data"""
    
    def __init__(self):
        self.api_key = os.getenv('MTA_API_KEY')
        self.base_url = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs"
        
        # NYC Subway lines mapping
        self.subway_lines = {
            'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', 'E': 'E', 'F': 'F', 'G': 'G',
            'J': 'J', 'L': 'L', 'M': 'M', 'N': 'N', 'Q': 'Q', 'R': 'R', 'W': 'W',
            'Z': 'Z', '1': '1', '2': '2', '3': '3', '4': '4', '5': '5', '6': '6',
            '7': '7', 'S': 'S'  # S is for shuttle services
        }
        
    def get_service_status(self) -> Dict:
        """Fetch current service status for all subway lines"""
        try:
            # MTA Service Status endpoint
            url = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs"
            headers = {
                'x-api-key': self.api_key
            } if self.api_key else {}
            
            # For demo purposes, we'll simulate the response structure
            # In production, you'd parse the actual GTFS-RT feed
            service_data = {}
            
            for line in self.subway_lines.keys():
                service_data[line] = {
                    'line': line,
                    'status': self._get_mock_status(),
                    'delays': self._get_mock_delays(),
                    'incidents': self._get_mock_incidents(),
                    'timestamp': datetime.now().isoformat()
                }
            
            logger.info(f"Collected service status for {len(service_data)} subway lines")
            return service_data
            
        except Exception as e:
            logger.error(f"Error fetching MTA service status: {e}")
            return {}
    
    def _get_mock_status(self) -> str:
        """Generate mock service status for demonstration"""
        import random
        statuses = ['Good Service', 'Service Change', 'Delays', 'Suspended']
        weights = [0.7, 0.15, 0.1, 0.05]
        return random.choices(statuses, weights=weights)[0]
    
    def _get_mock_delays(self) -> int:
        """Generate mock delay minutes"""
        import random
        return random.randint(0, 15)
    
    def _get_mock_incidents(self) -> List[str]:
        """Generate mock incidents"""
        import random
        incidents = [
            "Signal malfunction", "Train traffic ahead", "Medical emergency",
            "Track maintenance", "Power issue", "Door problem"
        ]
        return random.sample(incidents, random.randint(0, 2))


class RedditDataCollector:
    """Collects NYC subway sentiment data from Reddit"""
    
    def __init__(self):
        self.reddit = praw.Reddit(
            client_id=os.getenv('REDDIT_CLIENT_ID'),
            client_secret=os.getenv('REDDIT_CLIENT_SECRET'),
            user_agent=os.getenv('REDDIT_USER_AGENT', 'NYCSubwaySentiment/1.0')
        )
        
        # Subway-related subreddits
        self.subreddits = ['nyc', 'AskNYC', 'newyorkcity', 'MTA', 'subway']
        
    def collect_subway_posts(self, hours_back: int = 24, limit: int = 100) -> List[Dict]:
        """Collect recent Reddit posts about NYC subway"""
        posts = []
        
        try:
            # Keywords related to subway lines and MTA
            subway_keywords = [
                'subway', 'train', 'MTA', 'metro', 'underground',
                'A train', 'B train', 'C train', 'D train', 'E train',
                'F train', 'G train', 'J train', 'L train', 'M train',
                'N train', 'Q train', 'R train', 'W train', 'Z train',
                '1 train', '2 train', '3 train', '4 train', '5 train',
                '6 train', '7 train', 'shuttle'
            ]
            
            for subreddit_name in self.subreddits:
                subreddit = self.reddit.subreddit(subreddit_name)
                
                # Search for recent posts
                for submission in subreddit.new(limit=limit):
                    # Check if post is recent
                    post_time = datetime.fromtimestamp(submission.created_utc)
                    if datetime.now() - post_time > timedelta(hours=hours_back):
                        continue
                    
                    # Check if post contains subway-related content
                    text_content = f"{submission.title} {submission.selftext}".lower()
                    if any(keyword in text_content for keyword in subway_keywords):
                        posts.append({
                            'id': submission.id,
                            'title': submission.title,
                            'content': submission.selftext,
                            'score': submission.score,
                            'num_comments': submission.num_comments,
                            'created_utc': submission.created_utc,
                            'subreddit': subreddit_name,
                            'url': submission.url,
                            'source': 'reddit'
                        })
                        
                        # Also collect top comments
                        submission.comments.replace_more(limit=0)
                        for comment in submission.comments[:5]:  # Top 5 comments
                            if len(comment.body) > 20:  # Filter out very short comments
                                posts.append({
                                    'id': f"{submission.id}_{comment.id}",
                                    'title': f"Comment on: {submission.title}",
                                    'content': comment.body,
                                    'score': comment.score,
                                    'num_comments': 0,
                                    'created_utc': comment.created_utc,
                                    'subreddit': subreddit_name,
                                    'url': f"https://reddit.com{comment.permalink}",
                                    'source': 'reddit_comment'
                                })
            
            logger.info(f"Collected {len(posts)} Reddit posts/comments")
            return posts
            
        except Exception as e:
            logger.error(f"Error collecting Reddit data: {e}")
            return []


class TwitterDataCollector:
    """Collects NYC subway sentiment data from Twitter/X"""
    
    def __init__(self):
        # Twitter API v2 setup
        self.client = tweepy.Client(
            bearer_token=os.getenv('TWITTER_BEARER_TOKEN'),
            consumer_key=os.getenv('TWITTER_CONSUMER_KEY'),
            consumer_secret=os.getenv('TWITTER_CONSUMER_SECRET'),
            access_token=os.getenv('TWITTER_ACCESS_TOKEN'),
            access_token_secret=os.getenv('TWITTER_ACCESS_TOKEN_SECRET')
        )
        
    def collect_subway_tweets(self, hours_back: int = 24, max_results: int = 100) -> List[Dict]:
        """Collect recent tweets about NYC subway"""
        tweets = []
        
        try:
            # Search queries for subway lines
            search_queries = [
                "NYC subway OR MTA OR \"New York subway\"",
                "A train OR B train OR C train OR D train",
                "E train OR F train OR G train OR J train",
                "L train OR M train OR N train OR Q train",
                "R train OR W train OR Z train",
                "1 train OR 2 train OR 3 train OR 4 train OR 5 train OR 6 train OR 7 train"
            ]
            
            # Calculate start time
            start_time = datetime.now() - timedelta(hours=hours_back)
            
            for query in search_queries:
                try:
                    response = self.client.search_recent_tweets(
                        query=f"{query} -is:retweet lang:en",
                        start_time=start_time,
                        max_results=min(max_results, 100),  # Twitter API limit
                        tweet_fields=['created_at', 'public_metrics', 'context_annotations']
                    )
                    
                    if response.data:
                        for tweet in response.data:
                            tweets.append({
                                'id': tweet.id,
                                'title': f"Tweet: {tweet.text[:50]}...",
                                'content': tweet.text,
                                'score': tweet.public_metrics.get('like_count', 0),
                                'num_comments': tweet.public_metrics.get('reply_count', 0),
                                'created_utc': tweet.created_at.timestamp(),
                                'subreddit': 'twitter',
                                'url': f"https://twitter.com/i/web/status/{tweet.id}",
                                'source': 'twitter'
                            })
                    
                    # Rate limiting
                    time.sleep(1)
                    
                except Exception as e:
                    logger.error(f"Error with Twitter query '{query}': {e}")
                    continue
            
            logger.info(f"Collected {len(tweets)} tweets")
            return tweets
            
        except Exception as e:
            logger.error(f"Error collecting Twitter data: {e}")
            return []


class DataEngine:
    """Main data collection orchestrator"""
    
    def __init__(self):
        self.mta_collector = MTADataCollector()
        self.reddit_collector = RedditDataCollector()
        self.twitter_collector = TwitterDataCollector()
        
    def collect_all_data(self, hours_back: int = 24) -> Dict:
        """Collect all data sources"""
        logger.info("Starting comprehensive data collection...")
        
        # Collect MTA service status
        service_status = self.mta_collector.get_service_status()
        
        # Collect social media sentiment data
        reddit_posts = self.reddit_collector.collect_subway_posts(hours_back=hours_back)
        twitter_posts = self.twitter_collector.collect_subway_tweets(hours_back=hours_back)
        
        # Combine social media data
        social_media_posts = reddit_posts + twitter_posts
        
        data_summary = {
            'service_status': service_status,
            'social_media_posts': social_media_posts,
            'collection_timestamp': datetime.now().isoformat(),
            'stats': {
                'subway_lines': len(service_status),
                'reddit_posts': len(reddit_posts),
                'twitter_posts': len(twitter_posts),
                'total_posts': len(social_media_posts)
            }
        }
        
        logger.info(f"Data collection complete. Stats: {data_summary['stats']}")
        return data_summary
    
    def save_data(self, data: Dict, filename: Optional[str] = None) -> str:
        """Save collected data to JSON file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"subway_data_{timestamp}.json"
        
        filepath = os.path.join(os.path.dirname(__file__), 'data', filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Data saved to {filepath}")
        return filepath
    
    def load_data(self, filename: str) -> Dict:
        """Load previously saved data"""
        filepath = os.path.join(os.path.dirname(__file__), 'data', filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"Data loaded from {filepath}")
        return data


if __name__ == "__main__":
    # Example usage
    engine = DataEngine()
    
    # Collect data
    data = engine.collect_all_data(hours_back=24)
    
    # Save data
    filename = engine.save_data(data)
    print(f"Data collection complete. Saved to: {filename}")
    
    # Display summary
    stats = data['stats']
    print(f"\nCollection Summary:")
    print(f"- Subway lines monitored: {stats['subway_lines']}")
    print(f"- Reddit posts: {stats['reddit_posts']}")
    print(f"- Twitter posts: {stats['twitter_posts']}")
    print(f"- Total social media posts: {stats['total_posts']}")