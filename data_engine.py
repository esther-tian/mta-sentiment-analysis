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
        # Official MTA GTFS-RT feeds for each group
        self.feeds = {
            'ACE': 'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-ace',
            'BDFM': 'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-bdfm',
            'G': 'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-g',
            'JZ': 'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-jz',
            'NQRW': 'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-nqrw',
            'L': 'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-l',
            '1234567S': 'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs',
        }
        # Map lines to feeds
        self.line_feed_map = {
            'A': 'ACE', 'C': 'ACE', 'E': 'ACE',
            'B': 'BDFM', 'D': 'BDFM', 'F': 'BDFM', 'M': 'BDFM',
            'G': 'G',
            'J': 'JZ', 'Z': 'JZ',
            'N': 'NQRW', 'Q': 'NQRW', 'R': 'NQRW', 'W': 'NQRW',
            'L': 'L',
            '1': '1234567S', '2': '1234567S', '3': '1234567S', '4': '1234567S', '5': '1234567S', '6': '1234567S', '7': '1234567S', 'S': '1234567S'
        }
        self.subway_lines = list(self.line_feed_map.keys())

    def get_service_status(self) -> Dict:
        """Fetch current service status for all subway lines using GTFS-RT feeds"""
        try:
            from google.transit import gtfs_realtime_pb2
            service_data = {}
            headers = {'x-api-key': self.api_key} if self.api_key else {}

            for feed_name, feed_url in self.feeds.items():
                try:
                    response = requests.get(feed_url, headers=headers, timeout=15)
                    response.raise_for_status()
                    feed = gtfs_realtime_pb2.FeedMessage()
                    feed.ParseFromString(response.content)

                    # Parse alerts and trip updates for each entity
                    for entity in feed.entity:
                        # Alerts (service changes, delays, etc.)
                        if entity.HasField('alert'):
                            for informed_entity in entity.alert.informed_entity:
                                line_id = informed_entity.route_id
                                if line_id in self.subway_lines:
                                    if line_id not in service_data:
                                        service_data[line_id] = {
                                            'line': line_id,
                                            'status': 'Good Service',
                                            'delays': 0,
                                            'incidents': [],
                                            'timestamp': datetime.now().isoformat()
                                        }
                                    # Alert description
                                    desc = entity.alert.header_text.translation[0].text if entity.alert.header_text.translation else ''
                                    service_data[line_id]['incidents'].append(desc)
                                    # If alert is a delay or suspension
                                    if 'delay' in desc.lower():
                                        service_data[line_id]['status'] = 'Delays'
                                    elif 'suspend' in desc.lower():
                                        service_data[line_id]['status'] = 'Suspended'
                                    elif 'change' in desc.lower():
                                        service_data[line_id]['status'] = 'Service Change'
                        # Trip updates (can estimate delays)
                        if entity.HasField('trip_update'):
                            route_id = entity.trip_update.trip.route_id
                            if route_id in self.subway_lines:
                                if route_id not in service_data:
                                    service_data[route_id] = {
                                        'line': route_id,
                                        'status': 'Good Service',
                                        'delays': 0,
                                        'incidents': [],
                                        'timestamp': datetime.now().isoformat()
                                    }
                                # Estimate delays from arrival/departure times
                                for stop_time_update in entity.trip_update.stop_time_update:
                                    if stop_time_update.arrival and stop_time_update.arrival.delay:
                                        delay_min = int(stop_time_update.arrival.delay / 60)
                                        service_data[route_id]['delays'] = max(service_data[route_id]['delays'], delay_min)
                except Exception as e:
                    logger.error(f"Error fetching/parsing feed {feed_name}: {e}")
                    continue

            # Fill missing lines with default status
            for line in self.subway_lines:
                if line not in service_data:
                    service_data[line] = {
                        'line': line,
                        'status': 'Good Service',
                        'delays': 0,
                        'incidents': [],
                        'timestamp': datetime.now().isoformat()
                    }

            logger.info(f"Collected real-time service status for {len(service_data)} subway lines")
            return service_data
        except Exception as e:
            logger.error(f"Error fetching MTA service status: {e}")
            return {}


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