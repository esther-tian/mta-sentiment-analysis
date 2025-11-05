"""
NYC Subway Sentiment Analysis Engine
Uses OpenAI GPT models to analyze sentiment, emotion, and attitude toward subway lines
"""

import os
import json
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import re
import time
from collections import defaultdict, Counter

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SentimentEngine:
    """OpenAI GPT-based sentiment analysis for NYC subway data"""
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.model = "gpt-4o-mini"  # Cost-effective model for sentiment analysis
        
        # NYC Subway lines for context
        self.subway_lines = {
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'J', 'L', 'M', 
            'N', 'Q', 'R', 'W', 'Z', '1', '2', '3', '4', '5', '6', '7', 'S'
        }
        
        # Sentiment categories
        self.sentiment_categories = {
            'overall': ['very_positive', 'positive', 'neutral', 'negative', 'very_negative'],
            'emotions': ['joy', 'anger', 'fear', 'sadness', 'disgust', 'surprise', 'neutral'],
            'aspects': ['reliability', 'cleanliness', 'safety', 'crowding', 'speed', 'comfort']
        }
    
    def extract_subway_lines(self, text: str) -> List[str]:
        """Extract mentioned subway lines from text"""
        text = text.upper()
        mentioned_lines = []
        
        # Pattern matching for subway lines
        patterns = [
            r'\b([A-Z])\s*(?:TRAIN|LINE|EXPRESS|LOCAL)\b',
            r'\b([1-7])\s*(?:TRAIN|LINE|EXPRESS|LOCAL)\b',
            r'\b(?:THE\s+)?([A-Z1-7])\b(?=\s|$)',
            r'(?:TRAIN|LINE)\s*([A-Z1-7])\b'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if match in self.subway_lines:
                    mentioned_lines.append(match)
        
        # Special handling for shuttle (S)
        if 'SHUTTLE' in text:
            mentioned_lines.append('S')
        
        return list(set(mentioned_lines))  # Remove duplicates
    
    def analyze_sentiment_batch(self, texts: List[Dict], batch_size: int = 10) -> List[Dict]:
        """Analyze sentiment for multiple texts in batches"""
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = self._analyze_batch(batch)
            results.extend(batch_results)
            
            # Rate limiting
            time.sleep(1)
        
        return results
    
    def _analyze_batch(self, batch: List[Dict]) -> List[Dict]:
        """Analyze a single batch of texts"""
        try:
            # Prepare batch prompt
            batch_prompt = self._create_batch_prompt(batch)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user", 
                        "content": batch_prompt
                    }
                ],
                temperature=0.1,  # Low temperature for consistent results
                max_tokens=2000
            )
            
            # Parse response
            analysis_text = response.choices[0].message.content
            return self._parse_batch_response(analysis_text, batch)
            
        except Exception as e:
            logger.error(f"Error in sentiment analysis batch: {e}")
            # Return default neutral results for the batch
            return [self._create_default_result(item) for item in batch]
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for sentiment analysis"""
        return """You are an expert sentiment analyst specializing in NYC subway and public transportation sentiment. 

Your task is to analyze social media posts about NYC subway lines and extract:
1. Overall sentiment (very_positive, positive, neutral, negative, very_negative)
2. Dominant emotions (joy, anger, fear, sadness, disgust, surprise, neutral)
3. Specific aspects mentioned (reliability, cleanliness, safety, crowding, speed, comfort)
4. Subway lines mentioned (A, B, C, D, E, F, G, J, L, M, N, Q, R, W, Z, 1, 2, 3, 4, 5, 6, 7, S)
5. Intensity level (low, medium, high)
6. Key themes and complaints/compliments

Consider context clues, sarcasm, and NYC-specific transit terminology. Be precise and consistent."""
    
    def _create_batch_prompt(self, batch: List[Dict]) -> str:
        """Create prompt for batch analysis"""
        prompt = "Analyze the following social media posts about NYC subway. For each post, provide analysis in this JSON format:\n\n"
        
        for i, item in enumerate(batch):
            text = f"{item.get('title', '')} {item.get('content', '')}".strip()
            prompt += f"POST {i+1}:\n{text}\n\n"
        
        prompt += """For each post, respond with JSON in this exact format:
{
  "post_1": {
    "overall_sentiment": "positive|negative|neutral|very_positive|very_negative",
    "emotions": ["joy", "anger", etc.],
    "aspects": ["reliability", "cleanliness", etc.],
    "subway_lines": ["A", "1", etc.],
    "intensity": "low|medium|high",
    "key_themes": ["theme1", "theme2"],
    "confidence": 0.85
  },
  "post_2": {...}
}

Only include aspects, emotions, and subway_lines that are clearly mentioned or implied."""
        
        return prompt
    
    def _parse_batch_response(self, response_text: str, batch: List[Dict]) -> List[Dict]:
        """Parse the batch response from OpenAI"""
        try:
            # Extract JSON from response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            
            if json_start == -1 or json_end == 0:
                raise ValueError("No JSON found in response")
            
            json_str = response_text[json_start:json_end]
            analysis_data = json.loads(json_str)
            
            results = []
            for i, item in enumerate(batch):
                post_key = f"post_{i+1}"
                
                if post_key in analysis_data:
                    analysis = analysis_data[post_key]
                    
                    # Extract subway lines from text as backup
                    text = f"{item.get('title', '')} {item.get('content', '')}".strip()
                    extracted_lines = self.extract_subway_lines(text)
                    
                    # Combine AI-detected and pattern-detected lines
                    all_lines = list(set(analysis.get('subway_lines', []) + extracted_lines))
                    
                    result = {
                        **item,  # Original post data
                        'sentiment_analysis': {
                            'overall_sentiment': analysis.get('overall_sentiment', 'neutral'),
                            'emotions': analysis.get('emotions', ['neutral']),
                            'aspects': analysis.get('aspects', []),
                            'subway_lines': all_lines,
                            'intensity': analysis.get('intensity', 'medium'),
                            'key_themes': analysis.get('key_themes', []),
                            'confidence': analysis.get('confidence', 0.5),
                            'analyzed_at': datetime.now().isoformat()
                        }
                    }
                else:
                    result = self._create_default_result(item)
                
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Error parsing batch response: {e}")
            return [self._create_default_result(item) for item in batch]
    
    def _create_default_result(self, item: Dict) -> Dict:
        """Create default neutral result for failed analysis"""
        text = f"{item.get('title', '')} {item.get('content', '')}".strip()
        extracted_lines = self.extract_subway_lines(text)
        
        return {
            **item,
            'sentiment_analysis': {
                'overall_sentiment': 'neutral',
                'emotions': ['neutral'],
                'aspects': [],
                'subway_lines': extracted_lines,
                'intensity': 'low',
                'key_themes': [],
                'confidence': 0.1,
                'analyzed_at': datetime.now().isoformat()
            }
        }
    
    def analyze_trends(self, analyzed_posts: List[Dict], days_back: int = 7) -> Dict:
        """Analyze sentiment trends over time"""
        logger.info(f"Analyzing sentiment trends for {len(analyzed_posts)} posts")
        
        # Filter recent posts
        cutoff_time = datetime.now() - timedelta(days=days_back)
        recent_posts = [
            post for post in analyzed_posts
            if datetime.fromtimestamp(post.get('created_utc', 0)) > cutoff_time
        ]
        
        trends = {
            'overall_trends': self._calculate_overall_trends(recent_posts),
            'line_specific_trends': self._calculate_line_trends(recent_posts),
            'temporal_trends': self._calculate_temporal_trends(recent_posts),
            'emotional_trends': self._calculate_emotional_trends(recent_posts),
            'aspect_trends': self._calculate_aspect_trends(recent_posts),
            'analysis_period': {
                'start_date': cutoff_time.isoformat(),
                'end_date': datetime.now().isoformat(),
                'total_posts': len(recent_posts)
            }
        }
        
        return trends
    
    def _calculate_overall_trends(self, posts: List[Dict]) -> Dict:
        """Calculate overall sentiment distribution"""
        sentiments = [post['sentiment_analysis']['overall_sentiment'] for post in posts]
        sentiment_counts = Counter(sentiments)
        total = len(posts)
        
        return {
            'distribution': dict(sentiment_counts),
            'percentages': {k: (v / total) * 100 for k, v in sentiment_counts.items()},
            'average_score': self._sentiment_to_score(sentiments)
        }
    
    def _calculate_line_trends(self, posts: List[Dict]) -> Dict:
        """Calculate sentiment trends for each subway line"""
        line_sentiments = defaultdict(list)
        
        for post in posts:
            sentiment = post['sentiment_analysis']['overall_sentiment']
            for line in post['sentiment_analysis']['subway_lines']:
                line_sentiments[line].append(sentiment)
        
        line_trends = {}
        for line, sentiments in line_sentiments.items():
            sentiment_counts = Counter(sentiments)
            total = len(sentiments)
            
            line_trends[line] = {
                'total_mentions': total,
                'distribution': dict(sentiment_counts),
                'percentages': {k: (v / total) * 100 for k, v in sentiment_counts.items()},
                'average_score': self._sentiment_to_score(sentiments),
                'dominant_sentiment': sentiment_counts.most_common(1)[0][0] if sentiment_counts else 'neutral'
            }
        
        return line_trends
    
    def _calculate_temporal_trends(self, posts: List[Dict]) -> Dict:
        """Calculate sentiment trends over time periods"""
        # Group by day of week and hour
        daily_sentiments = defaultdict(list)
        hourly_sentiments = defaultdict(list)
        
        for post in posts:
            timestamp = datetime.fromtimestamp(post.get('created_utc', 0))
            day_of_week = timestamp.strftime('%A')
            hour = timestamp.hour
            sentiment = post['sentiment_analysis']['overall_sentiment']
            
            daily_sentiments[day_of_week].append(sentiment)
            hourly_sentiments[hour].append(sentiment)
        
        return {
            'by_day_of_week': {
                day: self._sentiment_to_score(sentiments)
                for day, sentiments in daily_sentiments.items()
            },
            'by_hour': {
                hour: self._sentiment_to_score(sentiments)
                for hour, sentiments in hourly_sentiments.items()
            }
        }
    
    def _calculate_emotional_trends(self, posts: List[Dict]) -> Dict:
        """Calculate emotional trend distribution"""
        all_emotions = []
        for post in posts:
            all_emotions.extend(post['sentiment_analysis']['emotions'])
        
        emotion_counts = Counter(all_emotions)
        total = len(all_emotions)
        
        return {
            'distribution': dict(emotion_counts),
            'percentages': {k: (v / total) * 100 for k, v in emotion_counts.items()},
            'top_emotions': emotion_counts.most_common(5)
        }
    
    def _calculate_aspect_trends(self, posts: List[Dict]) -> Dict:
        """Calculate trends for specific aspects (reliability, cleanliness, etc.)"""
        aspect_sentiments = defaultdict(list)
        
        for post in posts:
            sentiment = post['sentiment_analysis']['overall_sentiment']
            for aspect in post['sentiment_analysis']['aspects']:
                aspect_sentiments[aspect].append(sentiment)
        
        aspect_trends = {}
        for aspect, sentiments in aspect_sentiments.items():
            aspect_trends[aspect] = {
                'mentions': len(sentiments),
                'average_score': self._sentiment_to_score(sentiments),
                'distribution': dict(Counter(sentiments))
            }
        
        return aspect_trends
    
    def _sentiment_to_score(self, sentiments: List[str]) -> float:
        """Convert sentiment labels to numerical scores for averaging"""
        score_map = {
            'very_negative': -2,
            'negative': -1,
            'neutral': 0,
            'positive': 1,
            'very_positive': 2
        }
        
        scores = [score_map.get(s, 0) for s in sentiments]
        return np.mean(scores) if scores else 0.0
    
    def personify_subway_lines(self, line_trends: Dict, service_status: Dict) -> Dict:
        """Create personality profiles for each subway line based on sentiment and performance"""
        personalities = {}
        
        for line in self.subway_lines:
            # Get sentiment data
            sentiment_data = line_trends.get(line, {})
            service_data = service_status.get(line, {})
            
            # Calculate personality traits
            personality = self._generate_personality(line, sentiment_data, service_data)
            personalities[line] = personality
        
        return personalities
    
    def _generate_personality(self, line: str, sentiment_data: Dict, service_data: Dict) -> Dict:
        """Generate personality profile for a subway line"""
        # Base personality on sentiment and service metrics
        avg_sentiment = sentiment_data.get('average_score', 0)
        total_mentions = sentiment_data.get('total_mentions', 0)
        service_status = service_data.get('status', 'Good Service')
        delays = service_data.get('delays', 0)
        
        # Personality traits based on data
        reliability_score = 1.0 - (delays / 30.0)  # Normalize delays
        popularity_score = min(total_mentions / 100.0, 1.0)  # Normalize mentions
        happiness_score = (avg_sentiment + 2) / 4.0  # Normalize sentiment (-2 to 2 -> 0 to 1)
        
        # Generate personality description
        personality_traits = []
        
        if avg_sentiment > 0.5:
            personality_traits.append("cheerful")
        elif avg_sentiment < -0.5:
            personality_traits.append("grumpy")
        else:
            personality_traits.append("stoic")
        
        if reliability_score > 0.8:
            personality_traits.append("dependable")
        elif reliability_score < 0.5:
            personality_traits.append("unpredictable")
        
        if popularity_score > 0.7:
            personality_traits.append("popular")
        elif popularity_score < 0.3:
            personality_traits.append("mysterious")
        
        # Create archetype
        archetype = self._determine_archetype(happiness_score, reliability_score, popularity_score)
        
        return {
            'line': line,
            'archetype': archetype,
            'personality_traits': personality_traits,
            'scores': {
                'happiness': round(happiness_score, 2),
                'reliability': round(reliability_score, 2),
                'popularity': round(popularity_score, 2)
            },
            'description': self._generate_description(line, archetype, personality_traits),
            'current_mood': self._determine_mood(avg_sentiment, service_status),
            'stats': {
                'total_mentions': total_mentions,
                'average_sentiment': round(avg_sentiment, 2),
                'service_status': service_status,
                'delays_minutes': delays
            }
        }
    
    def _determine_archetype(self, happiness: float, reliability: float, popularity: float) -> str:
        """Determine personality archetype based on scores"""
        if reliability > 0.8 and happiness > 0.6:
            return "The Reliable Hero"
        elif reliability < 0.4 and happiness < 0.4:
            return "The Chaos Gremlin"
        elif popularity > 0.7 and happiness > 0.5:
            return "The People's Champion"
        elif popularity < 0.3:
            return "The Mysterious Loner"
        elif reliability > 0.7 and happiness < 0.4:
            return "The Stoic Workhorse"
        elif reliability < 0.5 and popularity > 0.6:
            return "The Dramatic Diva"
        else:
            return "The Balanced Moderate"
    
    def _generate_description(self, line: str, archetype: str, traits: List[str]) -> str:
        """Generate a personality description"""
        trait_str = ", ".join(traits)
        return f"The {line} train embodies '{archetype}' - characterized as {trait_str}. This line has developed its unique personality through daily interactions with millions of New Yorkers."
    
    def _determine_mood(self, sentiment_score: float, service_status: str) -> str:
        """Determine current mood based on recent sentiment and service"""
        if service_status in ['Delays', 'Suspended'] or sentiment_score < -1:
            return "frustrated"
        elif service_status == 'Good Service' and sentiment_score > 0.5:
            return "content"
        elif sentiment_score > 1:
            return "happy"
        elif sentiment_score < 0:
            return "irritated"
        else:
            return "neutral"


if __name__ == "__main__":
    # Example usage
    engine = SentimentEngine()
    
    # Example posts for testing
    sample_posts = [
        {
            'id': '1',
            'title': 'L train delays again',
            'content': 'The L train is always late! So frustrating trying to get to work.',
            'created_utc': datetime.now().timestamp(),
            'source': 'reddit'
        },
        {
            'id': '2', 
            'title': 'Love the 4/5/6 express',
            'content': 'The 4 train express is so fast and reliable. Makes my commute easy!',
            'created_utc': datetime.now().timestamp(),
            'source': 'twitter'
        }
    ]
    
    # Analyze sentiment
    results = engine.analyze_sentiment_batch(sample_posts)
    
    # Print results
    for result in results:
        print(f"\nPost: {result['title']}")
        print(f"Sentiment: {result['sentiment_analysis']['overall_sentiment']}")
        print(f"Lines mentioned: {result['sentiment_analysis']['subway_lines']}")
        print(f"Emotions: {result['sentiment_analysis']['emotions']}")