"""
NYC Subway VADER Sentiment Analysis Engine
Free, offline sentiment analysis using VADER (no API keys required)
"""

import os
import json
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
import time
from collections import defaultdict, Counter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class VaderSentimentEngine:
    """VADER-based sentiment analysis for NYC subway data - FREE and offline!"""
    
    def __init__(self):
        # Initialize VADER analyzer
        self.analyzer = SentimentIntensityAnalyzer()
        
        # NYC Subway lines for context
        self.subway_lines = {
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'J', 'L', 'M', 
            'N', 'Q', 'R', 'W', 'Z', '1', '2', '3', '4', '5', '6', '7', 'S'
        }
        
        # Enhanced subway-specific sentiment words
        self.subway_sentiment_boosts = {
            # Negative subway experiences
            'delayed': -0.3, 'delays': -0.3, 'delay': -0.3,
            'crowded': -0.2, 'packed': -0.3, 'crush': -0.3,
            'dirty': -0.3, 'filthy': -0.4, 'gross': -0.3,
            'broken': -0.3, 'stuck': -0.4, 'stranded': -0.5,
            'cancelled': -0.4, 'suspended': -0.5,
            'signal problem': -0.4, 'mechanical': -0.3,
            'homeless': -0.2, 'smell': -0.2, 'stinks': -0.3,
            'rude': -0.2, 'aggressive': -0.4,
            
            # Positive subway experiences  
            'clean': 0.2, 'quick': 0.2, 'fast': 0.2,
            'on time': 0.3, 'reliable': 0.3, 'smooth': 0.2,
            'comfortable': 0.2, 'spacious': 0.2,
            'helpful': 0.2, 'polite': 0.2, 'efficient': 0.3,
            'express': 0.1, 'direct': 0.1,
            
            # NYC transit specific
            'mta': 0.0, 'subway': 0.0, 'train': 0.0,
            'metrocard': 0.0, 'omny': 0.0, 'platform': 0.0,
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
    
    def analyze_sentiment_with_vader(self, text: str) -> Dict:
        """Analyze sentiment using VADER with subway-specific enhancements"""
        # Get base VADER scores
        vader_scores = self.analyzer.polarity_scores(text)
        
        # Apply subway-specific adjustments
        text_lower = text.lower()
        subway_adjustment = 0.0
        
        for term, boost in self.subway_sentiment_boosts.items():
            if term in text_lower:
                subway_adjustment += boost
        
        # Adjust compound score with subway context
        adjusted_compound = max(-1.0, min(1.0, vader_scores['compound'] + subway_adjustment))
        
        # Convert to our sentiment categories
        if adjusted_compound >= 0.5:
            overall_sentiment = 'very_positive'
        elif adjusted_compound >= 0.1:
            overall_sentiment = 'positive'
        elif adjusted_compound <= -0.5:
            overall_sentiment = 'very_negative'
        elif adjusted_compound <= -0.1:
            overall_sentiment = 'negative'
        else:
            overall_sentiment = 'neutral'
        
        # Determine dominant emotions based on content and sentiment
        emotions = self._determine_emotions(text, adjusted_compound)
        
        # Identify mentioned aspects
        aspects = self._identify_aspects(text)
        
        # Calculate intensity
        intensity = 'high' if abs(adjusted_compound) > 0.6 else 'medium' if abs(adjusted_compound) > 0.2 else 'low'
        
        # Generate key themes
        key_themes = self._extract_themes(text)
        
        return {
            'overall_sentiment': overall_sentiment,
            'emotions': emotions,
            'aspects': aspects,
            'intensity': intensity,
            'key_themes': key_themes,
            'confidence': abs(adjusted_compound),  # Use absolute compound score as confidence
            'vader_scores': {
                'compound': adjusted_compound,
                'positive': vader_scores['pos'],
                'negative': vader_scores['neg'],
                'neutral': vader_scores['neu']
            }
        }
    
    def _determine_emotions(self, text: str, compound_score: float) -> List[str]:
        """Determine emotions based on text content and sentiment score"""
        text_lower = text.lower()
        emotions = []
        
        # Anger indicators
        if any(word in text_lower for word in ['hate', 'angry', 'pissed', 'furious', 'mad', 'rage', 'damn']):
            emotions.append('anger')
        elif compound_score < -0.5:
            emotions.append('anger')
        
        # Joy indicators
        if any(word in text_lower for word in ['love', 'great', 'awesome', 'amazing', 'perfect', 'excellent']):
            emotions.append('joy')
        elif compound_score > 0.5:
            emotions.append('joy')
        
        # Fear indicators
        if any(word in text_lower for word in ['scared', 'afraid', 'dangerous', 'unsafe', 'worry']):
            emotions.append('fear')
        
        # Sadness indicators
        if any(word in text_lower for word in ['sad', 'depressed', 'disappointed', 'miserable']):
            emotions.append('sadness')
        
        # Disgust indicators
        if any(word in text_lower for word in ['disgusting', 'gross', 'nasty', 'filthy', 'revolting']):
            emotions.append('disgust')
        
        # Surprise indicators
        if any(word in text_lower for word in ['wow', 'amazing', 'surprised', 'unexpected', 'incredible']):
            emotions.append('surprise')
        
        # Default to neutral if no strong emotions detected
        if not emotions:
            emotions.append('neutral')
        
        return emotions[:3]  # Limit to top 3 emotions
    
    def _identify_aspects(self, text: str) -> List[str]:
        """Identify subway service aspects mentioned in text"""
        text_lower = text.lower()
        aspects = []
        
        # Reliability aspects
        if any(word in text_lower for word in ['delay', 'late', 'on time', 'schedule', 'reliable', 'punctual']):
            aspects.append('reliability')
        
        # Cleanliness aspects
        if any(word in text_lower for word in ['clean', 'dirty', 'filthy', 'gross', 'smell', 'trash']):
            aspects.append('cleanliness')
        
        # Safety aspects
        if any(word in text_lower for word in ['safe', 'unsafe', 'dangerous', 'security', 'crime']):
            aspects.append('safety')
        
        # Crowding aspects
        if any(word in text_lower for word in ['crowded', 'packed', 'empty', 'space', 'room', 'crush']):
            aspects.append('crowding')
        
        # Speed aspects
        if any(word in text_lower for word in ['fast', 'slow', 'quick', 'express', 'local', 'speed']):
            aspects.append('speed')
        
        # Comfort aspects
        if any(word in text_lower for word in ['comfortable', 'seats', 'air conditioning', 'temperature']):
            aspects.append('comfort')
        
        return aspects
    
    def _extract_themes(self, text: str) -> List[str]:
        """Extract key themes from text"""
        text_lower = text.lower()
        themes = []
        
        # Common subway themes
        theme_keywords = {
            'service_disruption': ['delay', 'cancelled', 'suspended', 'broken', 'stuck'],
            'cleanliness_issues': ['dirty', 'smell', 'trash', 'gross', 'filthy'],
            'overcrowding': ['crowded', 'packed', 'crush', 'sardines'],
            'safety_concerns': ['unsafe', 'dangerous', 'crime', 'harassment'],
            'positive_experience': ['great', 'love', 'excellent', 'smooth', 'fast'],
            'commute_frustration': ['late for work', 'commute', 'rush hour'],
            'infrastructure': ['signal', 'track', 'platform', 'station'],
        }
        
        for theme, keywords in theme_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                themes.append(theme.replace('_', ' '))
        
        return themes[:3]  # Limit to top 3 themes
    
    def analyze_sentiment_batch(self, texts: List[Dict], batch_size: int = 50) -> List[Dict]:
        """Analyze sentiment for multiple texts using VADER (much faster than OpenAI)"""
        results = []
        
        logger.info(f"Starting VADER sentiment analysis for {len(texts)} posts...")
        
        for i, item in enumerate(texts):
            try:
                # Combine title and content
                text = f"{item.get('title', '')} {item.get('content', '')}".strip()
                
                if not text:
                    result = self._create_default_result(item)
                    results.append(result)
                    continue
                
                # Extract subway lines
                extracted_lines = self.extract_subway_lines(text)
                
                # Analyze sentiment
                sentiment_analysis = self.analyze_sentiment_with_vader(text)
                sentiment_analysis['subway_lines'] = extracted_lines
                sentiment_analysis['analyzed_at'] = datetime.now().isoformat()
                
                result = {
                    **item,  # Original post data
                    'sentiment_analysis': sentiment_analysis
                }
                
                results.append(result)
                
                # Progress logging
                if (i + 1) % 25 == 0:
                    logger.info(f"Analyzed {i + 1}/{len(texts)} posts...")
                    
            except Exception as e:
                logger.error(f"Error analyzing post {i}: {e}")
                result = self._create_default_result(item)
                results.append(result)
        
        logger.info(f"VADER sentiment analysis complete for {len(results)} posts")
        return results
    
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
                'analyzed_at': datetime.now().isoformat(),
                'vader_scores': {'compound': 0.0, 'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
            }
        }
    
    def analyze_trends(self, analyzed_posts: List[Dict], days_back: int = 7) -> Dict:
        """Analyze sentiment trends over time (same as OpenAI version)"""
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
        """Calculate trends for specific aspects"""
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
        """Convert sentiment labels to numerical scores"""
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
        """Create personality profiles for each subway line"""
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
        avg_sentiment = sentiment_data.get('average_score', 0)
        total_mentions = sentiment_data.get('total_mentions', 0)
        service_status = service_data.get('status', 'Good Service')
        delays = service_data.get('delays', 0)
        
        # Personality traits based on data
        reliability_score = 1.0 - (delays / 30.0)  # Normalize delays
        popularity_score = min(total_mentions / 100.0, 1.0)  # Normalize mentions
        happiness_score = (avg_sentiment + 2) / 4.0  # Normalize sentiment
        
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
        """Generate personality description"""
        trait_str = ", ".join(traits)
        return f"The {line} train embodies '{archetype}' - characterized as {trait_str}. This line has developed its unique personality through daily interactions with millions of New Yorkers."
    
    def _determine_mood(self, sentiment_score: float, service_status: str) -> str:
        """Determine current mood"""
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
    engine = VaderSentimentEngine()
    
    # Example posts for testing
    sample_posts = [
        {
            'id': '1',
            'title': 'L train delays AGAIN',
            'content': 'The L train is always late! So damn frustrating trying to get to work. This is ridiculous!',
            'created_utc': datetime.now().timestamp(),
            'source': 'reddit'
        },
        {
            'id': '2', 
            'title': 'Love the 4/5/6 express',
            'content': 'The 4 train express is so fast and reliable. Makes my commute easy! Great job MTA!',
            'created_utc': datetime.now().timestamp(),
            'source': 'twitter'
        },
        {
            'id': '3',
            'title': 'Gross conditions on A train',
            'content': 'The A train smells terrible and is filthy. Someone needs to clean these cars more often.',
            'created_utc': datetime.now().timestamp(),
            'source': 'reddit'
        }
    ]
    
    # Analyze sentiment
    print("🚇 Testing VADER Sentiment Analysis...")
    results = engine.analyze_sentiment_batch(sample_posts)
    
    # Print results
    for result in results:
        analysis = result['sentiment_analysis']
        print(f"\nPost: {result['title']}")
        print(f"Sentiment: {analysis['overall_sentiment']} (confidence: {analysis['confidence']:.2f})")
        print(f"Lines mentioned: {analysis['subway_lines']}")
        print(f"Emotions: {analysis['emotions']}")
        print(f"Aspects: {analysis['aspects']}")
        print(f"Themes: {analysis['key_themes']}")
        print(f"VADER scores: {analysis['vader_scores']}")