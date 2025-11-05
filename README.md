# NYC Subway Sentiment Analysis

A comprehensive sentiment analysis system that combines MTA real-time service data with social media sentiment to create personality profiles for NYC subway lines.

## 🚇 Overview

This project analyzes NYC subway sentiment by:
- **Collecting** real-time MTA service status and social media posts (Reddit, Twitter/X)
- **Analyzing** sentiment using OpenAI GPT models to interpret tone, emotion, and attitude
- **Visualizing** weekly emotional trends and service performance correlations
- **Personifying** each subway line based on combined sentiment and performance data

## 🎯 Key Features

### Data Collection (`data_engine.py`)
- **MTA API Integration**: Real-time service status, delays, and incidents
- **Reddit Integration**: Posts from NYC-related subreddits mentioning subway lines
- **Twitter/X Integration**: Recent tweets about NYC subway using API v2
- **Automated Data Saving**: JSON storage with timestamps and metadata

### Sentiment Analysis (`sentiment_engine.py`) 
- **OpenAI GPT Analysis**: Advanced sentiment interpretation using GPT-4
- **Multi-dimensional Analysis**: Overall sentiment, emotions, aspects (reliability, cleanliness, etc.)
- **Subway Line Extraction**: Automatic detection of mentioned lines (A, B, C, 1, 2, 3, etc.)
- **Trend Analysis**: Weekly patterns by day/hour and subway line
- **Personality Generation**: Unique archetypes for each line based on data

### Visualization & Reporting (`main.py`)
- **Interactive Charts**: Plotly-based visualizations (pie charts, heatmaps, radar charts)
- **Comprehensive Reports**: Executive summaries, line-by-line analysis, temporal insights
- **Personality Profiles**: Detailed character descriptions with traits and current moods
- **Scheduled Analysis**: Automated runs every few hours for continuous monitoring

## 🛠️ Setup Instructions

### 1. Clone and Install Dependencies

```bash
# Clone the repository
git clone <your-repo-url>
cd nyc-subway-sentiment

# Install Python dependencies
pip install -r requirements.txt
```

### 2. API Configuration

Create a `.env` file in the project root with your API keys:

```bash
# OpenAI (Required for sentiment analysis)
OPENAI_API_KEY=your_openai_api_key_here

# MTA (Optional - currently using mock data)
MTA_API_KEY=your_mta_api_key_here

# Reddit (Optional but recommended)
REDDIT_CLIENT_ID=your_reddit_client_id
REDDIT_CLIENT_SECRET=your_reddit_client_secret
REDDIT_USER_AGENT=NYCSubwaySentiment/1.0

# Twitter/X (Optional but recommended)
TWITTER_BEARER_TOKEN=your_twitter_bearer_token
TWITTER_CONSUMER_KEY=your_twitter_consumer_key
TWITTER_CONSUMER_SECRET=your_twitter_consumer_secret
TWITTER_ACCESS_TOKEN=your_twitter_access_token
TWITTER_ACCESS_TOKEN_SECRET=your_twitter_access_token_secret
```

### 3. Get API Keys

#### OpenAI API (Required)
1. Visit [OpenAI API](https://platform.openai.com/api-keys)
2. Create an account and generate an API key
3. Add credits to your account for usage

#### Reddit API (Recommended)
1. Go to [Reddit Apps](https://www.reddit.com/prefs/apps)
2. Click "Create App" → Choose "script"
3. Note your client ID and secret

#### Twitter API (Recommended)  
1. Apply for [Twitter Developer Account](https://developer.twitter.com/)
2. Create a new app and generate API keys
3. Ensure you have v2 API access

#### MTA API (Optional)
1. Register at [MTA Developer Portal](https://api.mta.info/)
2. Currently using mock data, so not strictly required

## 🚀 Usage

### Basic Analysis

```bash
# Run a complete analysis
python main.py
```

This will:
- Collect data from the last 24 hours
- Analyze sentiment for all posts
- Generate visualizations and reports
- Save results to `output/` directory

### Custom Analysis

```python
from main import SubwaySentimentAnalyzer

# Initialize analyzer
analyzer = SubwaySentimentAnalyzer()

# Run analysis for specific time period
results = analyzer.run_full_analysis(hours_back=48, save_results=True)

# Access specific components
trends = results['sentiment_trends'] 
personalities = results['line_personalities']
```

### Individual Components

```python
# Data collection only
from data_engine import DataEngine
engine = DataEngine()
data = engine.collect_all_data(hours_back=24)

# Sentiment analysis only  
from sentiment_engine import SentimentEngine
sentiment_engine = SentimentEngine()
analyzed_posts = sentiment_engine.analyze_sentiment_batch(posts)
```

### Scheduled Monitoring

```python
# Run continuous monitoring
analyzer = SubwaySentimentAnalyzer()
analyzer.schedule_regular_analysis(hours_interval=6)  # Every 6 hours
```

## 📊 Output Files

### Visualizations (`output/visualizations/`)
- `sentiment_distribution.html` - Overall sentiment pie chart
- `line_sentiment_heatmap.html` - Sentiment by subway line heatmap
- `temporal_trends.html` - Time-based sentiment patterns
- `personality_radar.html` - Line personality trait comparison
- `service_vs_sentiment.html` - Service performance correlation
- `emotional_trends.html` - Dominant emotions analysis

### Reports (`output/reports/`)
- `executive_summary.txt` - High-level insights and key findings
- `line_analysis.txt` - Detailed breakdown by subway line
- `temporal_insights.txt` - Time-based patterns and trends
- `personality_profiles.txt` - Complete personality descriptions

### Data Files (`data/`)
- `subway_data_YYYYMMDD_HHMMSS.json` - Raw collected data
- `full_analysis_YYYYMMDD_HHMMSS.json` - Complete analysis results

## 🎭 Subway Line Personalities

The system creates unique personality archetypes for each line:

- **The Reliable Hero** - Consistently good service and positive sentiment
- **The Chaos Gremlin** - Unpredictable service with frustrated users  
- **The People's Champion** - Popular line with generally happy riders
- **The Mysterious Loner** - Less discussed but consistent performance
- **The Stoic Workhorse** - Reliable but not exciting
- **The Dramatic Diva** - Inconsistent service but high visibility

Each personality includes:
- Happiness, reliability, and popularity scores (0-1)
- Current mood (happy, content, neutral, irritated, frustrated)
- Key personality traits and behavioral patterns
- Service statistics and social media metrics

## 🔧 Configuration

### Sentiment Categories
- **Overall**: very_positive, positive, neutral, negative, very_negative
- **Emotions**: joy, anger, fear, sadness, disgust, surprise, neutral
- **Aspects**: reliability, cleanliness, safety, crowding, speed, comfort

### Subway Lines Covered
All NYC subway lines: A, B, C, D, E, F, G, J, L, M, N, Q, R, W, Z, 1, 2, 3, 4, 5, 6, 7, S (Shuttle)

### Data Sources
- **MTA**: Real-time service alerts and performance data
- **Reddit**: Posts from /r/nyc, /r/AskNYC, /r/newyorkcity, /r/MTA, /r/subway
- **Twitter/X**: Recent tweets mentioning NYC subway lines and MTA

## 🐛 Troubleshooting

### Common Issues

**Missing API Keys**
- Check your `.env` file exists and has correct variable names
- Ensure API keys are valid and have sufficient credits/permissions

**No Social Media Data**
- Verify Reddit/Twitter API credentials
- Check if rate limits are being hit
- Ensure subreddits and search terms are accessible

**Sentiment Analysis Errors**
- Confirm OpenAI API key is valid and has credits
- Check internet connectivity for API calls
- Review model availability (using gpt-4o-mini by default)

**Visualization Issues**
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check file permissions for output directories
- Verify Plotly installation for interactive charts

### Debug Mode

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Run with detailed logging
analyzer = SubwaySentimentAnalyzer()
results = analyzer.run_full_analysis()
```

## 📈 Performance Notes

- **API Costs**: OpenAI API usage scales with number of posts analyzed
- **Rate Limits**: Built-in delays to respect API rate limits
- **Data Storage**: JSON files can grow large with extended monitoring
- **Processing Time**: Full analysis typically takes 5-15 minutes depending on data volume

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable  
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please respect API terms of service for all integrated platforms.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review API documentation for credential setup
3. Open an issue with detailed error messages and logs

---

*Built with ❤️ for NYC subway riders and data enthusiasts*
