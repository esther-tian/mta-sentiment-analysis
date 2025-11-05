"""
NYC Subway Sentiment Analysis - Main Application
Orchestrates data collection, sentiment analysis, visualization, and reporting
"""

import os
import sys
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import schedule
import time
from dotenv import load_dotenv

# Import our custom modules
from data_engine import DataEngine
from sentiment_engine import SentimentEngine

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('subway_sentiment.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class SubwaySentimentAnalyzer:
    """Main application class orchestrating the entire analysis pipeline"""
    
    def __init__(self):
        self.data_engine = DataEngine()
        self.sentiment_engine = SentimentEngine()
        
        # Create output directories
        self.output_dir = 'output'
        self.reports_dir = os.path.join(self.output_dir, 'reports')
        self.visualizations_dir = os.path.join(self.output_dir, 'visualizations')
        self.data_dir = 'data'
        
        for dir_path in [self.output_dir, self.reports_dir, self.visualizations_dir, self.data_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # NYC Subway lines colors for visualization
        self.line_colors = {
            'A': '#0039A6', 'B': '#FF6319', 'C': '#0039A6', 'D': '#FF6319',
            'E': '#0039A6', 'F': '#FF6319', 'G': '#6CBE45', 'J': '#996633',
            'L': '#A7A9AC', 'M': '#FF6319', 'N': '#FCCC0A', 'Q': '#FCCC0A',
            'R': '#FCCC0A', 'W': '#FCCC0A', 'Z': '#996633', '1': '#EE352E',
            '2': '#EE352E', '3': '#EE352E', '4': '#00933C', '5': '#00933C',
            '6': '#00933C', '7': '#B933AD', 'S': '#808183'
        }
    
    def run_full_analysis(self, hours_back: int = 24, save_results: bool = True) -> Dict:
        """Run the complete analysis pipeline"""
        logger.info("Starting full NYC Subway sentiment analysis...")
        
        try:
            # Step 1: Collect data
            logger.info("Step 1: Collecting data from MTA API and social media...")
            raw_data = self.data_engine.collect_all_data(hours_back=hours_back)
            
            if save_results:
                data_file = self.data_engine.save_data(raw_data)
                logger.info(f"Raw data saved to: {data_file}")
            
            # Step 2: Analyze sentiment
            logger.info("Step 2: Analyzing sentiment with OpenAI GPT...")
            social_posts = raw_data['social_media_posts']
            
            if not social_posts:
                logger.warning("No social media posts found. Analysis will be limited.")
                analyzed_posts = []
            else:
                analyzed_posts = self.sentiment_engine.analyze_sentiment_batch(social_posts)
            
            # Step 3: Calculate trends
            logger.info("Step 3: Calculating sentiment trends...")
            trends = self.sentiment_engine.analyze_trends(analyzed_posts, days_back=7)
            
            # Step 4: Create personality profiles
            logger.info("Step 4: Creating subway line personalities...")
            personalities = self.sentiment_engine.personify_subway_lines(
                trends['line_specific_trends'], 
                raw_data['service_status']
            )
            
            # Step 5: Generate visualizations
            logger.info("Step 5: Generating visualizations...")
            visualizations = self.create_visualizations(trends, personalities, raw_data)
            
            # Step 6: Generate reports
            logger.info("Step 6: Generating summary reports...")
            reports = self.generate_reports(trends, personalities, raw_data, analyzed_posts)
            
            # Compile final results
            final_results = {
                'analysis_timestamp': datetime.now().isoformat(),
                'data_collection_period': f"{hours_back} hours",
                'raw_data_stats': raw_data['stats'],
                'sentiment_trends': trends,
                'line_personalities': personalities,
                'visualizations': visualizations,
                'reports': reports,
                'analyzed_posts': len(analyzed_posts)
            }
            
            if save_results:
                self.save_analysis_results(final_results)
            
            logger.info("Full analysis completed successfully!")
            return final_results
            
        except Exception as e:
            logger.error(f"Error in full analysis: {e}")
            raise
    
    def create_visualizations(self, trends: Dict, personalities: Dict, raw_data: Dict) -> Dict:
        """Generate comprehensive visualizations"""
        viz_files = {}
        
        try:
            # 1. Overall sentiment distribution pie chart
            viz_files['sentiment_distribution'] = self._create_sentiment_pie_chart(trends['overall_trends'])
            
            # 2. Subway line sentiment heatmap
            viz_files['line_sentiment_heatmap'] = self._create_line_sentiment_heatmap(trends['line_specific_trends'])
            
            # 3. Temporal trends line chart
            viz_files['temporal_trends'] = self._create_temporal_trends_chart(trends['temporal_trends'])
            
            # 4. Personality radar chart
            viz_files['personality_radar'] = self._create_personality_radar_chart(personalities)
            
            # 5. Service status vs sentiment scatter plot
            viz_files['service_vs_sentiment'] = self._create_service_sentiment_scatter(
                trends['line_specific_trends'], 
                raw_data['service_status']
            )
            
            # 6. Emotional trends bar chart
            viz_files['emotional_trends'] = self._create_emotional_trends_chart(trends['emotional_trends'])
            
            logger.info(f"Generated {len(viz_files)} visualizations")
            
        except Exception as e:
            logger.error(f"Error creating visualizations: {e}")
        
        return viz_files
    
    def _create_sentiment_pie_chart(self, overall_trends: Dict) -> str:
        """Create pie chart of overall sentiment distribution"""
        try:
            percentages = overall_trends['percentages']
            
            fig = go.Figure(data=[go.Pie(
                labels=list(percentages.keys()),
                values=list(percentages.values()),
                hole=0.3,
                marker_colors=['#d32f2f', '#f57c00', '#fbc02d', '#689f38', '#388e3c']
            )])
            
            fig.update_layout(
                title="Overall NYC Subway Sentiment Distribution",
                font=dict(size=14),
                showlegend=True
            )
            
            filename = os.path.join(self.visualizations_dir, 'sentiment_distribution.html')
            fig.write_html(filename)
            
            return filename
            
        except Exception as e:
            logger.error(f"Error creating sentiment pie chart: {e}")
            return ""
    
    def _create_line_sentiment_heatmap(self, line_trends: Dict) -> str:
        """Create heatmap of sentiment by subway line"""
        try:
            # Prepare data for heatmap
            lines = list(line_trends.keys())
            sentiments = ['very_negative', 'negative', 'neutral', 'positive', 'very_positive']
            
            heatmap_data = []
            for line in lines:
                row = []
                percentages = line_trends[line].get('percentages', {})
                for sentiment in sentiments:
                    row.append(percentages.get(sentiment, 0))
                heatmap_data.append(row)
            
            fig = go.Figure(data=go.Heatmap(
                z=heatmap_data,
                x=sentiments,
                y=lines,
                colorscale='RdYlGn',
                text=[[f"{val:.1f}%" for val in row] for row in heatmap_data],
                texttemplate="%{text}",
                textfont={"size": 10}
            ))
            
            fig.update_layout(
                title="Sentiment Distribution by Subway Line",
                xaxis_title="Sentiment",
                yaxis_title="Subway Line",
                font=dict(size=12)
            )
            
            filename = os.path.join(self.visualizations_dir, 'line_sentiment_heatmap.html')
            fig.write_html(filename)
            
            return filename
            
        except Exception as e:
            logger.error(f"Error creating line sentiment heatmap: {e}")
            return ""
    
    def _create_temporal_trends_chart(self, temporal_trends: Dict) -> str:
        """Create line chart showing sentiment trends over time"""
        try:
            # Day of week trends
            days = list(temporal_trends['by_day_of_week'].keys())
            day_scores = list(temporal_trends['by_day_of_week'].values())
            
            # Hour trends
            hours = list(temporal_trends['by_hour'].keys())
            hour_scores = list(temporal_trends['by_hour'].values())
            
            # Create subplot
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Sentiment by Day of Week', 'Sentiment by Hour of Day'),
                vertical_spacing=0.1
            )
            
            # Day of week chart
            fig.add_trace(
                go.Scatter(x=days, y=day_scores, mode='lines+markers', name='Daily Sentiment'),
                row=1, col=1
            )
            
            # Hour chart
            fig.add_trace(
                go.Scatter(x=hours, y=hour_scores, mode='lines+markers', name='Hourly Sentiment'),
                row=2, col=1
            )
            
            fig.update_layout(
                title="Temporal Sentiment Trends",
                font=dict(size=12),
                height=600
            )
            
            filename = os.path.join(self.visualizations_dir, 'temporal_trends.html')
            fig.write_html(filename)
            
            return filename
            
        except Exception as e:
            logger.error(f"Error creating temporal trends chart: {e}")
            return ""
    
    def _create_personality_radar_chart(self, personalities: Dict) -> str:
        """Create radar chart showing personality traits of top subway lines"""
        try:
            # Select top 6 lines by mentions for readability
            top_lines = sorted(
                personalities.items(),
                key=lambda x: x[1]['stats']['total_mentions'],
                reverse=True
            )[:6]
            
            fig = go.Figure()
            
            categories = ['Happiness', 'Reliability', 'Popularity']
            
            for line, personality in top_lines:
                scores = personality['scores']
                values = [scores['happiness'], scores['reliability'], scores['popularity']]
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=categories,
                    fill='toself',
                    name=f"{line} Line",
                    line_color=self.line_colors.get(line, '#000000')
                ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                title="Subway Line Personality Profiles",
                font=dict(size=12)
            )
            
            filename = os.path.join(self.visualizations_dir, 'personality_radar.html')
            fig.write_html(filename)
            
            return filename
            
        except Exception as e:
            logger.error(f"Error creating personality radar chart: {e}")
            return ""
    
    def _create_service_sentiment_scatter(self, line_trends: Dict, service_status: Dict) -> str:
        """Create scatter plot of service performance vs sentiment"""
        try:
            lines = []
            sentiments = []
            delays = []
            mentions = []
            colors = []
            
            for line, trend_data in line_trends.items():
                service_data = service_status.get(line, {})
                
                lines.append(line)
                sentiments.append(trend_data.get('average_score', 0))
                delays.append(service_data.get('delays', 0))
                mentions.append(trend_data.get('total_mentions', 0))
                colors.append(self.line_colors.get(line, '#000000'))
            
            fig = go.Figure(data=go.Scatter(
                x=delays,
                y=sentiments,
                mode='markers+text',
                text=lines,
                textposition="middle center",
                marker=dict(
                    size=[max(10, min(m/5, 50)) for m in mentions],  # Size based on mentions
                    color=colors,
                    line=dict(width=2, color='white')
                ),
                hovertemplate='<b>%{text} Line</b><br>' +
                              'Avg Delays: %{x} min<br>' +
                              'Sentiment Score: %{y:.2f}<br>' +
                              '<extra></extra>'
            ))
            
            fig.update_layout(
                title="Service Performance vs Sentiment by Subway Line",
                xaxis_title="Average Delays (minutes)",
                yaxis_title="Average Sentiment Score",
                font=dict(size=12)
            )
            
            filename = os.path.join(self.visualizations_dir, 'service_vs_sentiment.html')
            fig.write_html(filename)
            
            return filename
            
        except Exception as e:
            logger.error(f"Error creating service vs sentiment scatter plot: {e}")
            return ""
    
    def _create_emotional_trends_chart(self, emotional_trends: Dict) -> str:
        """Create bar chart of emotional trends"""
        try:
            emotions = list(emotional_trends['percentages'].keys())
            percentages = list(emotional_trends['percentages'].values())
            
            # Color mapping for emotions
            emotion_colors = {
                'joy': '#FFD700', 'anger': '#FF4500', 'fear': '#8B0000',
                'sadness': '#4169E1', 'disgust': '#9ACD32', 'surprise': '#FF69B4',
                'neutral': '#808080'
            }
            
            colors = [emotion_colors.get(emotion, '#808080') for emotion in emotions]
            
            fig = go.Figure(data=[go.Bar(
                x=emotions,
                y=percentages,
                marker_color=colors,
                text=[f"{p:.1f}%" for p in percentages],
                textposition='auto'
            )])
            
            fig.update_layout(
                title="Emotional Trends in NYC Subway Discussions",
                xaxis_title="Emotion",
                yaxis_title="Percentage of Posts",
                font=dict(size=12)
            )
            
            filename = os.path.join(self.visualizations_dir, 'emotional_trends.html')
            fig.write_html(filename)
            
            return filename
            
        except Exception as e:
            logger.error(f"Error creating emotional trends chart: {e}")
            return ""
    
    def generate_reports(self, trends: Dict, personalities: Dict, raw_data: Dict, analyzed_posts: List) -> Dict:
        """Generate comprehensive text reports"""
        reports = {}
        
        try:
            # Executive summary
            reports['executive_summary'] = self._generate_executive_summary(trends, raw_data)
            
            # Detailed line analysis
            reports['line_analysis'] = self._generate_line_analysis(trends, personalities)
            
            # Temporal insights
            reports['temporal_insights'] = self._generate_temporal_insights(trends)
            
            # Personality profiles
            reports['personality_profiles'] = self._generate_personality_report(personalities)
            
            # Save reports to files
            for report_name, content in reports.items():
                filename = os.path.join(self.reports_dir, f"{report_name}.txt")
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(content)
            
            logger.info(f"Generated {len(reports)} reports")
            
        except Exception as e:
            logger.error(f"Error generating reports: {e}")
        
        return reports
    
    def _generate_executive_summary(self, trends: Dict, raw_data: Dict) -> str:
        """Generate executive summary report"""
        overall = trends['overall_trends']
        stats = raw_data['stats']
        
        # Find most positive and negative lines
        line_trends = trends['line_specific_trends']
        if line_trends:
            best_line = max(line_trends.items(), key=lambda x: x[1]['average_score'])
            worst_line = min(line_trends.items(), key=lambda x: x[1]['average_score'])
        else:
            best_line = ('N/A', {'average_score': 0})
            worst_line = ('N/A', {'average_score': 0})
        
        summary = f"""
NYC SUBWAY SENTIMENT ANALYSIS - EXECUTIVE SUMMARY
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

DATA OVERVIEW:
- Total subway lines monitored: {stats['subway_lines']}
- Social media posts analyzed: {stats['total_posts']}
- Reddit posts: {stats['reddit_posts']}
- Twitter posts: {stats['twitter_posts']}

OVERALL SENTIMENT:
- Average sentiment score: {overall['average_score']:.2f} (range: -2 to +2)
- Positive sentiment: {overall['percentages'].get('positive', 0) + overall['percentages'].get('very_positive', 0):.1f}%
- Negative sentiment: {overall['percentages'].get('negative', 0) + overall['percentages'].get('very_negative', 0):.1f}%
- Neutral sentiment: {overall['percentages'].get('neutral', 0):.1f}%

TOP PERFORMERS:
- Most positively perceived line: {best_line[0]} (score: {best_line[1]['average_score']:.2f})
- Most negatively perceived line: {worst_line[0]} (score: {worst_line[1]['average_score']:.2f})

KEY INSIGHTS:
- The NYC subway system shows {"predominantly positive" if overall['average_score'] > 0.5 else "predominantly negative" if overall['average_score'] < -0.5 else "mixed"} sentiment
- {"High variation" if len(set(overall['percentages'].values())) > 3 else "Consistent"} sentiment distribution across lines
- Analysis based on {len(line_trends)} lines with sufficient social media mentions

RECOMMENDATIONS:
- Focus improvement efforts on lines with consistently negative sentiment
- Investigate service issues correlating with poor sentiment scores  
- Leverage positive sentiment patterns from top-performing lines
        """.strip()
        
        return summary
    
    def _generate_line_analysis(self, trends: Dict, personalities: Dict) -> str:
        """Generate detailed analysis for each subway line"""
        line_trends = trends['line_specific_trends']
        
        analysis = "NYC SUBWAY LINE-BY-LINE ANALYSIS\n"
        analysis += "=" * 50 + "\n\n"
        
        # Sort lines by total mentions (most discussed first)
        sorted_lines = sorted(
            line_trends.items(),
            key=lambda x: x[1]['total_mentions'],
            reverse=True
        )
        
        for line, data in sorted_lines:
            personality = personalities.get(line, {})
            
            analysis += f"LINE {line}:\n"
            analysis += f"- Total mentions: {data['total_mentions']}\n"
            analysis += f"- Average sentiment: {data['average_score']:.2f}\n"
            analysis += f"- Dominant sentiment: {data['dominant_sentiment']}\n"
            
            if 'percentages' in data:
                pos_pct = data['percentages'].get('positive', 0) + data['percentages'].get('very_positive', 0)
                neg_pct = data['percentages'].get('negative', 0) + data['percentages'].get('very_negative', 0)
                analysis += f"- Positive: {pos_pct:.1f}% | Negative: {neg_pct:.1f}%\n"
            
            if personality:
                analysis += f"- Personality: {personality.get('archetype', 'Unknown')}\n"
                analysis += f"- Current mood: {personality.get('current_mood', 'unknown')}\n"
                analysis += f"- Key traits: {', '.join(personality.get('personality_traits', []))}\n"
            
            analysis += "\n"
        
        return analysis
    
    def _generate_temporal_insights(self, trends: Dict) -> str:
        """Generate temporal analysis report"""
        temporal = trends['temporal_trends']
        
        insights = "TEMPORAL SENTIMENT INSIGHTS\n"
        insights += "=" * 30 + "\n\n"
        
        # Day of week analysis
        if 'by_day_of_week' in temporal:
            day_data = temporal['by_day_of_week']
            best_day = max(day_data.items(), key=lambda x: x[1])
            worst_day = min(day_data.items(), key=lambda x: x[1])
            
            insights += "DAY OF WEEK ANALYSIS:\n"
            insights += f"- Best sentiment day: {best_day[0]} ({best_day[1]:.2f})\n"
            insights += f"- Worst sentiment day: {worst_day[0]} ({worst_day[1]:.2f})\n\n"
            
            for day, score in sorted(day_data.items(), key=lambda x: x[1], reverse=True):
                insights += f"  {day}: {score:.2f}\n"
            insights += "\n"
        
        # Hour analysis
        if 'by_hour' in temporal:
            hour_data = temporal['by_hour']
            best_hour = max(hour_data.items(), key=lambda x: x[1])
            worst_hour = min(hour_data.items(), key=lambda x: x[1])
            
            insights += "HOURLY ANALYSIS:\n"
            insights += f"- Best sentiment hour: {best_hour[0]}:00 ({best_hour[1]:.2f})\n"
            insights += f"- Worst sentiment hour: {worst_hour[0]}:00 ({worst_hour[1]:.2f})\n\n"
        
        return insights
    
    def _generate_personality_report(self, personalities: Dict) -> str:
        """Generate detailed personality profiles report"""
        report = "NYC SUBWAY LINE PERSONALITY PROFILES\n"
        report += "=" * 40 + "\n\n"
        
        # Group by archetype
        archetypes = {}
        for line, personality in personalities.items():
            archetype = personality.get('archetype', 'Unknown')
            if archetype not in archetypes:
                archetypes[archetype] = []
            archetypes[archetype].append((line, personality))
        
        for archetype, lines in archetypes.items():
            if not lines:
                continue
                
            report += f"ARCHETYPE: {archetype.upper()}\n"
            report += "-" * len(archetype) + "\n"
            
            for line, personality in lines:
                if personality.get('stats', {}).get('total_mentions', 0) == 0:
                    continue  # Skip lines with no mentions
                    
                report += f"\n{line} LINE:\n"
                report += f"  {personality.get('description', 'No description available')}\n"
                
                scores = personality.get('scores', {})
                report += f"  Happiness: {scores.get('happiness', 0):.2f}/1.0\n"
                report += f"  Reliability: {scores.get('reliability', 0):.2f}/1.0\n"
                report += f"  Popularity: {scores.get('popularity', 0):.2f}/1.0\n"
                
                stats = personality.get('stats', {})
                report += f"  Current mood: {personality.get('current_mood', 'unknown')}\n"
                report += f"  Service status: {stats.get('service_status', 'Unknown')}\n"
                report += f"  Mentions: {stats.get('total_mentions', 0)}\n"
            
            report += "\n"
        
        return report
    
    def save_analysis_results(self, results: Dict) -> str:
        """Save complete analysis results to JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.output_dir, f'full_analysis_{timestamp}.json')
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"Complete analysis results saved to: {filename}")
        return filename
    
    def schedule_regular_analysis(self, hours_interval: int = 6):
        """Schedule regular analysis runs"""
        logger.info(f"Scheduling analysis to run every {hours_interval} hours")
        
        def run_scheduled_analysis():
            try:
                logger.info("Running scheduled analysis...")
                self.run_full_analysis(hours_back=24, save_results=True)
                logger.info("Scheduled analysis completed")
            except Exception as e:
                logger.error(f"Error in scheduled analysis: {e}")
        
        # Schedule the analysis
        schedule.every(hours_interval).hours.do(run_scheduled_analysis)
        
        # Run scheduler
        while True:
            schedule.run_pending()
            time.sleep(60)  # Check every minute


def main():
    """Main application entry point"""
    print("NYC Subway Sentiment Analyzer")
    print("=" * 40)
    
    # Initialize analyzer
    analyzer = SubwaySentimentAnalyzer()
    
    # Check if we have required API keys
    required_keys = ['OPENAI_API_KEY']
    missing_keys = [key for key in required_keys if not os.getenv(key)]
    
    if missing_keys:
        print(f"Warning: Missing API keys: {', '.join(missing_keys)}")
        print("Some features may not work properly.")
        print("Please set these in your .env file.")
    
    # Run analysis
    try:
        print("Starting comprehensive analysis...")
        results = analyzer.run_full_analysis(hours_back=24, save_results=True)
        
        print("\nAnalysis Complete!")
        print(f"- Analyzed {results['analyzed_posts']} social media posts")
        print(f"- Generated {len(results['visualizations'])} visualizations")
        print(f"- Created {len(results['reports'])} reports")
        
        print(f"\nOutput files saved to:")
        print(f"- Visualizations: {analyzer.visualizations_dir}")
        print(f"- Reports: {analyzer.reports_dir}")
        
        # Print quick summary
        if results['sentiment_trends']['overall_trends']:
            avg_sentiment = results['sentiment_trends']['overall_trends']['average_score']
            print(f"\nQuick Summary:")
            print(f"- Overall sentiment score: {avg_sentiment:.2f}")
            
            if avg_sentiment > 0.5:
                print("- NYC subway sentiment is generally POSITIVE 😊")
            elif avg_sentiment < -0.5:
                print("- NYC subway sentiment is generally NEGATIVE 😞")
            else:
                print("- NYC subway sentiment is MIXED/NEUTRAL 😐")
    
    except Exception as e:
        print(f"Error during analysis: {e}")
        logger.error(f"Error in main: {e}")


if __name__ == "__main__":
    main()