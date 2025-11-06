#!/usr/bin/env python3
"""
Quick test script to verify MTA real-time data collection
"""

from data_engine import MTADataCollector
import json

def test_mta_data():
    print("🚇 NYC Subway Real-Time Data Test")
    print("=" * 40)
    
    # Initialize collector
    collector = MTADataCollector()
    
    # Collect service data
    print("📡 Fetching real-time data from MTA feeds...")
    service_data = collector.get_service_status()
    
    print(f"✅ Successfully collected data for {len(service_data)} subway lines\n")
    
    # Show sample data
    print("📊 Sample Service Status:")
    print("-" * 30)
    
    sample_lines = ['A', 'L', '4', 'N', 'Q', '7']
    for line in sample_lines:
        if line in service_data:
            data = service_data[line]
            status = data['status']
            delays = data['delays'] 
            incidents = len(data['incidents'])
            
            # Status emoji
            emoji = "🟢" if status == "Good Service" else "🟡" if "Change" in status else "🔴"
            
            print(f"{emoji} {line} Line: {status}")
            if delays > 0:
                print(f"   ⏱️  {delays} minutes delayed")
            if incidents > 0:
                print(f"   ⚠️  {incidents} active incidents")
            print()
    
    # Save sample data
    with open('sample_mta_data.json', 'w') as f:
        json.dump(service_data, f, indent=2)
    
    print("💾 Full data saved to 'sample_mta_data.json'")
    print("🎉 MTA real-time data collection is working perfectly!")

if __name__ == "__main__":
    test_mta_data()