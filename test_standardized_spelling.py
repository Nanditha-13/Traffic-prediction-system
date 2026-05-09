#!/usr/bin/env python3
"""
Test script to verify marthahalli spelling standardization
"""

import sys
import os
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_lane_processor import EnhancedLaneProcessor

def test_standardized_spelling():
    """Test that marthahalli spelling is standardized"""
    print("Testing Marthahalli spelling standardization...")
    
    processor = EnhancedLaneProcessor()
    
    # Test available lanes for marthahalli routes
    print("\n1. Checking available lanes for marthahalli to bellandur (weekend):")
    available_lanes = processor.get_available_lanes('marthahalli', 'bellandur', '2013-08-31')
    print(f"   Available lanes: {available_lanes}")
    
    print("\n2. Checking available lanes for bellandur to marthahalli (weekend):")
    available_lanes = processor.get_available_lanes('bellandur', 'marthahalli', '2013-08-31')
    print(f"   Available lanes: {available_lanes}")
    
    # Check what keys are actually loaded
    print("\n3. Checking loaded keys:")
    for date, data in processor.date_specific_data.items():
        marthahalli_keys = [k for k in data.keys() if 'marthahalli' in k]
        if marthahalli_keys:
            print(f"   Date {date}: {marthahalli_keys}")
    
    # Test that both spellings work
    print("\n4. Testing both spellings work:")
    lanes1 = processor.get_available_lanes('marthahalli', 'bellandur', '2013-08-31')
    lanes2 = processor.get_available_lanes('marathahalli', 'bellandur', '2013-08-31')
    print(f"   'marthahalli' -> {lanes1}")
    print(f"   'marathahalli' -> {lanes2}")
    print(f"   Both work: {lanes1 == lanes2}")

if __name__ == "__main__":
    test_standardized_spelling()
