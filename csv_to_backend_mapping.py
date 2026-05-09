#!/usr/bin/env python3
"""
CSV Filename to Backend Storage Mapping
Shows how CSV filenames are converted to backend storage keys
"""

import os
from pathlib import Path

def get_csv_to_backend_mapping():
    """Generate mapping from CSV filenames to backend storage keys"""
    
    # Initialize processors to get the mapping logic
    from enhanced_lane_processor import EnhancedLaneProcessor
    from new_data_processor import NewTrafficDataProcessor
    
    enhanced_processor = EnhancedLaneProcessor()
    new_processor = NewTrafficDataProcessor()
    
    # Get all CSV files
    data_dir = Path("data")
    csv_files = list(data_dir.glob("*.csv"))
    
    mapping = {
        "enhanced_lane_processor": {},
        "new_data_processor": {},
        "summary": {
            "total_csv_files": len(csv_files),
            "enhanced_lane_routes": 0,
            "new_data_routes": 0
        }
    }
    
    print("=" * 80)
    print("CSV FILENAME TO BACKEND STORAGE MAPPING")
    print("=" * 80)
    print()
    
    for csv_file in sorted(csv_files):
        filename = csv_file.name
        
        # Get enhanced lane processor mapping
        try:
            enhanced_info = enhanced_processor._extract_lane_info(filename)
            enhanced_key = f"{enhanced_info['route']}_{enhanced_info['lane_type']}"
            enhanced_date = enhanced_info['date']
            
            mapping["enhanced_lane_processor"][filename] = {
                "backend_key": enhanced_key,
                "date": enhanced_date,
                "lane_type": enhanced_info['lane_type']
            }
        except Exception as e:
            enhanced_key = "ERROR"
            enhanced_date = "ERROR"
            mapping["enhanced_lane_processor"][filename] = {
                "backend_key": f"ERROR: {e}",
                "date": "ERROR",
                "lane_type": "ERROR"
            }
        
        # Get new data processor mapping
        try:
            new_info = new_processor.parse_junction_from_filename(filename)
            new_key = new_info['route']
            
            mapping["new_data_processor"][filename] = {
                "backend_key": new_key,
                "origin": new_info['origin'],
                "destination": new_info['destination']
            }
        except Exception as e:
            new_key = "ERROR"
            mapping["new_data_processor"][filename] = {
                "backend_key": f"ERROR: {e}",
                "origin": "ERROR",
                "destination": "ERROR"
            }
        
        # Print the mapping
        print(f"📄 CSV FILE: {filename}")
        print(f"   🔧 Enhanced Lane Processor:")
        print(f"      Backend Key: {enhanced_key}")
        print(f"      Date: {enhanced_date}")
        print(f"   🔧 New Data Processor:")
        print(f"      Backend Key: {new_key}")
        print(f"      Origin: {mapping['new_data_processor'][filename]['origin']}")
        print(f"      Destination: {mapping['new_data_processor'][filename]['destination']}")
        print()
    
    # Summary
    enhanced_routes = len([k for k, v in mapping["enhanced_lane_processor"].items() if not v["backend_key"].startswith("ERROR")])
    new_routes = len([k for k, v in mapping["new_data_processor"].items() if not v["backend_key"].startswith("ERROR")])
    
    mapping["summary"]["enhanced_lane_routes"] = enhanced_routes
    mapping["summary"]["new_data_routes"] = new_routes
    
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total CSV Files: {mapping['summary']['total_csv_files']}")
    print(f"Enhanced Lane Processor - Successfully Mapped: {enhanced_routes}")
    print(f"New Data Processor - Successfully Mapped: {new_routes}")
    print("=" * 80)
    
    return mapping

def show_route_examples():
    """Show specific examples of route mappings"""
    
    print("\n" + "=" * 80)
    print("ROUTE MAPPING EXAMPLES")
    print("=" * 80)
    
    examples = [
        "(SL) LHS Bellandur-Intel 29.csv",
        "(SL) RHS Marathahalli-Shobha 29.csv", 
        "(ML) Bellandur-Devarabisahalli 31.csv",
        "(SL) LHS Marathahalli-Bellandur 29.csv"
    ]
    
    from enhanced_lane_processor import EnhancedLaneProcessor
    from new_data_processor import NewTrafficDataProcessor
    
    enhanced_processor = EnhancedLaneProcessor()
    new_processor = NewTrafficDataProcessor()
    
    for filename in examples:
        print(f"\n📄 EXAMPLE: {filename}")
        
        # Enhanced Lane Processor
        enhanced_info = enhanced_processor._extract_lane_info(filename)
        enhanced_key = f"{enhanced_info['route']}_{enhanced_info['lane_type']}"
        
        print(f"   🔧 Enhanced Lane Processor:")
        print(f"      Route: {enhanced_info['route']}")
        print(f"      Lane Type: {enhanced_info['lane_type']}")
        print(f"      Backend Key: {enhanced_key}")
        print(f"      Date: {enhanced_info['date']}")
        
        # New Data Processor  
        new_info = new_processor.parse_junction_from_filename(filename)
        print(f"   🔧 New Data Processor:")
        print(f"      Origin: {new_info['origin']}")
        print(f"      Destination: {new_info['destination']}")
        print(f"      Backend Key: {new_info['route']}")

if __name__ == "__main__":
    # Generate complete mapping
    mapping = get_csv_to_backend_mapping()
    
    # Show specific examples
    show_route_examples()
    
    # Save mapping to file
    import json
    with open("csv_to_backend_mapping.json", "w") as f:
        json.dump(mapping, f, indent=2)
    
    print(f"\n💾 Complete mapping saved to: csv_to_backend_mapping.json")
