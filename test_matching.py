from pathlib import Path

DATA_DIR = Path('data')
origin_key = 'bellandur'
destination_key = 'shobha'
suffix = '31'

print(f'Looking for files with suffix {suffix} for route {origin_key} to {destination_key}')
for file_path in DATA_DIR.glob('*.csv'):
    if suffix in file_path.name:
        filename_lower = file_path.name.lower()
        route_pattern1 = f'{origin_key.lower()}-{destination_key.lower()}'
        route_pattern2 = f'{destination_key.lower()}-{origin_key.lower()}'
        print(f'Checking file: {file_path.name}')
        print(f'  Patterns: {route_pattern1}, {route_pattern2}')
        if (route_pattern1 in filename_lower or route_pattern2 in filename_lower):
            print(f'  ✅ MATCH: {file_path.name}')
        else:
            print(f'  ❌ No match')
