"""
Download script for Facebook100 dataset
This script downloads the necessary university networks from the Facebook100 dataset
"""
import os
import urllib.request
from pathlib import Path

# Base URL for network repository
BASE_URL = "https://nrvis.com/download/data/soc/"

# Universities needed for the homework
REQUIRED_UNIVERSITIES = {
    'Caltech36': 'socfb-Caltech36.zip',
    'MIT8': 'socfb-MIT8.zip', 
    'JohnsHopkins55': 'socfb-JohnsHopkins55.zip',
    'Duke14': 'socfb-Duke14.zip',
}

# Additional universities for Q3 assortativity analysis (we'll download more)
ADDITIONAL_UNIVERSITIES = [
    'Amherst41', 'Auburn71', 'Boston32', 'Brandeis99', 'Brown11',
    'Carnegie49', 'Columbia2', 'Cornell5', 'Dartmouth6', 'Georgetown15',
    'Hamilton46', 'Harvard1', 'Penn94', 'Princeton12', 'Rice31',
    'Stanford3', 'Syracuse56', 'Tulane29', 'UCLA26', 'Yale4'
]

def download_file(url, dest_path):
    """Download a file from URL to destination path"""
    print(f"Downloading {url}...")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"✓ Downloaded to {dest_path}")
        return True
    except Exception as e:
        print(f"✗ Failed to download {url}: {e}")
        return False

def main():
    # Create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("Facebook100 Dataset Downloader")
    print("=" * 60)
    
    # Download required universities
    print("\n[1/2] Downloading required universities...")
    for uni_name, filename in REQUIRED_UNIVERSITIES.items():
        url = f"{BASE_URL}{filename}"
        dest = data_dir / filename
        if not dest.exists():
            download_file(url, dest)
        else:
            print(f"✓ {filename} already exists, skipping")
    
    # Download additional universities for Q3
    print("\n[2/2] Downloading additional universities for Q3 analysis...")
    for uni in ADDITIONAL_UNIVERSITIES[:10]:  # Download first 10 for now
        filename = f"socfb-{uni}.zip"
        url = f"{BASE_URL}{filename}"
        dest = data_dir / filename
        if not dest.exists():
            download_file(url, dest)
        else:
            print(f"✓ {filename} already exists, skipping")
    
    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)
    print("\nNote: You may need to unzip the files manually.")
    print("Run: cd data && unzip '*.zip'")

if __name__ == "__main__":
    main()
